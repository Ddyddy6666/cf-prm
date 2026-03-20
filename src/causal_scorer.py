"""
Causal Effect Scorer for CF-PRM.

Computes the causal contribution of each reasoning step using the
Potential Outcomes Framework (Rubin Causal Model):

  causal_effect(step_i) = P(correct | do(step_i)) - P(correct | do(step_i'))

where:
  - P(correct | do(step_i)) = probability of correct answer under original step
  - P(correct | do(step_i')) = probability of correct answer under counterfactual

Interpretation:
  - causal_effect > 0: step_i positively contributes to correctness (keep it)
  - causal_effect < 0: step_i negatively contributes (this step causes errors)
  - causal_effect ≈ 0: step_i is causally irrelevant (redundant or neutral)

Key insight: this is fundamentally different from pattern-matching PRMs.
We are measuring CAUSAL CONTRIBUTION, not correlation with correctness patterns.
"""

import math
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from cf_generator import CounterfactualStep
from cf_simulator import SimulationResult


@dataclass
class StepCausalScore:
    """Causal score for a single reasoning step."""
    step_idx: int                    # 0-indexed position in chain
    step_text: str                   # original step text
    p_correct_factual: float         # P(correct | do(step_i)) — original
    p_correct_cf_mean: float         # mean P(correct | do(step_i')) over CFs
    p_correct_cf_std: float          # std of CF outcomes
    causal_effect: float             # factual - counterfactual mean
    causal_effect_normalized: float  # normalized to [-1, 1]
    n_counterfactuals: int           # number of CFs used
    perturbation_types: List[str]    # types of perturbations applied
    confidence: float                # confidence in the estimate

    # For compatibility with GenPRM's Yes/No format
    @property
    def reward_score(self) -> float:
        """Convert causal effect to [0, 1] reward score for compatibility."""
        # Sigmoid mapping: causal_effect in [-1,1] → score in [0,1]
        return 1.0 / (1.0 + math.exp(-5.0 * self.causal_effect))

    @property
    def is_correct(self) -> bool:
        """Binary correctness judgment based on causal effect."""
        return self.causal_effect > 0.0


class CausalScorer:
    """
    Computes causal contribution scores for each step in a reasoning chain.

    Algorithm:
    1. For each step i in the chain:
       a. Estimate P(correct | do(step_i)) using Monte Carlo rollouts
          from step i onwards (following original path)
       b. For each counterfactual step_i':
          - Simulate continuation from step_i'
          - Estimate P(correct | do(step_i')) from simulation outcomes
       c. causal_effect(step_i) = P(factual) - mean(P(cf_1), P(cf_2), ...)
    2. Normalize across all steps
    """

    def __init__(
        self,
        aggregation: str = 'mean',   # 'mean' or 'min' over CFs
        normalization: str = 'global',  # 'global', 'local', or 'none'
        confidence_threshold: float = 0.1,  # min std for reliable estimate
    ):
        self.aggregation = aggregation
        self.normalization = normalization
        self.confidence_threshold = confidence_threshold

    def compute_step_scores(
        self,
        steps: List[str],
        factual_correctness: float,  # P(correct | original chain)
        cf_results: Dict[int, Tuple[List[CounterfactualStep], List[List[SimulationResult]]]],
    ) -> List[StepCausalScore]:
        """
        Compute causal scores for all steps.

        Args:
            steps: List of reasoning steps
            factual_correctness: P(correct) for the original chain
            cf_results: Dict mapping step_idx → (counterfactuals, simulation_results)
                        where simulation_results[j] is the list of SimulationResult
                        for counterfactual j

        Returns:
            List of StepCausalScore objects
        """
        scores = []

        for i, step in enumerate(steps):
            if i not in cf_results:
                # No CF for this step — assign neutral score
                scores.append(self._neutral_score(i, step))
                continue

            cfs, sim_results_per_cf = cf_results[i]

            # Compute P(correct | do(step_i')) for each CF
            cf_correctness_rates = []
            perturbation_types = []

            for cf, sim_results in zip(cfs, sim_results_per_cf):
                evaluated = [r for r in sim_results if r.is_correct is not None]
                if evaluated:
                    rate = sum(r.is_correct for r in evaluated) / len(evaluated)
                    cf_correctness_rates.append(rate)
                    perturbation_types.append(cf.perturbation_type)

            if not cf_correctness_rates:
                scores.append(self._neutral_score(i, step))
                continue

            # Aggregate CF outcomes
            cf_mean = float(np.mean(cf_correctness_rates))
            cf_std = float(np.std(cf_correctness_rates)) if len(cf_correctness_rates) > 1 else 0.0

            # Causal effect: how much does this step contribute?
            causal_effect = factual_correctness - cf_mean

            # Confidence: higher std means less reliable estimate
            confidence = max(0.0, 1.0 - cf_std / (self.confidence_threshold + cf_std))

            scores.append(StepCausalScore(
                step_idx=i,
                step_text=step,
                p_correct_factual=factual_correctness,
                p_correct_cf_mean=cf_mean,
                p_correct_cf_std=cf_std,
                causal_effect=causal_effect,
                causal_effect_normalized=causal_effect,  # normalized below
                n_counterfactuals=len(cf_correctness_rates),
                perturbation_types=perturbation_types,
                confidence=confidence,
            ))

        # Normalize causal effects
        if self.normalization != 'none' and scores:
            scores = self._normalize_scores(scores)

        return scores

    def _normalize_scores(
        self,
        scores: List[StepCausalScore],
    ) -> List[StepCausalScore]:
        """Normalize causal effects to [-1, 1] range."""
        effects = [s.causal_effect for s in scores]
        max_abs = max(abs(e) for e in effects) if effects else 1.0

        if max_abs < 1e-6:
            # All effects ~0, return as-is
            return scores

        for s in scores:
            s.causal_effect_normalized = s.causal_effect / max_abs

        return scores

    def _neutral_score(self, step_idx: int, step_text: str) -> StepCausalScore:
        """Return a neutral score for steps without CFs."""
        return StepCausalScore(
            step_idx=step_idx,
            step_text=step_text,
            p_correct_factual=0.5,
            p_correct_cf_mean=0.5,
            p_correct_cf_std=0.0,
            causal_effect=0.0,
            causal_effect_normalized=0.0,
            n_counterfactuals=0,
            perturbation_types=[],
            confidence=0.0,
        )

    def find_causal_errors(
        self,
        scores: List[StepCausalScore],
        threshold: float = -0.1,
    ) -> List[int]:
        """
        Identify steps with negative causal effect (error-causing steps).

        Args:
            scores: List of step scores
            threshold: Steps with causal_effect < threshold are flagged

        Returns:
            List of step indices flagged as causal errors
        """
        return [
            s.step_idx for s in scores
            if s.causal_effect < threshold and s.confidence > 0.3
        ]

    def format_explanation(
        self,
        scores: List[StepCausalScore],
        top_k: int = 3,
    ) -> str:
        """
        Generate human-readable causal explanation.

        Args:
            scores: List of step scores
            top_k: Number of most causally important steps to highlight

        Returns:
            Formatted explanation string
        """
        # Sort by absolute causal effect
        sorted_scores = sorted(scores, key=lambda s: abs(s.causal_effect), reverse=True)

        lines = ["=== Causal Analysis ==="]
        for s in sorted_scores[:top_k]:
            direction = "+" if s.causal_effect > 0 else "-"
            lines.append(
                f"Step {s.step_idx + 1} [{direction}{abs(s.causal_effect):.3f}]: "
                f"P(correct|do(step))={s.p_correct_factual:.2f}, "
                f"P(correct|do(cf))={s.p_correct_cf_mean:.2f} "
                f"(conf={s.confidence:.2f})"
            )
            lines.append(f"  > {s.step_text[:80]}..." if len(s.step_text) > 80 else f"  > {s.step_text}")

        # Flag errors
        errors = self.find_causal_errors(scores)
        if errors:
            lines.append(f"\nCausal errors detected at steps: {[e+1 for e in errors]}")
        else:
            lines.append("\nNo causal errors detected.")

        return "\n".join(lines)
