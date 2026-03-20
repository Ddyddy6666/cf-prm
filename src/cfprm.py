"""
CF-PRM: Counterfactual Process Reward Model

Main inference class that integrates:
1. CounterfactualGenerator — generates alternative steps
2. CounterfactualSimulator — simulates counterfactual continuations
3. CausalScorer — computes causal contribution of each step

Drop-in replacement for GenPRM with richer causal scoring.
"""

import re
import math
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from cf_generator import CounterfactualGenerator, CounterfactualStep
from cf_simulator import CounterfactualSimulator, SimulationResult
from causal_scorer import CausalScorer, StepCausalScore

logger = logging.getLogger(__name__)


@dataclass
class CFPRMResult:
    """Full result from CF-PRM for a single reasoning chain."""
    problem: str
    steps: List[str]
    step_scores: List[StepCausalScore]
    first_error_step: Optional[int]   # index of first causally-incorrect step
    chain_score: float                # overall chain quality score
    explanation: str                  # human-readable causal explanation

    # GenPRM-compatible output
    @property
    def genprm_compatible_scores(self) -> List[float]:
        """Return per-step scores in [0,1] range, compatible with GenPRM API."""
        return [s.reward_score for s in self.step_scores]

    @property
    def predicted_error_step(self) -> Optional[int]:
        """First step with negative causal effect (1-indexed)."""
        return self.first_error_step + 1 if self.first_error_step is not None else None


class CFPRM:
    """
    Counterfactual Process Reward Model.

    Usage:
        cfprm = CFPRM(policy_model, tokenizer)
        result = cfprm.score_chain(problem, steps, ground_truth)
        print(result.explanation)
    """

    def __init__(
        self,
        model,                    # vLLM model (used for both CF generation and simulation)
        tokenizer,
        cf_mode: str = 'llm',    # 'llm' or 'rule'
        k_counterfactuals: int = 3,
        n_simulations: int = 3,
        cf_temperature: float = 0.8,
        sim_temperature: float = 0.6,
        max_tokens: int = 1024,
        aggregation: str = 'mean',
        normalization: str = 'global',
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.k = k_counterfactuals
        self.n_sim = n_simulations

        # Initialize components
        self.cf_generator = CounterfactualGenerator(
            model=model if cf_mode == 'llm' else None,
            mode=cf_mode,
            temperature=cf_temperature,
            max_tokens=512,
        )

        self.cf_simulator = CounterfactualSimulator(
            model=model,
            tokenizer=tokenizer,
            temperature=sim_temperature,
            max_tokens=max_tokens,
            n_samples=n_simulations,
        )

        self.causal_scorer = CausalScorer(
            aggregation=aggregation,
            normalization=normalization,
        )

        # Answer grader (compatible with GenPRM's grader)
        self._grader = None

    def set_grader(self, grader):
        """Set the answer grader function. grader(pred, gold) -> bool."""
        self._grader = grader

    def score_chain(
        self,
        problem: str,
        steps: List[str],
        ground_truth: Optional[str] = None,
        factual_correctness: Optional[float] = None,
    ) -> CFPRMResult:
        """
        Score a reasoning chain using causal inference.

        Args:
            problem: The math problem
            steps: List of reasoning steps
            ground_truth: Correct answer (for evaluating simulated paths)
            factual_correctness: P(correct) for original chain.
                                 If None, estimated from ground_truth and steps.

        Returns:
            CFPRMResult with per-step causal scores
        """
        if not steps:
            return self._empty_result(problem)

        # Step 1: Estimate factual correctness if not provided
        if factual_correctness is None:
            factual_correctness = self._estimate_factual_correctness(
                problem, steps, ground_truth
            )

        # Step 2: For each step, generate counterfactuals and simulate
        cf_results = {}
        for i, step in enumerate(steps):
            context = '\n'.join(steps[:i])  # preceding steps

            # Generate counterfactuals
            counterfactuals = self.cf_generator.generate(
                step=step,
                context=context,
                k=self.k,
            )

            # Simulate each counterfactual
            sim_results_per_cf = []
            for cf in counterfactuals:
                sim_results = self.cf_simulator.simulate(
                    problem=problem,
                    prefix_steps=steps[:i],
                    cf_step=cf.counterfactual,
                    perturbation_type=cf.perturbation_type,
                    ground_truth=ground_truth,
                    grader=self._grader,
                )
                sim_results_per_cf.append(sim_results)

            cf_results[i] = (counterfactuals, sim_results_per_cf)

        # Step 3: Compute causal scores
        step_scores = self.causal_scorer.compute_step_scores(
            steps=steps,
            factual_correctness=factual_correctness,
            cf_results=cf_results,
        )

        # Step 4: Find first error
        first_error = self._find_first_error(step_scores)

        # Step 5: Compute chain score
        chain_score = self._compute_chain_score(step_scores)

        # Step 6: Generate explanation
        explanation = self.causal_scorer.format_explanation(step_scores)

        return CFPRMResult(
            problem=problem,
            steps=steps,
            step_scores=step_scores,
            first_error_step=first_error,
            chain_score=chain_score,
            explanation=explanation,
        )

    def _estimate_factual_correctness(
        self,
        problem: str,
        steps: List[str],
        ground_truth: Optional[str],
    ) -> float:
        """Estimate P(correct | original chain) using the last step's answer."""
        if ground_truth is None or self._grader is None:
            return 0.5  # uncertain

        # Extract answer from last step
        last_step = steps[-1] if steps else ''
        predicted = self.cf_simulator._extract_answer(last_step)

        if predicted is None:
            return 0.0

        try:
            return 1.0 if self._grader(predicted, ground_truth) else 0.0
        except Exception:
            return 0.5

    def _find_first_error(
        self,
        step_scores: List[StepCausalScore],
    ) -> Optional[int]:
        """Find the index of the first causally incorrect step."""
        errors = self.causal_scorer.find_causal_errors(step_scores)
        return min(errors) if errors else None

    def _compute_chain_score(
        self,
        step_scores: List[StepCausalScore],
    ) -> float:
        """
        Compute overall chain quality score.

        Uses weighted average of step scores, with higher weight on
        steps with higher confidence and higher absolute causal effect.
        """
        if not step_scores:
            return 0.5

        weighted_scores = []
        weights = []

        for s in step_scores:
            weight = max(s.confidence, 0.1)  # at least 0.1 weight
            weighted_scores.append(s.reward_score * weight)
            weights.append(weight)

        return sum(weighted_scores) / sum(weights)

    def _empty_result(self, problem: str) -> CFPRMResult:
        """Return empty result for empty step lists."""
        return CFPRMResult(
            problem=problem,
            steps=[],
            step_scores=[],
            first_error_step=None,
            chain_score=0.5,
            explanation="No steps to analyze.",
        )

    # -------- GenPRM-compatible interface --------

    def get_reward_score_genprm_format(
        self,
        problem: str,
        steps: List[str],
        ground_truth: Optional[str] = None,
    ) -> Dict:
        """
        GenPRM-compatible interface: returns per-step scores and first error.

        Compatible with GenPRM's prm_evaluate.py output format.
        """
        result = self.score_chain(problem, steps, ground_truth)

        return {
            'per_step_scores': result.genprm_compatible_scores,
            'first_error_step': result.predicted_error_step,
            'chain_score': result.chain_score,
            'causal_explanation': result.explanation,
        }
