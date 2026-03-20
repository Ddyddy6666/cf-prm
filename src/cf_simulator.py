"""
Counterfactual Path Simulator for CF-PRM.

Given a counterfactual step at position i, simulates the continuation
of the reasoning chain from step i onwards, then evaluates the outcome.

This implements the core of do-calculus intervention:
  P(outcome | do(step_i = cf_step)) ≈ P(outcome | step_i = cf_step, step_{1..i-1})

The key insight: by replacing step_i with a counterfactual and re-generating
the continuation, we estimate what *would have happened* under intervention.
"""

import re
from typing import List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class SimulationResult:
    """Result of a counterfactual simulation."""
    cf_step: str               # the counterfactual step used
    continuation: str          # generated continuation from cf_step
    full_chain: str            # prefix + cf_step + continuation
    final_answer: Optional[str]  # extracted final answer (if any)
    is_correct: Optional[bool]   # whether the final answer is correct
    perturbation_type: str     # type of perturbation


CONTINUATION_PROMPT = """Continue solving the following math problem. The solution so far is given. Complete the remaining steps.

Problem: {problem}

Solution so far:
{prefix}

Continue from here (do NOT repeat the above steps, just continue):"""


class CounterfactualSimulator:
    """
    Simulates the counterfactual reasoning path.

    Given:
    - Original chain: [s1, s2, ..., s_{i-1}, s_i, s_{i+1}, ..., sn]
    - Counterfactual at position i: s_i'

    Simulates:
    - Counterfactual chain: [s1, s2, ..., s_{i-1}, s_i', s_{i+1}', ..., sn']
    """

    def __init__(
        self,
        model,              # vLLM model for continuation
        tokenizer,          # tokenizer
        temperature: float = 0.6,
        max_tokens: int = 1024,
        n_samples: int = 3,  # number of continuations to sample
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.n_samples = n_samples

        # Answer extraction patterns
        self._boxed_pattern = re.compile(r'\\boxed\{([^}]*)\}')
        self._answer_pattern = re.compile(
            r'(?:the answer is|answer:|=|\\boxed)\s*([\d\.\-\+\*/\(\)\s]+)',
            re.IGNORECASE
        )

    def simulate(
        self,
        problem: str,
        prefix_steps: List[str],
        cf_step: str,
        perturbation_type: str,
        ground_truth: Optional[str] = None,
        grader=None,
    ) -> List[SimulationResult]:
        """
        Simulate n_samples counterfactual continuations.

        Args:
            problem: Original math problem
            prefix_steps: Steps before the counterfactual step (s1..s_{i-1})
            cf_step: The counterfactual step (s_i')
            perturbation_type: Type of perturbation applied
            ground_truth: Correct answer for evaluation
            grader: Answer grader function

        Returns:
            List of SimulationResult objects
        """
        # Build prefix text
        prefix_text = '\n'.join(prefix_steps)
        cf_prefix = f"{prefix_text}\n{cf_step}" if prefix_text else cf_step

        # Build continuation prompt
        prompt = CONTINUATION_PROMPT.format(
            problem=problem,
            prefix=cf_prefix,
        )

        # Generate n_samples continuations
        from vllm import SamplingParams
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            n=self.n_samples,
        )
        outputs = self.model.generate([prompt], sampling_params)

        results = []
        for output in outputs[0].outputs:
            continuation = output.text.strip()
            full_chain = f"{cf_prefix}\n{continuation}"

            # Extract final answer
            final_answer = self._extract_answer(continuation)

            # Evaluate correctness
            is_correct = None
            if ground_truth is not None and grader is not None:
                try:
                    is_correct = grader(final_answer, ground_truth)
                except Exception:
                    is_correct = None

            results.append(SimulationResult(
                cf_step=cf_step,
                continuation=continuation,
                full_chain=full_chain,
                final_answer=final_answer,
                is_correct=is_correct,
                perturbation_type=perturbation_type,
            ))

        return results

    def _extract_answer(self, text: str) -> Optional[str]:
        """Extract the final answer from generated text."""
        # Try \boxed{...} first
        boxed = self._boxed_pattern.findall(text)
        if boxed:
            return boxed[-1].strip()

        # Try answer patterns
        answer_match = self._answer_pattern.search(text)
        if answer_match:
            return answer_match.group(1).strip()

        return None

    def estimate_correctness_rate(
        self,
        results: List[SimulationResult],
    ) -> float:
        """
        Estimate P(correct | do(step = cf_step)) from simulation results.

        Returns probability of reaching correct answer under counterfactual.
        """
        evaluated = [r for r in results if r.is_correct is not None]
        if not evaluated:
            return 0.5  # uncertain
        return sum(r.is_correct for r in evaluated) / len(evaluated)
