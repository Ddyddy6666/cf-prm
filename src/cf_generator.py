"""
Counterfactual Generator for CF-PRM.

Given a reasoning step, generates counterfactual alternatives by:
1. Identifying the key operation/claim in the step
2. Perturbing it minimally (operator flip, numeric change, assumption negation)
3. Ensuring the counterfactual is syntactically valid but semantically different

Design principles:
- Minimal perturbation: change as little as possible (for clean causal isolation)
- Diversity: generate k distinct counterfactuals per step
- Validity: counterfactuals must be syntactically coherent
"""

import re
import random
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class CounterfactualStep:
    """A counterfactual alternative for a reasoning step."""
    original: str           # original step text
    counterfactual: str     # counterfactual step text
    perturbation_type: str  # type of perturbation applied
    perturbation_desc: str  # human-readable description


PERTURBATION_PROMPT = """You are a mathematical reasoning expert. Given a reasoning step, generate {k} counterfactual alternatives.

A counterfactual alternative should:
1. Change ONE key operation, assumption, or numeric value
2. Be syntactically valid and coherent
3. Be clearly different from the original in a meaningful way
4. NOT be trivially wrong (e.g., don't just negate the whole step)

Original step: {step}

Preceding context: {context}

Generate {k} counterfactual alternatives. For each, specify:
- The type of perturbation (operator_flip / numeric_change / assumption_negation / method_substitution)
- The counterfactual step text

Format your response as:
[CF1]
Type: <perturbation_type>
Step: <counterfactual step text>

[CF2]
Type: <perturbation_type>
Step: <counterfactual step text>
..."""


class CounterfactualGenerator:
    """
    Generates counterfactual reasoning steps using an LLM.

    Supports two modes:
    - 'llm': uses an LLM to generate semantically meaningful counterfactuals
    - 'rule': uses rule-based perturbation for numeric/operator changes (faster)
    """

    def __init__(
        self,
        model=None,  # vLLM model or None for rule-based
        mode: str = 'llm',
        temperature: float = 0.8,
        max_tokens: int = 512,
    ):
        self.model = model
        self.mode = mode
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Rule-based patterns
        self._numeric_pattern = re.compile(r'\b(\d+(?:\.\d+)?)\b')
        self._operator_pattern = re.compile(r'\b(add|subtract|multiply|divide|plus|minus|times|equals|greater|less)\b', re.IGNORECASE)
        self._operator_map = {
            'add': 'subtract', 'subtract': 'add',
            'multiply': 'divide', 'divide': 'multiply',
            'plus': 'minus', 'minus': 'plus',
            'greater': 'less', 'less': 'greater',
        }

    def generate(
        self,
        step: str,
        context: str = "",
        k: int = 3,
    ) -> List[CounterfactualStep]:
        """
        Generate k counterfactual alternatives for a reasoning step.

        Args:
            step: The reasoning step to perturb
            context: Preceding reasoning steps for context
            k: Number of counterfactuals to generate

        Returns:
            List of CounterfactualStep objects
        """
        if self.mode == 'rule':
            return self._rule_based_generate(step, k)
        else:
            return self._llm_based_generate(step, context, k)

    def _rule_based_generate(
        self,
        step: str,
        k: int,
    ) -> List[CounterfactualStep]:
        """Fast rule-based counterfactual generation."""
        counterfactuals = []

        # Strategy 1: Numeric perturbation
        nums = self._numeric_pattern.findall(step)
        if nums:
            for num_str in nums[:min(k, len(nums))]:
                num = float(num_str)
                # Perturb by ±10-50%
                delta = num * random.uniform(0.1, 0.5) * random.choice([-1, 1])
                new_num = num + delta
                if new_num != 0 and abs(new_num) > 1e-6:
                    cf_step = step.replace(num_str, f"{new_num:.4g}", 1)
                    counterfactuals.append(CounterfactualStep(
                        original=step,
                        counterfactual=cf_step,
                        perturbation_type='numeric_change',
                        perturbation_desc=f"Changed {num_str} to {new_num:.4g}"
                    ))

        # Strategy 2: Operator flip
        ops = self._operator_pattern.findall(step)
        for op in ops[:1]:  # flip one operator
            flipped = self._operator_map.get(op.lower(), op)
            cf_step = re.sub(rf'\b{op}\b', flipped, step, count=1, flags=re.IGNORECASE)
            counterfactuals.append(CounterfactualStep(
                original=step,
                counterfactual=cf_step,
                perturbation_type='operator_flip',
                perturbation_desc=f"Changed '{op}' to '{flipped}'"
            ))

        # Pad with paraphrase if needed (placeholder)
        while len(counterfactuals) < k:
            # Minimal perturbation: negate a clause
            if 'not' not in step.lower() and 'no' not in step.lower():
                cf_step = step.rstrip('.') + ' (incorrect assumption)'
            else:
                cf_step = step.replace('not ', '', 1)
            counterfactuals.append(CounterfactualStep(
                original=step,
                counterfactual=cf_step,
                perturbation_type='assumption_negation',
                perturbation_desc='Negated key assumption'
            ))

        return counterfactuals[:k]

    def _llm_based_generate(
        self,
        step: str,
        context: str,
        k: int,
    ) -> List[CounterfactualStep]:
        """LLM-based counterfactual generation."""
        if self.model is None:
            raise ValueError("LLM model required for llm mode")

        prompt = PERTURBATION_PROMPT.format(
            k=k,
            step=step,
            context=context if context else "(no preceding context)"
        )

        from vllm import SamplingParams
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            n=1,
        )
        outputs = self.model.generate([prompt], sampling_params)
        response = outputs[0].outputs[0].text

        return self._parse_llm_response(step, response, k)

    def _parse_llm_response(
        self,
        original_step: str,
        response: str,
        k: int,
    ) -> List[CounterfactualStep]:
        """Parse LLM response into CounterfactualStep objects."""
        counterfactuals = []

        # Parse [CF1], [CF2], ... blocks
        cf_blocks = re.split(r'\[CF\d+\]', response)
        for block in cf_blocks:
            if not block.strip():
                continue

            type_match = re.search(r'Type:\s*(.+)', block)
            step_match = re.search(r'Step:\s*(.+?)(?=\n[A-Z]|$)', block, re.DOTALL)

            if type_match and step_match:
                cf_type = type_match.group(1).strip()
                cf_step = step_match.group(1).strip()
                counterfactuals.append(CounterfactualStep(
                    original=original_step,
                    counterfactual=cf_step,
                    perturbation_type=cf_type,
                    perturbation_desc=f"LLM-generated {cf_type}"
                ))

        # Fallback to rule-based if parsing failed
        if not counterfactuals:
            return self._rule_based_generate(original_step, k)

        return counterfactuals[:k]
