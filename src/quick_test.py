"""
Quick sanity test for CF-PRM modules (no GPU required).
Runs in ~30 seconds to verify all components work correctly.

Usage: python src/quick_test.py
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def test_cf_generator():
    """Test CounterfactualGenerator in rule-based mode."""
    print("[Test 1] CounterfactualGenerator (rule mode)...")
    from cf_generator import CounterfactualGenerator

    gen = CounterfactualGenerator(mode='rule')

    step = "Since we have 3 apples and buy 5 more, the total is 3 + 5 = 8 apples."
    cfs = gen.generate(step, context="We start with some apples.", k=3)

    assert len(cfs) > 0, "Should generate at least 1 CF"
    for cf in cfs:
        assert cf.original == step
        assert cf.counterfactual != step
        assert cf.perturbation_type in [
            'numeric_change', 'operator_flip', 'assumption_negation'
        ]
    print(f"  Generated {len(cfs)} counterfactuals:")
    for cf in cfs:
        print(f"  [{cf.perturbation_type}] {cf.counterfactual[:80]}")
    print("  PASS")
    return cfs


def test_causal_scorer():
    """Test CausalScorer with mock data."""
    print("\n[Test 2] CausalScorer...")
    from causal_scorer import CausalScorer
    from cf_generator import CounterfactualStep
    from cf_simulator import SimulationResult

    scorer = CausalScorer()

    steps = [
        "We have 3 apples.",
        "We buy 5 more apples, so total = 3 + 5 = 8.",
        "Therefore the answer is 8.",
    ]

    # Mock CF results: step 1 is wrong (buying 50 instead of 5)
    mock_cf_results = {
        0: (
            [CounterfactualStep(
                original=steps[0],
                counterfactual="We have 10 apples.",
                perturbation_type='numeric_change',
                perturbation_desc='Changed 3 to 10'
            )],
            [[  # Simulations: mostly incorrect when step 0 changes
                SimulationResult(
                    cf_step="We have 10 apples.",
                    continuation="Total = 10 + 5 = 15.",
                    full_chain="",
                    final_answer="15",
                    is_correct=False,
                    perturbation_type='numeric_change'
                )
            ]]
        ),
        1: (
            [CounterfactualStep(
                original=steps[1],
                counterfactual="We buy 50 more apples, so total = 3 + 50 = 53.",
                perturbation_type='numeric_change',
                perturbation_desc='Changed 5 to 50'
            )],
            [[  # Simulations: incorrect when step 1 changes
                SimulationResult(
                    cf_step="We buy 50 more.",
                    continuation="Total = 53.",
                    full_chain="",
                    final_answer="53",
                    is_correct=False,
                    perturbation_type='numeric_change'
                )
            ]]
        ),
    }

    scores = scorer.compute_step_scores(
        steps=steps,
        factual_correctness=1.0,  # original chain is correct
        cf_results=mock_cf_results,
    )

    assert len(scores) == len(steps)
    # Steps with CFs should have non-zero causal effect
    assert scores[0].causal_effect != 0 or scores[1].causal_effect != 0

    print(f"  Step scores:")
    for s in scores:
        print(f"  Step {s.step_idx+1}: causal_effect={s.causal_effect:.3f}, "
              f"reward={s.reward_score:.3f}, correct={s.is_correct}")

    explanation = scorer.format_explanation(scores)
    print(f"  Explanation:\n{explanation}")
    print("  PASS")
    return scores


def test_step_parsing():
    """Test step parsing from solution text."""
    print("\n[Test 3] Step parsing...")
    from build_cf_data import parse_steps

    solution = """We start with 3 apples.

We buy 5 more apples, so total = 3 + 5 = 8.

Therefore the answer is 8."""

    steps = parse_steps(solution)
    assert len(steps) >= 2, f"Expected >= 2 steps, got {len(steps)}"
    print(f"  Parsed {len(steps)} steps")
    for i, s in enumerate(steps):
        print(f"  Step {i+1}: {s[:60]}")
    print("  PASS")


def test_cf_data_building():
    """Test building CF data from a mock sample."""
    print("\n[Test 4] CF data building (rule-based)...")
    from build_cf_data import process_sample_rule_based

    mock_sample = {
        'problem': 'If you have 3 apples and buy 5 more, how many do you have?',
        'solution': 'We start with 3 apples.\n\nWe buy 5 more, total = 3 + 5 = 8.\n\nThe answer is 8.',
        'ground_truth': '8',
        'labels': [1, 1, 1],  # all steps correct
    }

    result = process_sample_rule_based(mock_sample, k=3)
    assert result is not None
    assert 'cf_data' in result
    assert len(result['cf_data']) > 0

    print(f"  CF data entries: {len(result['cf_data'])}")
    for entry in result['cf_data']:
        print(f"  Step {entry['step_idx']}: "
              f"causal_effect={entry['causal_effect']:.3f}, "
              f"n_cfs={len(entry['counterfactuals'])}")
    print("  PASS")


def test_train_sample_building():
    """Test building training samples from CF data."""
    print("\n[Test 5] Training sample building...")
    from train import build_training_sample

    steps = [
        "We start with 3 apples.",
        "We buy 5 more, total = 8.",
        "The answer is 8.",
    ]

    sample = build_training_sample(
        problem="How many apples?",
        steps=steps,
        step_idx=1,
        cf_step="We buy 50 more, total = 53.",
        causal_effect=0.7,  # this step is very important
    )

    assert 'prompt' in sample
    assert 'verdict' in sample
    assert sample['verdict'] == 'Yes'  # high positive effect
    assert 'Yes' in sample['prompt'] or 'Causal Score' in sample['prompt']
    print(f"  Sample verdict: {sample['verdict']}")
    print(f"  Causal effect: {sample['causal_effect']}")
    print(f"  Prompt length: {len(sample['prompt'])} chars")
    print("  PASS")


def test_eval_metrics():
    """Test evaluation metric computation."""
    print("\n[Test 6] Evaluation metrics...")
    from eval import compute_metrics

    # Perfect predictions
    preds = [None, 2, 1, None]
    labels = [None, 2, 1, None]
    n_steps = [3, 3, 3, 3]

    metrics = compute_metrics(preds, labels, n_steps)
    assert metrics['f1'] == 1.0, f"F1 should be 1.0, got {metrics['f1']}"
    assert metrics['accuracy'] == 1.0
    print(f"  Perfect prediction metrics: F1={metrics['f1']:.3f}")

    # Worst case
    preds = [1, None]
    labels = [None, 1]
    n_steps = [3, 3]
    metrics = compute_metrics(preds, labels, n_steps)
    assert metrics['f1'] == 0.0
    print(f"  Worst case metrics: F1={metrics['f1']:.3f}")
    print("  PASS")


if __name__ == '__main__':
    print("=" * 50)
    print("CF-PRM Quick Sanity Tests")
    print("=" * 50)

    tests = [
        test_cf_generator,
        test_causal_scorer,
        test_step_parsing,
        test_cf_data_building,
        test_train_sample_building,
        test_eval_metrics,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 50)
    print(f"Results: {passed}/{passed+failed} tests passed")
    if failed == 0:
        print("All tests PASSED")
    else:
        print(f"{failed} tests FAILED")
    print("=" * 50)
