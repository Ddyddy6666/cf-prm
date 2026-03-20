"""
Evaluation script for CF-PRM on ProcessBench and PRMBench.

Metrics:
- F1 score (primary metric for ProcessBench)
- Precision / Recall for error step detection
- Accuracy on correct/incorrect chain classification

Compatible with GenPRM's evaluation format for direct comparison.
"""

import os
import sys
import json
import argparse
import logging
from typing import List, Dict, Optional
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='CF-PRM Evaluation')

    # Model
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to base model (e.g., GenPRM/GenPRM-1.5B)')
    parser.add_argument('--tensor_parallel_size', type=int, default=1)

    # CF-PRM settings
    parser.add_argument('--cf_mode', type=str, default='rule',
                        choices=['rule', 'llm'],
                        help='Counterfactual generation mode')
    parser.add_argument('--k_counterfactuals', type=int, default=3,
                        help='Number of counterfactuals per step')
    parser.add_argument('--n_simulations', type=int, default=3,
                        help='Number of simulations per counterfactual')

    # Data
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to ProcessBench or PRMBench data')
    parser.add_argument('--benchmark', type=str, default='processbench',
                        choices=['processbench', 'prmbench', 'math500'])
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Max samples to evaluate (for debugging)')

    # Output
    parser.add_argument('--output_dir', type=str, default='results/eval')
    parser.add_argument('--run_name', type=str, default=None)

    # Baseline comparison
    parser.add_argument('--baseline_results', type=str, default=None,
                        help='Path to GenPRM baseline results for comparison')

    return parser.parse_args()


def load_processbench(data_path: str, max_samples: Optional[int] = None) -> List[Dict]:
    """Load ProcessBench dataset."""
    samples = []
    data_path = Path(data_path)

    if data_path.is_dir():
        # Load from directory (HuggingFace format)
        from datasets import load_from_disk
        dataset = load_from_disk(str(data_path))
        for item in dataset:
            samples.append(item)
    elif data_path.suffix == '.json':
        with open(data_path) as f:
            samples = json.load(f)
    elif data_path.suffix == '.jsonl':
        with open(data_path) as f:
            samples = [json.loads(line) for line in f if line.strip()]
    else:
        raise ValueError(f"Unknown data format: {data_path}")

    if max_samples:
        samples = samples[:max_samples]

    logger.info(f"Loaded {len(samples)} samples from {data_path}")
    return samples


def compute_metrics(
    predictions: List[Optional[int]],
    labels: List[Optional[int]],
    n_steps_list: List[int],
) -> Dict[str, float]:
    """
    Compute ProcessBench metrics.

    For ProcessBench:
    - Label = index of first error step (1-indexed), or None if correct
    - Prediction = predicted first error step, or None if predicted correct

    Metrics:
    - F1: harmonic mean of precision and recall on error detection
    - Accuracy: exact match of first error step
    """
    tp = fp = tn = fn = 0
    exact_matches = 0

    for pred, label, n_steps in zip(predictions, labels, n_steps_list):
        is_correct_label = (label is None)  # ground truth: chain is correct
        is_correct_pred = (pred is None)    # prediction: chain is correct

        if is_correct_label and is_correct_pred:
            tn += 1
            exact_matches += 1
        elif is_correct_label and not is_correct_pred:
            fp += 1  # false alarm
        elif not is_correct_label and is_correct_pred:
            fn += 1  # missed error
        else:  # both predict error
            tp += 1
            if pred == label:
                exact_matches += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = exact_matches / len(predictions) if predictions else 0.0
    total = tp + fp + tn + fn
    binary_acc = (tp + tn) / total if total > 0 else 0.0

    return {
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'accuracy': accuracy,  # exact step match
        'binary_accuracy': binary_acc,  # correct/incorrect classification
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'n_samples': len(predictions),
    }


def run_evaluation(
    cfprm,
    samples: List[Dict],
    benchmark: str,
    output_dir: str,
    run_name: str,
) -> Dict:
    """Run CF-PRM evaluation on a dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = []
    labels = []
    n_steps_list = []
    all_results = []

    for idx, sample in enumerate(samples):
        if idx % 50 == 0:
            logger.info(f"Processing {idx}/{len(samples)}...")

        # Parse sample based on benchmark format
        problem = sample.get('problem', sample.get('question', ''))
        steps = sample.get('steps', [])
        ground_truth = sample.get('answer', sample.get('ground_truth', None))
        label = sample.get('label', None)  # first error step (1-indexed) or None

        if isinstance(steps, str):
            # Split on newlines or step markers
            steps = [s.strip() for s in steps.split('\n') if s.strip()]

        # Run CF-PRM
        try:
            output = cfprm.get_reward_score_genprm_format(
                problem=problem,
                steps=steps,
                ground_truth=ground_truth,
            )
            pred_error_step = output['first_error_step']
        except Exception as e:
            logger.warning(f"Error on sample {idx}: {e}")
            pred_error_step = None

        predictions.append(pred_error_step)
        labels.append(label)
        n_steps_list.append(len(steps))

        all_results.append({
            'idx': idx,
            'problem': problem[:200],  # truncate for storage
            'n_steps': len(steps),
            'prediction': pred_error_step,
            'label': label,
        })

    # Compute metrics
    metrics = compute_metrics(predictions, labels, n_steps_list)

    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_file = output_dir / f"{run_name}_{timestamp}.json"
    with open(result_file, 'w') as f:
        json.dump({
            'metrics': metrics,
            'run_name': run_name,
            'benchmark': benchmark,
            'timestamp': timestamp,
            'predictions': all_results,
        }, f, indent=2)

    logger.info(f"Results saved to {result_file}")
    return metrics


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s'
    )

    args = parse_args()

    # Load model
    logger.info(f"Loading model from {args.model_path}")
    from vllm import LLM
    from transformers import AutoTokenizer

    model = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_chunked_prefill=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    # Initialize CF-PRM
    sys.path.insert(0, str(Path(__file__).parent))
    from cfprm import CFPRM
    from utils.grader import math_equal  # reuse GenPRM's grader

    cfprm = CFPRM(
        model=model,
        tokenizer=tokenizer,
        cf_mode=args.cf_mode,
        k_counterfactuals=args.k_counterfactuals,
        n_simulations=args.n_simulations,
    )
    cfprm.set_grader(math_equal)

    # Load data
    samples = load_processbench(args.data_path, args.max_samples)

    # Run evaluation
    run_name = args.run_name or f"cfprm_{args.cf_mode}_k{args.k_counterfactuals}"
    metrics = run_evaluation(
        cfprm=cfprm,
        samples=samples,
        benchmark=args.benchmark,
        output_dir=args.output_dir,
        run_name=run_name,
    )

    # Print results
    print("\n" + "=" * 50)
    print(f"CF-PRM Results on {args.benchmark}")
    print("=" * 50)
    print(f"F1:               {metrics['f1']:.4f}")
    print(f"Precision:        {metrics['precision']:.4f}")
    print(f"Recall:           {metrics['recall']:.4f}")
    print(f"Binary Accuracy:  {metrics['binary_accuracy']:.4f}")
    print(f"Exact Accuracy:   {metrics['accuracy']:.4f}")
    print(f"N samples:        {metrics['n_samples']}")
    print("=" * 50)

    # Compare to baseline if provided
    if args.baseline_results:
        with open(args.baseline_results) as f:
            baseline = json.load(f)
        baseline_f1 = baseline.get('metrics', {}).get('f1', 0)
        delta = metrics['f1'] - baseline_f1
        print(f"\nVs GenPRM baseline F1: {baseline_f1:.4f}")
        print(f"Delta: {delta:+.4f} ({'improvement' if delta > 0 else 'regression'})")


if __name__ == '__main__':
    main()
