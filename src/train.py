"""
Training script for CF-PRM.

Fine-tunes a base model (DeepSeek-R1-Distill-1.5B) to:
1. Generate counterfactual step alternatives
2. Predict causal effects from (step, counterfactual) pairs
3. Output step-level judgments with causal reasoning

Training objective:
  Given: (problem, steps[:i], step_i, step_i', continuation)
  Predict: causal_effect(step_i) + generate causal explanation

Fine-tuning approach:
  - Base: DeepSeek-R1-Distill-1.5B (same as GenPRM)
  - Method: SFT on CF-augmented data
  - Optional: QLoRA for memory efficiency
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


CF_TRAIN_PROMPT = """You are a mathematical reasoning verifier that uses causal analysis.

Problem: {problem}

Reasoning chain so far:
{prefix}

Current step (Step {step_idx}):
{step}

Counterfactual alternative:
{cf_step}

Your task:
1. Analyze the CAUSAL CONTRIBUTION of the current step to reaching the correct answer
2. Consider: if we replaced this step with the counterfactual, what would happen?
3. Output your causal judgment

<causal_analysis>
Let me analyze the causal contribution of Step {step_idx}:

Original step: {step}
Counterfactual: {cf_step}

If the original step is used, the reasoning proceeds as: {factual_continuation_hint}
If the counterfactual is used, the reasoning would likely: {cf_continuation_hint}

Causal effect: The original step {causal_direction} the final answer.
</causal_analysis>

<judgment>
**Causal Score**: {causal_score:.3f}
**Verdict**: $\\boxed{{{verdict}}}
</judgment>"""


def build_training_sample(
    problem: str,
    steps: List[str],
    step_idx: int,
    cf_step: str,
    causal_effect: float,
    factual_continuation_hint: str = "",
    cf_continuation_hint: str = "",
) -> Dict:
    """
    Build a single training sample for CF-PRM.

    Args:
        problem: Math problem
        steps: All reasoning steps
        step_idx: Index of step being analyzed (1-indexed in prompt)
        cf_step: Counterfactual alternative
        causal_effect: Computed causal effect (factual - counterfactual)
        factual/cf_continuation_hint: Brief hints about continuations

    Returns:
        Dict with 'prompt' and 'completion' fields
    """
    prefix = '\n'.join(steps[:step_idx]) if step_idx > 0 else '(start of solution)'
    step = steps[step_idx]

    # Determine verdict and direction
    if causal_effect > 0.2:
        verdict = 'Yes'  # positive contribution
        causal_direction = 'positively contributes to'
    elif causal_effect < -0.2:
        verdict = 'No'  # negative contribution (error-causing)
        causal_direction = 'negatively affects'
    else:
        verdict = 'Yes'  # neutral/unclear → default correct
        causal_direction = 'has minimal effect on'

    prompt = CF_TRAIN_PROMPT.format(
        problem=problem,
        prefix=prefix,
        step_idx=step_idx + 1,
        step=step,
        cf_step=cf_step,
        factual_continuation_hint=factual_continuation_hint or 'correctly toward the answer',
        cf_continuation_hint=cf_continuation_hint or 'diverge from the correct path',
        causal_direction=causal_direction,
        causal_score=max(0.0, min(1.0, (causal_effect + 1.0) / 2.0)),
        verdict=verdict,
    )

    return {
        'prompt': prompt,
        'verdict': verdict,
        'causal_effect': causal_effect,
        'step_idx': step_idx,
    }


def load_cf_data(data_dir: str) -> List[Dict]:
    """Load counterfactual training data."""
    data_dir = Path(data_dir)
    samples = []

    for jsonl_file in data_dir.glob('*.jsonl'):
        with open(jsonl_file) as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))

    logger.info(f"Loaded {len(samples)} CF training samples from {data_dir}")
    return samples


def prepare_training_data(cf_samples: List[Dict]) -> List[Dict]:
    """Convert CF data to training format."""
    training_data = []

    for sample in cf_samples:
        problem = sample.get('problem', '')
        steps = sample.get('steps', [])
        cf_data = sample.get('cf_data', [])

        for step_cf in cf_data:
            step_idx = step_cf['step_idx']
            causal_effect = step_cf.get('causal_effect', 0.0)

            for cf_entry in step_cf.get('counterfactuals', []):
                cf_step = cf_entry['cf_step']

                train_sample = build_training_sample(
                    problem=problem,
                    steps=steps,
                    step_idx=step_idx,
                    cf_step=cf_step,
                    causal_effect=causal_effect,
                )
                training_data.append(train_sample)

    logger.info(f"Prepared {len(training_data)} training samples")
    return training_data


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--cf_data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--grad_accum', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-6)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--max_length', type=int, default=4096)
    parser.add_argument('--use_lora', action='store_true', default=True)
    parser.add_argument('--lora_r', type=int, default=64)
    parser.add_argument('--lora_alpha', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_steps', type=int, default=200)
    parser.add_argument('--eval_steps', type=int, default=200)
    parser.add_argument('--warmup_ratio', type=float, default=0.05)
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    args = parse_args()

    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, Trainer, DataCollatorForSeq2Seq,
    )
    from datasets import Dataset
    import random
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load CF data and prepare training samples
    cf_samples = load_cf_data(args.cf_data_dir)
    training_data = prepare_training_data(cf_samples)

    # Split train/val (95/5)
    random.shuffle(training_data)
    n_val = max(100, int(len(training_data) * 0.05))
    val_data = training_data[:n_val]
    train_data = training_data[n_val:]

    # Load model and tokenizer
    logger.info(f"Loading model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map='auto',
    )

    # Apply LoRA if requested
    if args.use_lora:
        from peft import LoraConfig, get_peft_model, TaskType
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                            'gate_proj', 'up_proj', 'down_proj'],
            bias='none',
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Tokenize datasets
    def tokenize(examples):
        inputs = tokenizer(
            examples['prompt'],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        inputs['labels'] = inputs['input_ids'].copy()
        return inputs

    train_dataset = Dataset.from_list(train_data).map(tokenize, batched=True)
    val_dataset = Dataset.from_list(val_data).map(tokenize, batched=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type='cosine',
        warmup_ratio=args.warmup_ratio,
        logging_steps=10,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        evaluation_strategy='steps',
        save_total_limit=3,
        load_best_model_at_end=True,
        bf16=True,
        dataloader_num_workers=2,
        report_to='none',
        seed=args.seed,
    )

    # Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, model=model, padding=True
        ),
    )

    logger.info("Starting training...")
    trainer.train()

    # Save final model
    output_path = Path(args.output_dir) / 'final'
    if args.use_lora:
        model.save_pretrained(output_path)
    else:
        trainer.save_model(str(output_path))
    tokenizer.save_pretrained(output_path)
    logger.info(f"Model saved to {output_path}")


if __name__ == '__main__':
    main()
