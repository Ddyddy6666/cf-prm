# CF-PRM: Counterfactual Process Reward Model

Counterfactual causal inference for step-level reasoning verification.

## Core Idea

Instead of "is this step correct?" → "what would happen if this step were different?"

```
causal_effect(step_i) = P(correct | do(step_i)) - P(correct | do(step_i'))
```

## Project Structure

```
cfprm/
├── src/
│   ├── cf_generator.py        # Counterfactual generation module
│   ├── cf_simulator.py         # Counterfactual path simulation
│   ├── causal_scorer.py        # Causal effect computation
│   ├── train.py                # CF-PRM training
│   └── eval.py                 # Evaluation on benchmarks
├── configs/
│   └── default.yaml            # Hyperparameter configs
├── scripts/
│   ├── reproduce_baseline.sh   # GenPRM baseline reproduction
│   ├── build_cf_data.sh        # Counterfactual data construction
│   ├── train_cfprm.sh          # CF-PRM training
│   └── eval_all.sh             # Full benchmark evaluation
├── data/                       # Training data (gitignored, download separately)
├── results/                    # Experiment results
├── notebooks/                  # Analysis notebooks
└── paper/                      # LaTeX paper drafts
```

## Branches

- `main` — stable, reviewed code
- `exp/*` — experiment branches (e.g., `exp/v1-baseline`, `exp/v2-cfprm`)
- `feat/*` — feature branches

## Baselines

- GenPRM (AAAI 2026) — primary baseline
- ThinkPRM, SPC, DG-PRM — secondary baselines

## Benchmarks

- ProcessBench (primary)
- PRMBench (ACL 2025)
- MATH-500 Best-of-N
- AIME 2024
- GPQA-Diamond (OOD)
- LiveCodeBench (OOD)
