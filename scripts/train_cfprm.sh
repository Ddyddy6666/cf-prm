#!/bin/bash
# Train CF-PRM on counterfactual data
# Usage: bash scripts/train_cfprm.sh [lora_r] [epochs]
# Creates a new git branch for this experiment run

set -e

LORA_R=${1:-64}
EPOCHS=${2:-3}
LR=${3:-"2e-6"}

SERVER="myserver"
REMOTE_DIR="/home/user/duduanyang"
CODE_DIR="${REMOTE_DIR}/cfprm"
MODEL_DIR="${REMOTE_DIR}/models/GenPRM-1.5B"
CF_DATA_DIR="${REMOTE_DIR}/data/cfprm_data"
OUTPUT_DIR="${REMOTE_DIR}/results/cfprm_train/lora_r${LORA_R}_ep${EPOCHS}"
SESSION="cfprm_train_r${LORA_R}"

# Create experiment branch locally
BRANCH="exp/train-lora_r${LORA_R}-ep${EPOCHS}-lr${LR}"
git checkout -b ${BRANCH} 2>/dev/null || git checkout ${BRANCH}
echo "On branch: ${BRANCH}"

# Sync code
echo "[Step 1] Syncing code to server..."
rsync -avz --exclude='*.pyc' --exclude='__pycache__' --exclude='.git' \
  /Users/duduanyang/Auto-claude-code-research-in-sleep/projects/llm_reasoning/cfprm/ \
  ${SERVER}:${CODE_DIR}/

# Launch training
echo "[Step 2] Launching training..."
ssh ${SERVER} "
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate aris
  mkdir -p ${OUTPUT_DIR}
  screen -dmS ${SESSION} bash -c '
    cd ${CODE_DIR}/src && \
    pip install peft accelerate -q && \
    python train.py \\
      --model_path ${MODEL_DIR} \\
      --cf_data_dir ${CF_DATA_DIR} \\
      --output_dir ${OUTPUT_DIR} \\
      --batch_size 2 \\
      --grad_accum 16 \\
      --lr ${LR} \\
      --epochs ${EPOCHS} \\
      --lora_r ${LORA_R} \\
      --lora_alpha $((LORA_R * 2)) \\
      --use_lora \\
      --seed 42 \\
      2>&1 | tee ${OUTPUT_DIR}/train.log
  '
  echo "Training started in screen: ${SESSION}"
"

echo "Monitor: ssh ${SERVER} 'tail -f ${OUTPUT_DIR}/train.log'"
echo "Branch: ${BRANCH}"
