#!/bin/bash
# Reproduce GenPRM baseline on ProcessBench
# Usage: bash scripts/reproduce_baseline.sh

set -e

SERVER="myserver"
REMOTE_DIR="/home/user/duduanyang"
MODEL="GenPRM/GenPRM-1.5B"  # HuggingFace model ID
DATA_DIR="${REMOTE_DIR}/data/processbench"
OUTPUT_DIR="${REMOTE_DIR}/results/baseline"

echo "[Step 1] Downloading ProcessBench data..."
ssh ${SERVER} "
  eval \"\$(~/miniconda3/bin/conda shell.bash hook)\" && conda activate aris
  python3 -c \"
import os
from datasets import load_dataset
os.makedirs('${DATA_DIR}', exist_ok=True)
ds = load_dataset('Qwen/ProcessBench')
ds.save_to_disk('${DATA_DIR}')
print('ProcessBench downloaded to ${DATA_DIR}')
  \"
"

echo "[Step 2] Downloading GenPRM-1.5B model..."
ssh ${SERVER} "
  eval \"\$(~/miniconda3/bin/conda shell.bash hook)\" && conda activate aris
  python3 -c \"
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='GenPRM/GenPRM-1.5B',
    local_dir='${REMOTE_DIR}/models/GenPRM-1.5B',
)
print('Model downloaded')
  \"
"

echo "[Step 3] Running GenPRM baseline evaluation..."
ssh ${SERVER} "
  eval \"\$(~/miniconda3/bin/conda shell.bash hook)\" && conda activate aris
  mkdir -p ${OUTPUT_DIR}
  cd ${REMOTE_DIR}/GenPRM/src
  screen -dmS baseline bash -c '
    python prm_evaluation/prm_evaluate.py \\
      --reward_name_or_path ${REMOTE_DIR}/models/GenPRM-1.5B \\
      --data_path ${DATA_DIR} \\
      --split_out ${OUTPUT_DIR}/genprm_1.5b \\
      --analyze \\
      --verify \\
      --execute \\
      --tensor_parallel_size 1 \\
      2>&1 | tee ${OUTPUT_DIR}/baseline.log
  '
  echo 'Baseline evaluation started in screen session: baseline'
  echo 'Monitor with: ssh ${SERVER} screen -r baseline'
"

echo "Done! Check progress with: ssh ${SERVER} 'screen -r baseline'"
