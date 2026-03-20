#!/bin/bash
# Build counterfactual training data from GenPRM's 23K MATH dataset
# Usage: bash scripts/build_cf_data.sh [cf_mode] [k]

set -e

CF_MODE=${1:-"rule"}  # 'rule' (fast) or 'llm' (high quality)
K=${2:-3}            # counterfactuals per step

SERVER="myserver"
REMOTE_DIR="/home/user/duduanyang"
CODE_DIR="${REMOTE_DIR}/cfprm"
RAW_DATA="${REMOTE_DIR}/data/genprm_math_23k"   # GenPRM's 23K training data
OUTPUT_DIR="${REMOTE_DIR}/data/cfprm_data"
SESSION="cf_data_build"

echo "[Build CF Data] mode=${CF_MODE}, k=${K}"

# Sync code
echo "[Step 1] Syncing code..."
rsync -avz --exclude='*.pyc' --exclude='__pycache__' --exclude='.git' \
  /Users/duduanyang/Auto-claude-code-research-in-sleep/projects/llm_reasoning/cfprm/ \
  ${SERVER}:${CODE_DIR}/

# Download GenPRM training data if needed
echo "[Step 2] Downloading GenPRM training data..."
ssh ${SERVER} '
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate aris
  python3 -c "
import os
from datasets import load_dataset
os.makedirs(\"'"${RAW_DATA}"'\", exist_ok=True)
ds = load_dataset(\"GenPRM/GenPRM-MATH-Data\")
ds.save_to_disk(\"'"${RAW_DATA}"'\")
print(\"GenPRM data downloaded\")
  "
'

# Build counterfactual data
echo "[Step 3] Building counterfactual data..."
ssh ${SERVER} "
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate aris
  mkdir -p ${OUTPUT_DIR}
  screen -dmS ${SESSION} bash -c '
    cd ${CODE_DIR}/src && \
    python build_cf_data.py \\
      --input_data ${RAW_DATA} \\
      --output_dir ${OUTPUT_DIR} \\
      --cf_mode ${CF_MODE} \\
      --k ${K} \\
      --n_workers 4 \\
      2>&1 | tee ${OUTPUT_DIR}/build.log
  '
  echo 'CF data build started in screen: ${SESSION}'
"

echo "Monitor: ssh ${SERVER} 'tail -f ${OUTPUT_DIR}/build.log'"
