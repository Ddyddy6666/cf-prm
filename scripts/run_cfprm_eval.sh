#!/bin/bash
# Run CF-PRM evaluation on ProcessBench
# Usage: bash scripts/run_cfprm_eval.sh [cf_mode] [k] [n_sim]

set -e

CF_MODE=${1:-"rule"}     # 'rule' or 'llm'
K=${2:-3}               # counterfactuals per step
N_SIM=${3:-3}           # simulations per counterfactual

SERVER="myserver"
REMOTE_DIR="/home/user/duduanyang"
CODE_DIR="${REMOTE_DIR}/cfprm"
MODEL_DIR="${REMOTE_DIR}/models/GenPRM-1.5B"
DATA_DIR="${REMOTE_DIR}/data/processbench"
OUTPUT_DIR="${REMOTE_DIR}/results/cfprm"
SESSION="cfprm_${CF_MODE}_k${K}"

echo "[CF-PRM Eval] mode=${CF_MODE}, k=${K}, n_sim=${N_SIM}"

# Sync code to server
echo "[Step 1] Syncing code to server..."
rsync -avz --exclude='*.pyc' --exclude='__pycache__' --exclude='.git' \
  /Users/duduanyang/Auto-claude-code-research-in-sleep/projects/llm_reasoning/cfprm/ \
  ${SERVER}:${CODE_DIR}/

echo "[Step 2] Launching evaluation on server..."
ssh ${SERVER} "
  eval \"\$(~/miniconda3/bin/conda shell.bash hook)\" && conda activate aris
  mkdir -p ${OUTPUT_DIR}
  screen -dmS ${SESSION} bash -c '
    cd ${CODE_DIR}/src && \
    python eval.py \\
      --model_path ${MODEL_DIR} \\
      --data_path ${DATA_DIR} \\
      --benchmark processbench \\
      --cf_mode ${CF_MODE} \\
      --k_counterfactuals ${K} \\
      --n_simulations ${N_SIM} \\
      --output_dir ${OUTPUT_DIR} \\
      --run_name cfprm_${CF_MODE}_k${K}_n${N_SIM} \\
      --tensor_parallel_size 1 \\
      2>&1 | tee ${OUTPUT_DIR}/${SESSION}.log
  '
  echo "CF-PRM evaluation started in screen: ${SESSION}"
"

echo "Monitor with: ssh ${SERVER} 'screen -r ${SESSION}'"
echo "Or check log: ssh ${SERVER} 'tail -f ${OUTPUT_DIR}/${SESSION}.log'"
