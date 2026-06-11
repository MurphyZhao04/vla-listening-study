#!/bin/bash
# OpenVLA 小规模 eval: 跑 situated_1 (Alt 代表) + aggregation_1 (Free 代表) on 单 GPU
# 共 ~12-15 envs × 16 trials，1 GPU × ~25-40 min
set -e
ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
CKPT=${INSTRUCTVLA_ROOT}/ckpt/openvla-7b
GPU_ID=${1:-4}

cd "$ROOT/SimplerEnv"
source ${HOME}/miniconda3/etc/profile.d/conda.sh
conda activate instructvla
export PYTHONPATH="$ROOT:$ROOT/SimplerEnv:$PYTHONPATH"
export DISPLAY=""
export TF_CPP_MIN_LOG_LEVEL=3
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=${CONDA_PREFIX:-/path/to/conda/envs/instructvla}/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
unset INSTRUCTION_PERTURBATION

OUT=${INSTRUCTVLA_ROOT}/runs/our_eval_openvla_small_$(date +%H%M%S)
mkdir -p "$OUT/log"
export PERTURB_LOG_DIR="$OUT/results"
mkdir -p "$PERTURB_LOG_DIR"
echo "out: $OUT  GPU=$GPU_ID"

PATCH=$(mktemp -d)
for sub in situated_1 aggregation_1; do
  sed 's|--policy-model cogact|--policy-model openvla|g' "$ROOT/SimplerEnv/scripts_self/${sub}.sh" > "$PATCH/${sub}.sh"
  chmod +x "$PATCH/${sub}.sh"
done

for sub in situated_1 aggregation_1; do
  echo "=== running $sub on GPU $GPU_ID ==="
  date
  bash "$PATCH/${sub}.sh" "$CKPT" "$GPU_ID" > "$OUT/log/log_${sub}.log" 2>&1
done
echo "all done at $(date)"
python "$ROOT/SimplerEnv/calc_instruction_folliowing.py" --results-dir "$PERTURB_LOG_DIR/openvla-7b/"
