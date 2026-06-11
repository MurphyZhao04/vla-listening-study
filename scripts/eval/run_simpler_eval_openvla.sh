#!/bin/bash
# OpenVLA baseline on SimplerEnv-Instruct.
# Sub-script idea: 复用作者的 situated_*.sh / aggregation_*.sh 的 env 列表，
# 但通过 sed 把 --policy-model cogact 替换为 --policy-model openvla + 指向 openvla ckpt.
set -e

ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
OPENVLA_CKPT="${INSTRUCTVLA_ROOT}/ckpt/openvla-7b"
GPU_LIST=${1:-"1,3,4,5,6,7"}
IFS=',' read -ra GPUS <<< "$GPU_LIST"
NGPU=${#GPUS[@]}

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

OUT_ROOT=${INSTRUCTVLA_ROOT}/runs/our_eval_openvla_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT_ROOT/log"
echo "output: $OUT_ROOT  GPUs=$GPU_LIST"
export PERTURB_LOG_DIR="$OUT_ROOT/results"
mkdir -p "$PERTURB_LOG_DIR"

# Patch sub-scripts: cogact -> openvla, ckpt path 指向 openvla-7b
PATCH_DIR=$(mktemp -d)
SUBS=(situated_1 situated_2 situated_3 aggregation_1 aggregation_2 aggregation_3 aggregation_4 aggregation_5)
for sub in "${SUBS[@]}"; do
    src="$ROOT/SimplerEnv/scripts_self/${sub}.sh"
    dst="$PATCH_DIR/${sub}.sh"
    sed 's|--policy-model cogact|--policy-model openvla|g' "$src" > "$dst"
    chmod +x "$dst"
done

pids=()
for i in "${!SUBS[@]}"; do
    sub="${SUBS[$i]}"
    gpu="${GPUS[$((i % NGPU))]}"
    sublog="$OUT_ROOT/log/log_${sub}.log"
    echo "  -> $sub on GPU $gpu"
    bash "$PATCH_DIR/${sub}.sh" "$OPENVLA_CKPT" "$gpu" > "$sublog" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "all done at $(date)"

echo
python "$ROOT/SimplerEnv/calc_instruction_folliowing.py" --results-dir "$PERTURB_LOG_DIR"
