#!/bin/bash
# Phase 2 SimplerEnv-Instruct full eval: situated_{1..3} + aggregation_{1..5} = 8 sub-scripts
# 5 perturb modes × 8 sub-scripts. Spreads 8 sub-scripts across the available GPUs.
# Args: GPU_LIST (comma-separated, default "6,7")
set -e

ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
CKPT="$ROOT/ckpt/instructvla_finetune_v2_xlora_freeze_head_instruction/checkpoints/step-013500-epoch-01-loss=0.1093.pt"
GPU_LIST=${1:-"6,7"}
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
export LD_PRELOAD=${CONDA_PREFIX:-/path/to/conda/envs/instructvla}/lib/python3.10/site-packages/nvidia/cudnn/lib/libcudnn_ops_infer.so.8

OUT_ROOT=${INSTRUCTVLA_ROOT}/runs/phase2_simpler_full_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT_ROOT"
echo "simpler full output root: $OUT_ROOT  GPUs=${GPU_LIST}"

SUBS=(situated_1 situated_2 situated_3 aggregation_1 aggregation_2 aggregation_3 aggregation_4 aggregation_5)

run_mode() {
    local mode=$1
    local mode_dir="$OUT_ROOT/results__perturb-$mode"
    mkdir -p "$mode_dir"
    echo
    echo "==================== SIMPLER FULL mode: $mode ===================="
    date
    pids=()
    for i in "${!SUBS[@]}"; do
        sub="${SUBS[$i]}"
        gpu="${GPUS[$((i % NGPU))]}"
        sublog="$mode_dir/log_${sub}.log"
        echo "  -> $sub on GPU $gpu (log: $sublog)"
        INSTRUCTION_PERTURBATION=$mode PERTURB_LOG_DIR="$mode_dir" \
          bash ./scripts_self/${sub}.sh "$CKPT" "$gpu" > "$sublog" 2>&1 &
        pids+=("$!")
    done
    # wait for all sub-scripts of this mode to finish before next mode
    for pid in "${pids[@]}"; do wait "$pid"; done
    echo "mode $mode done at $(date)"
}

for mode in orig para conflict empty noise; do
    run_mode "$mode"
done

echo
echo "==================== full summary (simpler) ===================="
date
python "$ROOT/doc_agent/bench/iss.py" "$OUT_ROOT"
