#!/bin/bash
# Phase 2 LIBERO_goal full eval: 10 tasks × 50 trials × 5 perturb modes = 2500 episodes
# Single GPU, ~12-15 h. Designed to be runnable in background with monitoring.
set -e

ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
CKPT="${INSTRUCTVLA_ROOT}/ckpt/instructvla_pretraining_v2_libero_goal_wrist-image_aug/checkpoints/step-039000-epoch-192-loss=0.0263.pt"
GPU_ID=${1:-0}

cd "$ROOT"

source ${HOME}/miniconda3/etc/profile.d/conda.sh
conda activate instructvla

export PYTHONPATH="$ROOT:${INSTRUCTVLA_ROOT}/LIBERO:$PYTHONPATH"
export LD_LIBRARY_PATH=${CONDA_PREFIX:-/path/to/conda/envs/instructvla}/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=${CONDA_PREFIX:-/path/to/conda/envs/instructvla}/lib/python3.10/site-packages/nvidia/cudnn/lib/libcudnn_ops_infer.so.8
export TF_CPP_MIN_LOG_LEVEL=3
export MUJOCO_GL=egl

LOG_ROOT=${INSTRUCTVLA_ROOT}/runs/phase2_libero_goal_full_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG_ROOT"
echo "full eval output root: $LOG_ROOT"

run_one() {
    local mode=$1
    echo
    echo "==================== libero_goal FULL mode: $mode ===================="
    date
    INSTRUCTION_PERTURBATION=$mode \
    CUDA_VISIBLE_DEVICES=${GPU_ID} python deploy/libero/run_libero_eval.py \
      --model_family instruct_vla \
      --pretrained_checkpoint "$CKPT" \
      --task_suite_name libero_goal \
      --num_trials_per_task 50 \
      --local_log_dir "$LOG_ROOT" \
      --use_length -1 \
      --center_crop True
}

for mode in orig para conflict empty noise; do
    run_one "$mode"
done

echo
echo "==================== full summary ===================="
date
python "$ROOT/doc_agent/bench/iss_libero.py" "$LOG_ROOT"
