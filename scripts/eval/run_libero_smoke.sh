#!/bin/bash
# Phase 2 LIBERO smoke: 1 suite (libero_goal) x 1 task x 1 trial x 5 perturb modes
# Hardcoded to use libero_goal pretraining ckpt + skip past task 0.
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

SMOKE_OUT=${INSTRUCTVLA_ROOT}/runs/phase2_libero_smoke_$(date +%Y%m%d_%H%M%S)
mkdir -p "$SMOKE_OUT"
echo "smoke output root: $SMOKE_OUT"

run_one() {
    local mode=$1
    echo
    echo "==================== libero perturb mode: $mode ===================="
    INSTRUCTION_PERTURBATION=$mode \
    CUDA_VISIBLE_DEVICES=${GPU_ID} python deploy/libero/run_libero_eval.py \
      --model_family instruct_vla \
      --pretrained_checkpoint "$CKPT" \
      --task_suite_name libero_goal \
      --num_trials_per_task 1 \
      --local_log_dir "$SMOKE_OUT" \
      --use_length -1 \
      --center_crop True
}

for mode in orig para conflict empty noise; do
    run_one "$mode"
done

echo
echo "==================== summary ===================="
ls -la "$SMOKE_OUT"/
echo
for f in "$SMOKE_OUT"/EVAL-*.txt; do
    echo "--- $(basename $f) ---"
    grep -E "PERTURB|Current total success rate|Success: " "$f" | tail -20
done
