#!/bin/bash
# Phase 2 LIBERO per-suite full eval: 10 tasks × 50 trials × 5 perturb modes
# Args: SUITE (goal|spatial|object|10) GPU_ID
set -e

SUITE=${1:?"usage: $0 <suite: goal|spatial|object|10> <gpu_id>"}
GPU_ID=${2:?"usage: $0 <suite> <gpu_id>"}

ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
CKPT_DIR="${INSTRUCTVLA_ROOT}/ckpt/instructvla_pretraining_v2_libero_${SUITE}_wrist-image_aug"
CKPT=$(ls "$CKPT_DIR/checkpoints/"*.pt | head -1)
[ -z "$CKPT" ] && { echo "no ckpt under $CKPT_DIR"; exit 2; }

cd "$ROOT"

source ${HOME}/miniconda3/etc/profile.d/conda.sh
conda activate instructvla

export PYTHONPATH="$ROOT:${INSTRUCTVLA_ROOT}/LIBERO:$PYTHONPATH"
export LD_LIBRARY_PATH=${CONDA_PREFIX:-/path/to/conda/envs/instructvla}/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=${CONDA_PREFIX:-/path/to/conda/envs/instructvla}/lib/python3.10/site-packages/nvidia/cudnn/lib/libcudnn_ops_infer.so.8
export TF_CPP_MIN_LOG_LEVEL=3
export MUJOCO_GL=egl

LOG_ROOT=${INSTRUCTVLA_ROOT}/runs/phase2_libero_${SUITE}_full_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG_ROOT"
echo "suite=$SUITE  gpu=$GPU_ID  ckpt=$(basename $CKPT)  output=$LOG_ROOT"

run_one() {
    local mode=$1
    echo
    echo "==================== libero_${SUITE} FULL mode: $mode ===================="
    date
    INSTRUCTION_PERTURBATION=$mode \
    CUDA_VISIBLE_DEVICES=${GPU_ID} python deploy/libero/run_libero_eval.py \
      --model_family instruct_vla \
      --pretrained_checkpoint "$CKPT" \
      --task_suite_name libero_${SUITE} \
      --num_trials_per_task 50 \
      --local_log_dir "$LOG_ROOT" \
      --use_length -1 \
      --center_crop True
}

for mode in orig para conflict empty noise; do
    run_one "$mode"
done

echo
echo "==================== full summary (libero_${SUITE}) ===================="
date
python "$ROOT/doc_agent/bench/iss_libero.py" "$LOG_ROOT"
