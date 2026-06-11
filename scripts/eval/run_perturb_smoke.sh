#!/bin/bash
# Phase 2 smoke: 1 env x 5 perturbation modes x 1 trial
# Validates the perturb-hook + result-dir-suffix end-to-end before scaling up.
set -e

ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
CKPT="$ROOT/ckpt/instructvla_finetune_v2_xlora_freeze_head_instruction/checkpoints/step-013500-epoch-01-loss=0.1093.pt"
GPU_ID=${1:-0}

cd "$ROOT/SimplerEnv"

source ${HOME}/miniconda3/etc/profile.d/conda.sh
conda activate instructvla

export PYTHONPATH="$ROOT:$ROOT/SimplerEnv:$PYTHONPATH"
export DISPLAY=""
export TF_CPP_MIN_LOG_LEVEL=3
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json

SMOKE_OUT=${INSTRUCTVLA_ROOT}/runs/phase2_smoke_$(date +%Y%m%d_%H%M%S)
mkdir -p "$SMOKE_OUT"
echo "smoke output root: $SMOKE_OUT"

run_one() {
    local mode=$1
    echo
    echo "==================== perturb mode: $mode ===================="
    INSTRUCTION_PERTURBATION=$mode \
    PERTURB_LOG_DIR="$SMOKE_OUT/results__perturb-$mode" \
    CUDA_VISIBLE_DEVICES=${GPU_ID} python simpler_env/main_inference.py \
      --policy-model cogact --ckpt-path "${CKPT}" \
      --robot google_robot_static \
      --control-freq 3 --sim-freq 513 --max-episode-steps 80 \
      --env-name FreeGraspSingleBananaInScene-v0 --scene-name google_pick_coke_can_1_v4 \
      --robot-init-x 0.35 0.35 1 --robot-init-y 0.20 0.20 1 --obj-variation-mode xy \
      --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0.0 0.0 1 \
      --obj-init-x-range -0.35 -0.35 1 --obj-init-y-range 0.12 0.12 1 \
      --rgb-overlay-path ./ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png \
      --additional-env-build-kwargs urdf_version=recolor_cabinet_visual_matching_1
}

for mode in orig para conflict empty noise; do
    run_one "$mode"
done

echo
echo "==================== summary ===================="
python "$ROOT/doc_agent/bench/iss.py" "$SMOKE_OUT"
