#!/bin/bash
# OpenVLA wrapper smoke: 1 env x 1 trial 验证 wrapper 不崩
set -e
ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
CKPT=${INSTRUCTVLA_ROOT}/ckpt/openvla-7b
GPU_ID=${1:-2}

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
export PERTURB_LOG_DIR=${INSTRUCTVLA_ROOT}/runs/openvla_smoke_$(date +%H%M%S)
mkdir -p "$PERTURB_LOG_DIR"
echo "out: $PERTURB_LOG_DIR"

CUDA_VISIBLE_DEVICES=${GPU_ID} python simpler_env/main_inference.py \
  --policy-model openvla --ckpt-path "$CKPT" \
  --robot google_robot_static --policy-setup google_robot \
  --control-freq 3 --sim-freq 513 --max-episode-steps 80 \
  --env-name FreeGraspSingleBananaInScene-v0 --scene-name google_pick_coke_can_1_v4 \
  --robot-init-x 0.35 0.35 1 --robot-init-y 0.20 0.20 1 --obj-variation-mode xy \
  --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0.0 0.0 1 \
  --obj-init-x-range -0.35 -0.35 1 --obj-init-y-range 0.12 0.12 1 \
  --rgb-overlay-path ./ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png \
  --additional-env-build-kwargs urdf_version=recolor_cabinet_visual_matching_1
