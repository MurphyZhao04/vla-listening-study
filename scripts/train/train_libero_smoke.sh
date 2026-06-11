#!/bin/bash
# Phase 1 training smoke: 1 GPU, 2 steps on libero_goal
set -e
ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
cd $ROOT

export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export TF_CPP_MIN_LOG_LEVEL=3
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29400
export GPUS_PER_NODE=1
export CUDA_VISIBLE_DEVICES=0

python -m torch.distributed.run \
  --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_port 29400 \
  scripts/train_eagle_dual_v2_action_only_meta_query_v2_libero_wrist.py \
  --vla.base_vlm "ckpt/Eagle2-2B" \
  --vla.type prism-qwen25-dinosiglip-224px+0_5b \
  --vla.data_mix libero_goal_no_noops \
  --vla.expected_world_size 1 \
  --vla.global_batch_size 1 \
  --vla.per_device_batch_size 1 \
  --vla.max_steps 2 \
  --vla.train_strategy 'fsdp-full-shard' \
  --vla.learning_rate 5e-5 \
  --data_root_dir "${INSTRUCTVLA_ROOT}/data/libero_rlds" \
  --run_root_dir ${INSTRUCTVLA_ROOT}/runs \
  --run_id smoke_libero_goal_1gpu_2steps \
  --image_aug True \
  --future_action_window_size 7 \
  --past_action_window_size 0 \
  --is_resume False \
  --stage stage1 \
  --use_mm False \
  --fix_system1 False
