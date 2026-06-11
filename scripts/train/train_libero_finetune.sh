#!/bin/bash
# Phase 4 small-scale fine-tune: resume from libero_goal pretrain ckpt, train 500 steps
# for a loss curve demo. GPU 1, ~30-40 min.
set -e
ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
cd "$ROOT"

source ${HOME}/miniconda3/etc/profile.d/conda.sh
conda activate instructvla

export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export TF_CPP_MIN_LOG_LEVEL=3
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29410
export GPUS_PER_NODE=1
export CUDA_VISIBLE_DEVICES=${1:-1}

CKPT=${INSTRUCTVLA_ROOT}/ckpt/instructvla_pretraining_v2_libero_goal_wrist-image_aug/checkpoints/step-039000-epoch-192-loss=0.0263.pt

python -m torch.distributed.run \
  --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_port 29410 \
  scripts/train_eagle_dual_v2_action_only_meta_query_v2_libero_wrist.py \
  --vla.base_vlm "ckpt/Eagle2-2B" \
  --vla.type prism-qwen25-dinosiglip-224px+0_5b \
  --vla.data_mix libero_goal_no_noops \
  --vla.expected_world_size 1 \
  --vla.global_batch_size 1 \
  --vla.per_device_batch_size 1 \
  --vla.max_steps 500 \
  --vla.train_strategy 'fsdp-full-shard' \
  --vla.learning_rate 5e-5 \
  --pretrained_checkpoint "$CKPT" \
  --is_resume False \
  --data_root_dir ${INSTRUCTVLA_ROOT}/data/libero_rlds \
  --run_root_dir ${INSTRUCTVLA_ROOT}/runs \
  --run_id phase4_finetune_libero_goal_500step_$(date +%H%M%S) \
  --image_aug True \
  --future_action_window_size 7 \
  --past_action_window_size 0 \
  --stage stage1 \
  --use_mm False \
  --fix_system1 False
