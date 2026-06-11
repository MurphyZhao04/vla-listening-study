#!/bin/bash
# Phase 4 Stage-2 X-LoRA fine-tune for instruction following:
#   - resume from Stage-1 LoRA pretrain (instructvla_pretraining_v2_query_64_lora)
#   - bridge data mix (16-shard subset, VLA-IT instruction diversity)
#   - --stage stage2  --fix_system1 True  --use_mm False
#   - 500 step on 1 GPU, batch=1
set -e
ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
cd "$ROOT"

source ${HOME}/miniconda3/etc/profile.d/conda.sh
conda activate instructvla

export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export TF_CPP_MIN_LOG_LEVEL=3
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29413
export GPUS_PER_NODE=1
export CUDA_VISIBLE_DEVICES=${1:-3}

STAGE1_CKPT=${INSTRUCTVLA_ROOT}/ckpt/pretraining_v2_query_64_lora/checkpoints/step-034500-epoch-08_unload_lora.pt

python -m torch.distributed.run \
  --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_port 29413 \
  scripts/train_eagle_dual_v2_action_only_meta_query_v2.py \
  --vla.base_vlm "ckpt/Eagle2-2B" \
  --vla.type prism-qwen25-dinosiglip-224px+0_5b \
  --vla.data_mix bridge \
  --vla.expected_world_size 1 \
  --vla.global_batch_size 1 \
  --vla.per_device_batch_size 1 \
  --vla.max_steps 2500 \
  --vla.enable_gradient_checkpointing False \
  --vla.train_strategy 'fsdp-full-shard' \
  --vla.learning_rate 5e-5 \
  --pretrained_checkpoint "$STAGE1_CKPT" \
  --is_resume False \
  --data_root_dir ${INSTRUCTVLA_ROOT}/data/bridge_VLA_IT \
  --run_root_dir ${INSTRUCTVLA_ROOT}/runs \
  --run_id phase4_stage2_xlora_bridge_2500step_$(date +%H%M%S) \
  --image_aug True \
  --future_action_window_size 15 \
  --past_action_window_size 0 \
  --stage stage2 \
  --use_mm False \
  --fix_system1 True \
  --with_pointing False
