#!/bin/bash
# Stage 2 X-LoRA 扩大训练：bridge + fractal mix、更多 step
# Args: max_steps GPU_ID
set -e
ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
cd "$ROOT"
source ${HOME}/miniconda3/etc/profile.d/conda.sh
conda activate instructvla

export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export TF_CPP_MIN_LOG_LEVEL=3
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29421
export GPUS_PER_NODE=1
export CUDA_VISIBLE_DEVICES=${2:-3}

MAX_STEPS=${1:-5000}
STAGE1_CKPT=${INSTRUCTVLA_ROOT}/ckpt/pretraining_v2_query_64_lora/checkpoints/step-034500-epoch-08_unload_lora.pt

python -m torch.distributed.run \
  --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_port 29421 \
  scripts/train_eagle_dual_v2_action_only_meta_query_v2.py \
  --vla.base_vlm "ckpt/Eagle2-2B" \
  --vla.type prism-qwen25-dinosiglip-224px+0_5b \
  --vla.data_mix bridge_rt_1 \
  --vla.expected_world_size 1 \
  --vla.global_batch_size 1 \
  --vla.per_device_batch_size 1 \
  --vla.max_steps $MAX_STEPS \
  --vla.enable_gradient_checkpointing False \
  --vla.train_strategy 'fsdp-full-shard' \
  --vla.learning_rate 5e-5 \
  --pretrained_checkpoint "$STAGE1_CKPT" \
  --is_resume False \
  --data_root_dir ${INSTRUCTVLA_ROOT}/data/bridge_VLA_IT \
  --run_root_dir ${INSTRUCTVLA_ROOT}/runs \
  --run_id phase4_stage2_bigger_bridgert1_${MAX_STEPS}step_$(date +%H%M%S) \
  --image_aug True \
  --future_action_window_size 15 \
  --past_action_window_size 0 \
  --stage stage2 \
  --use_mm False \
  --fix_system1 True \
  --with_pointing False
