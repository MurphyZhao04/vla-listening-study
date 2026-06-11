#!/bin/bash
# 复现论文协议: 用作者公开的 ckpt 跑 SimplerEnv-Instruct 全量评测 (situated_{1..3} + aggregation_{1..5})
# 8 个 sub-script 分配到指定 GPU 列表上 (默认 1,3,4,5,6,7 共 6 张)
# 不带任何 perturb（orig 模式），评测原生 Free vs Alt
set -e

ROOT=${HOME}/workspace/murphy/Roboverse_train/scripts/unitree_deploy/common/InstructVLA
CKPT="${INSTRUCTVLA_ROOT}/runs/phase4_stage2_bigger_bridgert1_5000step_132202--image_augstage2/checkpoints/step-005000-xlora-v3.pt"
GPU_LIST=${1:-"1,3,4,5,6,7"}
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
unset INSTRUCTION_PERTURBATION
unset PERTURB_LOG_DIR

OUT_ROOT=${INSTRUCTVLA_ROOT}/runs/our_eval_our_ckpt_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT_ROOT/log"
echo "output: $OUT_ROOT  GPUs=${GPU_LIST}  (NGPU=$NGPU)"

SUBS=(situated_1 situated_2 situated_3 aggregation_1 aggregation_2 aggregation_3 aggregation_4 aggregation_5)

# 让每个 sub-script 自己的 main_inference 把结果写到统一目录
export PERTURB_LOG_DIR="$OUT_ROOT/results"
mkdir -p "$PERTURB_LOG_DIR"

pids=()
for i in "${!SUBS[@]}"; do
    sub="${SUBS[$i]}"
    gpu="${GPUS[$((i % NGPU))]}"
    sublog="$OUT_ROOT/log/log_${sub}.log"
    echo "  -> $sub on GPU $gpu (log: $sublog)"
    bash ./scripts_self/${sub}.sh "$CKPT" "$gpu" > "$sublog" 2>&1 &
    pids+=("$!")
done

for pid in "${pids[@]}"; do wait "$pid"; done
echo "all 8 sub-scripts done at $(date)"

echo
echo "==================== summary ===================="
python "$ROOT/SimplerEnv/calc_instruction_folliowing.py" --results-dir "$PERTURB_LOG_DIR"
