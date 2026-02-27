#!/bin/bash
# EvoLMM 7B Model Evaluation Script
# Usage: bash eval_7b_step500.sh [task]

set -e

TASK=${1:-"chartqa"}
OUTPUT_DIR="eval_results/step_00500"
CHECKPOINT_PATH="runs/Qwen2.5-VL-7B-Instruct_1772176024/step_00500/solver"
BASE_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"

echo "=========================================="
echo "EvoLMM 7B Evaluation - Step 500"
echo "=========================================="
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Base Model: $BASE_MODEL"
echo "Task: $TASK"
echo "Output: $OUTPUT_DIR"
echo "=========================================="

# Check if checkpoint exists
if [ ! -d "$CHECKPOINT_PATH" ]; then
    echo "ERROR: Checkpoint not found at $CHECKPOINT_PATH"
    echo "Training may not have completed yet."
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

cd /storage/home/lqiu/EvoLMM/Evaluation/lmms-eval

# Run evaluation
accelerate launch --num_processes=1 --main_process_port=12347 -m lmms_eval \
    --model qwen2_5_vl_our \
    --model_args "pretrained=${BASE_MODEL},base_model=${BASE_MODEL},lora_path=/storage/home/lqiu/EvoLMM/${CHECKPOINT_PATH},max_pixels=12845056,interleave_visuals=False" \
    --tasks "$TASK" \
    --batch_size 1 \
    --output_path "/storage/home/lqiu/EvoLMM/$OUTPUT_DIR" \
    --log_samples

echo "=========================================="
echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="
