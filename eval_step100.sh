#!/bin/bash
# Evaluation script for EvoLMM step_00100 checkpoint
# Run: bash eval_step100.sh

set -e

# Configuration
CHECKPOINT_PATH="/storage/home/lqiu/EvoLMM/runs/Qwen2.5-VL-3B-Instruct_1772172043/step_00100/solver"
BASE_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
OUTPUT_DIR="/storage/home/lqiu/EvoLMM/eval_results/step_00100"
TASKS="chartqa"  # Can add: mathvista,ai2d,scienceqa

echo "=========================================="
echo "EvoLMM Evaluation - Step 100 Checkpoint"
echo "=========================================="
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Base Model: $BASE_MODEL"
echo "Tasks: $TASKS"
echo "Output: $OUTPUT_DIR"
echo "=========================================="

# Activate environment
source /opt/conda/etc/profile.d/conda.sh
conda activate evomllm

cd /storage/home/lqiu/EvoLMM/Evaluation/lmms-eval

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run evaluation with single GPU (simpler, more stable)
python -m lmms_eval \
    --model qwen2_5_vl_our \
    --model_args "pretrained=${BASE_MODEL},base_model=${BASE_MODEL},lora_path=${CHECKPOINT_PATH},max_pixels=12845056,interleave_visuals=False" \
    --tasks "$TASKS" \
    --batch_size 1 \
    --output_path "$OUTPUT_DIR" \
    --log_samples

echo "=========================================="
echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="
