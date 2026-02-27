#!/bin/bash
# EvoLMM 7B Baseline Model Evaluation Script (No LoRA)
# Usage: bash eval_7b_baseline.sh [task]

set -e

TASK=${1:-"chartqa"}
OUTPUT_DIR="eval_results/baseline_7b"
BASE_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"

echo "=========================================="
echo "EvoLMM 7B Baseline Evaluation"
echo "=========================================="
echo "Base Model: $BASE_MODEL (No LoRA)"
echo "Task: $TASK"
echo "Output: $OUTPUT_DIR"
echo "=========================================="

# Create output directory
mkdir -p "$OUTPUT_DIR"

cd /storage/home/lqiu/EvoLMM/Evaluation/lmms-eval

# Run evaluation without LoRA adapter
accelerate launch --num_processes=1 --main_process_port=12348 -m lmms_eval \
    --model qwen2_5_vl \
    --model_args "pretrained=${BASE_MODEL},max_pixels=12845056,interleave_visuals=False" \
    --tasks "$TASK" \
    --batch_size 1 \
    --output_path "/storage/home/lqiu/EvoLMM/$OUTPUT_DIR" \
    --log_samples

echo "=========================================="
echo "Baseline Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="
