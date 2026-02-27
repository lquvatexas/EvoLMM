#!/bin/bash
# EvoLMM Evaluation Script
# Usage: bash run_eval.sh <checkpoint_path> [task]

set -e

# Default values
CHECKPOINT_PATH=${1:-""}
TASK=${2:-"chartqa"}
OUTPUT_DIR="eval_results"

if [ -z "$CHECKPOINT_PATH" ]; then
    # Find the latest checkpoint
    LATEST_RUN=$(ls -td /storage/home/lqiu/EvoLMM/runs/*/ 2>/dev/null | head -1)
    if [ -z "$LATEST_RUN" ]; then
        echo "No training runs found!"
        exit 1
    fi
    
    # Find the latest step checkpoint
    CHECKPOINT_PATH=$(ls -td ${LATEST_RUN}step_*/solver 2>/dev/null | head -1)
    if [ -z "$CHECKPOINT_PATH" ]; then
        echo "No checkpoints found in $LATEST_RUN"
        echo "Available contents:"
        ls -la "$LATEST_RUN"
        exit 1
    fi
fi

echo "=========================================="
echo "EvoLMM Evaluation"
echo "=========================================="
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Task: $TASK"
echo "Output: $OUTPUT_DIR"
echo "=========================================="

# Activate environment
source /opt/conda/etc/profile.d/conda.sh
conda activate evomllm

cd /storage/home/lqiu/EvoLMM/Evaluation/lmms-eval

# Run evaluation
accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl_our \
    --model_args "pretrained=Qwen/Qwen2.5-VL-3B-Instruct,base_model=Qwen/Qwen2.5-VL-3B-Instruct,lora_path=${CHECKPOINT_PATH},max_pixels=12845056,interleave_visuals=False" \
    --tasks "$TASK" \
    --batch_size 1 \
    --output_path "$OUTPUT_DIR" \
    --log_samples

echo "=========================================="
echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="
