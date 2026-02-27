#!/bin/bash
# Robust evaluation wrapper with retry logic
# Usage: bash robust_eval.sh [checkpoint_dir] [task]

set -o pipefail

CHECKPOINT_DIR=${1:-"runs/Qwen2.5-VL-7B-Instruct_1772176024/step_00500/solver"}
TASK=${2:-"chartqa"}
MAX_RETRIES=3
RETRY_DELAY=60  # seconds

LOG_FILE="eval_robust_$(date +%Y%m%d_%H%M%S).log"

echo "======================================"
echo "Robust Evaluation Wrapper"
echo "Checkpoint: $CHECKPOINT_DIR"
echo "Task: $TASK"
echo "Log: $LOG_FILE"
echo "======================================"

for attempt in $(seq 1 $MAX_RETRIES); do
    echo "[Attempt $attempt/$MAX_RETRIES] Starting evaluation..."

    # Run the evaluation
    bash eval_7b_step500.sh "$TASK" 2>&1 | tee -a "$LOG_FILE"
    exit_code=$?

    if [ $exit_code -eq 0 ]; then
        echo "[SUCCESS] Evaluation completed successfully!"
        exit 0
    fi

    echo "[FAILED] Attempt $attempt failed with exit code $exit_code"

    if [ $attempt -lt $MAX_RETRIES ]; then
        echo "Retrying in $RETRY_DELAY seconds..."
        sleep $RETRY_DELAY
    fi
done

echo "[ERROR] All $MAX_RETRIES attempts failed."
exit 1
