#!/bin/bash
# Monitor training completion and run evaluation
# Usage: bash monitor_and_eval.sh

LOG_FILE="/storage/home/lqiu/EvoLMM/runs/Qwen2.5-VL-7B-Instruct_1772176024/iter_log.jsonl"
CHECKPOINT_DIR="/storage/home/lqiu/EvoLMM/runs/Qwen2.5-VL-7B-Instruct_1772176024/step_00500"
TARGET_STEP=500

echo "=========================================="
echo "Monitoring training progress..."
echo "Target: Step $TARGET_STEP"
echo "=========================================="

while true; do
    # Get current step
    CURRENT_STEP=$(tail -1 "$LOG_FILE" 2>/dev/null | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(d['step'])" 2>/dev/null || echo "0")
    
    # Check if training process is still running
    TRAINING_PID=$(pgrep -f "train.py.*7B" || echo "")
    
    echo "[$(date '+%H:%M:%S')] Current step: $CURRENT_STEP / $TARGET_STEP"
    
    # Check if we've reached the target
    if [ "$CURRENT_STEP" -ge "$TARGET_STEP" ]; then
        echo ""
        echo "=========================================="
        echo "Training reached step $TARGET_STEP!"
        echo "=========================================="
        break
    fi
    
    # Check if training stopped unexpectedly
    if [ -z "$TRAINING_PID" ] && [ "$CURRENT_STEP" -lt "$TARGET_STEP" ]; then
        echo ""
        echo "WARNING: Training process not running but step $CURRENT_STEP < $TARGET_STEP"
        echo "Waiting to see if it resumes..."
    fi
    
    sleep 60  # Check every minute
done

# Wait for checkpoint to be saved
echo "Waiting for checkpoint to be saved..."
sleep 30

# Verify checkpoint exists
if [ -d "$CHECKPOINT_DIR" ] && [ -f "$CHECKPOINT_DIR/SAVE_OK" ]; then
    echo "Checkpoint verified at $CHECKPOINT_DIR"
    echo ""
    echo "=========================================="
    echo "Starting evaluation..."
    echo "=========================================="
    
    cd /storage/home/lqiu/EvoLMM
    bash eval_7b_step500.sh chartqa 2>&1 | tee eval_7b_step500.log
else
    echo "ERROR: Checkpoint not found or incomplete at $CHECKPOINT_DIR"
    ls -la "$CHECKPOINT_DIR" 2>/dev/null || echo "Directory does not exist"
fi
