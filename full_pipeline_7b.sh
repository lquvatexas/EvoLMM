#!/bin/bash
# =============================================================================
# EvoLMM Full Pipeline Script with tmux
# Downloads data, runs training, and evaluates the model
# Network-resilient: runs in tmux session, survives disconnections
# =============================================================================
# Usage:
#   ./full_pipeline_7b.sh              # Run everything in a new tmux session
#   ./full_pipeline_7b.sh --attach     # Attach to existing session
#   ./full_pipeline_7b.sh --status     # Check pipeline status
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SESSION_NAME="evolmm_7b_pipeline"
LOG_DIR="$SCRIPT_DIR/pipeline_logs"
PIPELINE_LOG="$LOG_DIR/pipeline_$(date +%Y%m%d_%H%M%S).log"

# Configuration
MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
TOTAL_STEPS=500
NUM_IMAGES=1000  # Download more images for better training

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_header() {
    echo -e "${BLUE}======================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}======================================${NC}"
}

print_status() {
    echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

# Check if tmux session exists
session_exists() {
    tmux has-session -t "$SESSION_NAME" 2>/dev/null
}

# Attach to existing session
attach_session() {
    if session_exists; then
        echo "Attaching to existing session: $SESSION_NAME"
        tmux attach-session -t "$SESSION_NAME"
    else
        print_error "Session '$SESSION_NAME' does not exist."
        echo "Run './full_pipeline_7b.sh' to start a new pipeline."
        exit 1
    fi
}

# Check pipeline status
check_status() {
    print_header "Pipeline Status"
    
    if session_exists; then
        echo -e "${GREEN}✓ tmux session '$SESSION_NAME' is running${NC}"
        echo ""
        echo "Recent log output:"
        echo "-------------------"
        if [ -f "$LOG_DIR/current_pipeline.log" ]; then
            tail -20 "$LOG_DIR/current_pipeline.log"
        else
            echo "No log file found"
        fi
        echo ""
        echo "To attach: tmux attach -t $SESSION_NAME"
    else
        echo -e "${YELLOW}✗ No active pipeline session${NC}"
    fi
    
    # Check for completed runs
    echo ""
    echo "Completed runs:"
    ls -la runs/ 2>/dev/null | grep "Qwen2.5-VL-7B" || echo "  No 7B runs found"
    
    echo ""
    echo "Evaluation results:"
    ls -la eval_results/ 2>/dev/null || echo "  No eval results found"
}

# Main pipeline function (runs inside tmux)
run_pipeline() {
    mkdir -p "$LOG_DIR"
    exec > >(tee -a "$PIPELINE_LOG") 2>&1
    ln -sf "$PIPELINE_LOG" "$LOG_DIR/current_pipeline.log"
    
    print_header "EvoLMM 7B Full Pipeline"
    print_status "Started at $(date)"
    print_status "Log file: $PIPELINE_LOG"
    
    # =========================================================================
    # STEP 1: Download Training Data
    # =========================================================================
    print_header "Step 1: Downloading Training Data"
    
    print_status "Downloading $NUM_IMAGES ChartQA images..."
    
    python3 << EOF
from datasets import load_dataset
from PIL import Image
from io import BytesIO
import os

os.makedirs("images/train/chartqa", exist_ok=True)

print("Loading ChartQA dataset...")
ds = load_dataset("ahmed-masry/ChartQA", split="train")

total = min($NUM_IMAGES, len(ds))
print(f"Downloading {total} images...")

for i, sample in enumerate(ds):
    if i >= total:
        break
    img_data = sample["image"]
    if isinstance(img_data, bytes):
        img = Image.open(BytesIO(img_data)).convert("RGB")
    else:
        img = img_data.convert("RGB")
    
    img.save(f"images/train/chartqa/{i:04d}.png")
    if (i + 1) % 100 == 0:
        print(f"Downloaded {i+1}/{total} images")

print(f"\nDownload complete! {total} images saved to images/train/chartqa/")
EOF
    
    print_status "Data download complete!"
    
    # =========================================================================
    # STEP 2: Run Training
    # =========================================================================
    print_header "Step 2: Training 7B Model ($TOTAL_STEPS steps)"
    
    print_status "Starting training..."
    
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    
    python3 src/train.py \
        --data_dir images/train \
        --solver_model "$MODEL" \
        --proposer_model "$MODEL" \
        --use_lora_solver --use_lora_proposer \
        --lora_targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,mm_projector \
        --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
        --num_solver_samples 5 --proposer_update_freq 5 --total_steps "$TOTAL_STEPS" \
        --kl_target 0.020 --kl_adapt_rate 0.10 \
        --solver_soft_gamma 0.7 \
        --clear_cache_every 10 \
        --wandb_mode disabled \
        2>&1 | tee "$LOG_DIR/training_7b.log"
    
    TRAINING_EXIT_CODE=$?
    
    if [ $TRAINING_EXIT_CODE -ne 0 ]; then
        print_error "Training failed with exit code $TRAINING_EXIT_CODE"
        exit 1
    fi
    
    print_status "Training complete!"
    
    # Find the latest checkpoint
    LATEST_RUN=$(ls -td runs/Qwen2.5-VL-7B-Instruct_* 2>/dev/null | head -1)
    LATEST_CHECKPOINT="$LATEST_RUN/step_00500/solver"
    
    if [ ! -d "$LATEST_CHECKPOINT" ]; then
        print_error "Checkpoint not found at $LATEST_CHECKPOINT"
        exit 1
    fi
    
    print_status "Latest checkpoint: $LATEST_CHECKPOINT"
    
    # =========================================================================
    # STEP 3: Run Evaluation - Fine-tuned Model
    # =========================================================================
    print_header "Step 3: Evaluating Fine-tuned Model"
    
    print_status "Running ChartQA evaluation on fine-tuned model..."
    
    EVAL_OUTPUT_DIR="eval_results/finetuned_7b_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$EVAL_OUTPUT_DIR"
    
    cd /storage/home/lqiu/EvoLMM/Evaluation/lmms-eval
    
    accelerate launch --num_processes=1 --main_process_port=12349 -m lmms_eval \
        --model qwen2_5_vl_our \
        --model_args "pretrained=${MODEL},base_model=${MODEL},lora_path=/storage/home/lqiu/EvoLMM/${LATEST_CHECKPOINT},max_pixels=12845056,interleave_visuals=False" \
        --tasks chartqa \
        --batch_size 1 \
        --output_path "/storage/home/lqiu/EvoLMM/$EVAL_OUTPUT_DIR" \
        --log_samples \
        2>&1 | tee "/storage/home/lqiu/EvoLMM/$LOG_DIR/eval_finetuned.log"
    
    cd /storage/home/lqiu/EvoLMM
    
    print_status "Fine-tuned model evaluation complete!"
    
    # =========================================================================
    # STEP 4: Run Evaluation - Baseline Model
    # =========================================================================
    print_header "Step 4: Evaluating Baseline Model"
    
    print_status "Running ChartQA evaluation on baseline model..."
    
    BASELINE_OUTPUT_DIR="eval_results/baseline_7b_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$BASELINE_OUTPUT_DIR"
    
    cd /storage/home/lqiu/EvoLMM/Evaluation/lmms-eval
    
    accelerate launch --num_processes=1 --main_process_port=12350 -m lmms_eval \
        --model qwen2_5_vl \
        --model_args "pretrained=${MODEL},max_pixels=12845056,interleave_visuals=False" \
        --tasks chartqa \
        --batch_size 1 \
        --output_path "/storage/home/lqiu/EvoLMM/$BASELINE_OUTPUT_DIR" \
        --log_samples \
        2>&1 | tee "/storage/home/lqiu/EvoLMM/$LOG_DIR/eval_baseline.log"
    
    cd /storage/home/lqiu/EvoLMM
    
    print_status "Baseline model evaluation complete!"
    
    # =========================================================================
    # STEP 5: Generate Comparison Report
    # =========================================================================
    print_header "Step 5: Generating Comparison Report"
    
    REPORT_FILE="$LOG_DIR/comparison_report_$(date +%Y%m%d_%H%M%S).txt"
    
    cat << REPORT > "$REPORT_FILE"
================================================================================
EvoLMM 7B Training & Evaluation Report
Generated: $(date)
================================================================================

CONFIGURATION
-------------
Base Model: $MODEL
Training Steps: $TOTAL_STEPS
Training Images: $NUM_IMAGES
LoRA Config: r=16, alpha=32, dropout=0.05

TRAINING
--------
Checkpoint: $LATEST_CHECKPOINT
Training Log: $LOG_DIR/training_7b.log

EVALUATION RESULTS
------------------

Fine-tuned Model ($EVAL_OUTPUT_DIR):
$(grep -A10 "Tasks.*Version" "$LOG_DIR/eval_finetuned.log" 2>/dev/null || echo "Results not found")

Baseline Model ($BASELINE_OUTPUT_DIR):
$(grep -A10 "Tasks.*Version" "$LOG_DIR/eval_baseline.log" 2>/dev/null || echo "Results not found")

================================================================================
Pipeline completed successfully!
================================================================================
REPORT

    cat "$REPORT_FILE"
    
    print_header "Pipeline Complete!"
    print_status "All tasks finished successfully at $(date)"
    print_status "Report saved to: $REPORT_FILE"
    print_status "Logs available in: $LOG_DIR/"
    
    echo ""
    echo "To view logs:"
    echo "  Training:   tail -f $LOG_DIR/training_7b.log"
    echo "  Eval (FT):  tail -f $LOG_DIR/eval_finetuned.log"
    echo "  Eval (BL):  tail -f $LOG_DIR/eval_baseline.log"
}

# Parse arguments
case "${1:-}" in
    --attach|-a)
        attach_session
        ;;
    --status|-s)
        check_status
        ;;
    --help|-h)
        echo "EvoLMM 7B Full Pipeline Script"
        echo ""
        echo "Usage:"
        echo "  $0              Start the full pipeline in tmux"
        echo "  $0 --attach     Attach to running pipeline session"
        echo "  $0 --status     Check pipeline status"
        echo "  $0 --help       Show this help message"
        echo ""
        echo "The pipeline will:"
        echo "  1. Download $NUM_IMAGES ChartQA training images"
        echo "  2. Train the 7B model for $TOTAL_STEPS steps"
        echo "  3. Evaluate the fine-tuned model on ChartQA"
        echo "  4. Evaluate the baseline model on ChartQA"
        echo "  5. Generate a comparison report"
        ;;
    *)
        # Start new pipeline in tmux
        if session_exists; then
            print_warning "Session '$SESSION_NAME' already exists!"
            echo "Options:"
            echo "  1. Attach to it: $0 --attach"
            echo "  2. Check status: $0 --status"
            echo "  3. Kill it and restart: tmux kill-session -t $SESSION_NAME && $0"
            exit 1
        fi
        
        print_header "Starting EvoLMM 7B Pipeline in tmux"
        echo "Session name: $SESSION_NAME"
        echo ""
        echo "The pipeline will run in the background and survive disconnections."
        echo ""
        echo "Useful commands:"
        echo "  Attach to session:  tmux attach -t $SESSION_NAME"
        echo "  Detach from session: Ctrl+b, then d"
        echo "  Check status:       $0 --status"
        echo "  Kill session:       tmux kill-session -t $SESSION_NAME"
        echo ""
        
        # Create tmux session and run pipeline
        tmux new-session -d -s "$SESSION_NAME" "cd $SCRIPT_DIR && bash -c 'source $(basename $0) --run-pipeline'"
        
        echo -e "${GREEN}Pipeline started!${NC}"
        echo "Attaching to session in 3 seconds... (Ctrl+C to skip)"
        sleep 3
        tmux attach-session -t "$SESSION_NAME"
        ;;
    --run-pipeline)
        # Internal: actually run the pipeline (called from within tmux)
        run_pipeline
        ;;
esac
