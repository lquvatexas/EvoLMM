#!/bin/bash
# =============================================================================
# Quick Start: Run full EvoLMM 7B pipeline in tmux
# =============================================================================
# This script starts a tmux session and runs the complete pipeline:
#   1. Downloads ChartQA images
#   2. Trains 7B model
#   3. Evaluates fine-tuned and baseline models
#   4. Generates comparison report
#
# Usage:
#   ./start_pipeline.sh          # Start pipeline
#   tmux attach -t evolmm_7b     # Reattach after disconnect
#   tmux kill-session -t evolmm_7b  # Stop pipeline
# =============================================================================

SESSION="evolmm_7b"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Check if session already exists
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session '$SESSION' already exists!"
    echo ""
    echo "Options:"
    echo "  Attach:  tmux attach -t $SESSION"
    echo "  Kill:    tmux kill-session -t $SESSION"
    exit 1
fi

echo "======================================"
echo "Starting EvoLMM 7B Pipeline"
echo "======================================"
echo "Session: $SESSION"
echo ""
echo "After starting, you can:"
echo "  - Detach:   Ctrl+b, then d"
echo "  - Reattach: tmux attach -t $SESSION"
echo "  - Kill:     tmux kill-session -t $SESSION"
echo ""

# Create the pipeline script inline
tmux new-session -d -s "$SESSION" -c "$SCRIPT_DIR"

# Send commands to the tmux session
tmux send-keys -t "$SESSION" "cd $SCRIPT_DIR && bash -c '
set -e

LOG_FILE=\"pipeline_\$(date +%Y%m%d_%H%M%S).log\"
exec > >(tee \"\$LOG_FILE\") 2>&1

echo \"========================================\"
echo \"EvoLMM 7B Full Pipeline\"
echo \"Started: \$(date)\"
echo \"Log: \$LOG_FILE\"
echo \"========================================\"

# -----------------------------------------
# STEP 1: Download Images
# -----------------------------------------
echo \"\"
echo \"[STEP 1/4] Downloading ChartQA images...\"
echo \"\"

python3 << \"PYEOF\"
from datasets import load_dataset
from PIL import Image
from io import BytesIO
import os

os.makedirs(\"images/train/chartqa\", exist_ok=True)

print(\"Loading ChartQA dataset...\")
ds = load_dataset(\"ahmed-masry/ChartQA\", split=\"train\")

NUM_IMAGES = None  # Download ALL images
total = len(ds) if NUM_IMAGES is None else min(NUM_IMAGES, len(ds))
print(f\"Downloading {total} images...\")

for i, sample in enumerate(ds):
    if i >= total:
        break
    img_data = sample[\"image\"]
    if isinstance(img_data, bytes):
        img = Image.open(BytesIO(img_data)).convert(\"RGB\")
    else:
        img = img_data.convert(\"RGB\")
    
    img.save(f\"images/train/chartqa/{i:04d}.png\")
    if (i + 1) % 100 == 0:
        print(f\"Downloaded {i+1}/{total} images\")

print(f\"\\nDownload complete! {total} images saved.\")
PYEOF

# -----------------------------------------
# STEP 2: Train Model
# -----------------------------------------
echo \"\"
echo \"[STEP 2/4] Training 7B model (500 steps)...\"
echo \"\"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 src/train.py \\
    --data_dir images/train \\
    --solver_model Qwen/Qwen2.5-VL-7B-Instruct \\
    --proposer_model Qwen/Qwen2.5-VL-7B-Instruct \\
    --use_lora_solver --use_lora_proposer \\
    --lora_targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,mm_projector \\
    --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \\
    --num_solver_samples 5 --proposer_update_freq 5 --total_steps 500 \\
    --kl_target 0.020 --kl_adapt_rate 0.10 \\
    --solver_soft_gamma 0.7 \\
    --clear_cache_every 10 \\
    --wandb_mode disabled

# Find latest checkpoint
LATEST_RUN=\$(ls -td runs/Qwen2.5-VL-7B-Instruct_* 2>/dev/null | head -1)
CHECKPOINT=\"\$LATEST_RUN/step_00500/solver\"

echo \"Training complete! Checkpoint: \$CHECKPOINT\"

# -----------------------------------------
# STEP 3: Evaluate Fine-tuned Model
# -----------------------------------------
echo \"\"
echo \"[STEP 3/4] Evaluating fine-tuned model...\"
echo \"\"

EVAL_DIR=\"eval_results/finetuned_7b_\$(date +%Y%m%d_%H%M%S)\"
mkdir -p \"\$EVAL_DIR\"

cd Evaluation/lmms-eval
accelerate launch --num_processes=1 --main_process_port=12351 -m lmms_eval \\
    --model qwen2_5_vl_our \\
    --model_args \"pretrained=Qwen/Qwen2.5-VL-7B-Instruct,base_model=Qwen/Qwen2.5-VL-7B-Instruct,lora_path=/storage/home/lqiu/EvoLMM/\$CHECKPOINT,max_pixels=12845056,interleave_visuals=False\" \\
    --tasks chartqa \\
    --batch_size 1 \\
    --output_path \"/storage/home/lqiu/EvoLMM/\$EVAL_DIR\" \\
    --log_samples
cd /storage/home/lqiu/EvoLMM

# -----------------------------------------
# STEP 4: Evaluate Baseline Model
# -----------------------------------------
echo \"\"
echo \"[STEP 4/4] Evaluating baseline model...\"
echo \"\"

BASELINE_DIR=\"eval_results/baseline_7b_\$(date +%Y%m%d_%H%M%S)\"
mkdir -p \"\$BASELINE_DIR\"

cd Evaluation/lmms-eval
accelerate launch --num_processes=1 --main_process_port=12352 -m lmms_eval \\
    --model qwen2_5_vl \\
    --model_args \"pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_pixels=12845056,interleave_visuals=False\" \\
    --tasks chartqa \\
    --batch_size 1 \\
    --output_path \"/storage/home/lqiu/EvoLMM/\$BASELINE_DIR\" \\
    --log_samples
cd /storage/home/lqiu/EvoLMM

# -----------------------------------------
# DONE
# -----------------------------------------
echo \"\"
echo \"========================================\"
echo \"PIPELINE COMPLETE!\"
echo \"========================================\"
echo \"Finished: \$(date)\"
echo \"\"
echo \"Results:\"
echo \"  Fine-tuned: \$EVAL_DIR\"
echo \"  Baseline:   \$BASELINE_DIR\"
echo \"  Log:        \$LOG_FILE\"
echo \"========================================\"

# Keep session alive to review results
echo \"\"
echo \"Press Enter to exit or Ctrl+C to keep session open...\"
read

'" Enter

echo "Pipeline started in tmux session!"
echo ""
echo "Attaching to session now..."
echo "(Press Ctrl+b, then d to detach without stopping)"
echo ""
sleep 2

tmux attach -t "$SESSION"
