#!/bin/bash
export
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 src/train.py \
    --data_dir images/train \
    --solver_model Qwen/Qwen2.5-VL-3B-Instruct \
    --proposer_model Qwen/Qwen2.5-VL-3B-Instruct \
    --use_lora_solver --use_lora_proposer \
    --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
    --num_solver_samples 5 --proposer_update_freq 5 --total_steps 10 \
    --kl_target 0.020 --kl_adapt_rate 0.10 \
    --solver_soft_gamma 0.7 \
    --clear_cache_every 10 \
    --wandb_mode disabled