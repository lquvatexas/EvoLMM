# EvoLMM Setup Status Report

**Generated**: 2026-02-27
**Status**: ✅ READY FOR TRAINING

## Environment Summary

| Component | Status | Details |
|-----------|--------|---------|
| Conda Environment | ✅ | `evomllm` created and configured |
| Python | ✅ | 3.10.12 |
| PyTorch | ✅ | 2.6.0+cu124 (CUDA 12.4) |
| GPUs | ✅ | 8x NVIDIA H200 (143GB each) |
| Transformers | ✅ | Installed |
| PEFT | ✅ | Installed (for LoRA training) |
| Accelerate | ✅ | Installed |
| qwen-vl-utils | ✅ | Installed |
| Training Data | ✅ | 100 ChartQA images downloaded |
| Test Training | ✅ | 5 steps completed successfully |

---

## Quick Start

### Activate Environment
```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate evomllm
```

### Run Training (Quick Test - 10 steps)
```bash
cd /storage/home/lqiu/EvoLMM
bash run_train.sh
```

### Run Full Training
```bash
cd /storage/home/lqiu/EvoLMM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 src/train.py \
    --data_dir images/train \
    --solver_model Qwen/Qwen2.5-VL-7B-Instruct \
    --proposer_model Qwen/Qwen2.5-VL-7B-Instruct \
    --use_lora_solver --use_lora_proposer \
    --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
    --num_solver_samples 5 --proposer_update_freq 5 --total_steps 16180 \
    --kl_target 0.020 --kl_adapt_rate 0.10 \
    --solver_soft_gamma 0.7 \
    --wandb_mode online --wandb_project evomllm --wandb_run_name exp1 \
    --clear_cache_every 10
```

---

## Available Models

The following Qwen models can be used (will download automatically):
- `Qwen/Qwen2.5-VL-3B-Instruct` (smaller, faster, ~7GB)
- `Qwen/Qwen2.5-VL-7B-Instruct` (recommended, ~15GB)
- `Qwen/Qwen2.5-VL-72B-Instruct` (largest, best results, ~150GB)

---

## Training Data

Currently available:
- **100 ChartQA images** in `images/train/chartqa/`

To download more data, modify `download_data.py` and increase the limit:
```python
for i, sample in enumerate(ds):
    if i >= 1000:  # Increase from 100 to 1000
        break
```

---

## GPU Status

```
GPU 0: NVIDIA H200 - 143GB
GPU 1: NVIDIA H200 - 143GB
GPU 2: NVIDIA H200 - 143GB
GPU 3: NVIDIA H200 - 143GB
GPU 4: NVIDIA H200 - 143GB
GPU 5: NVIDIA H200 - 143GB
GPU 6: NVIDIA H200 - 143GB
GPU 7: NVIDIA H200 - 143GB
Total: ~1.15TB GPU Memory
```

---

## Training Output

- Checkpoints saved to: `runs/<run_name>/`
- Per-iteration logs: `runs/<run_name>/iter_log.jsonl`
- LoRA adapters: `runs/<run_name>/step_XXXXX/solver/` and `proposer/`

---

## Evaluation

After training, evaluate the LoRA checkpoint:
```bash
cd Evaluation/lmms-eval
pip install -e .

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen2_5_vl_our \
    --model_args=pretrained=Qwen/Qwen2.5-VL-7B-Instruct,base_model=Qwen/Qwen2.5-VL-7B-Instruct,lora_path=/path/to/runs/exp1/step_xxxxx/solver,max_pixels=12845056,interleave_visuals=False \
    --tasks chartqa \
    --batch_size 1 \
    --output_path eval_results/
```

---

## Key Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--total_steps` | 16180 | Total training iterations |
| `--num_solver_samples` | 5 | Number of solver answer samples per question |
| `--proposer_update_freq` | 5 | Update proposer every N steps |
| `--lora_r` | 16 | LoRA rank |
| `--lora_alpha` | 32 | LoRA alpha |
| `--kl_target` | 0.02 | Target KL divergence |
| `--solver_soft_gamma` | 0.7 | Soft reward interpolation |
| `--wandb_mode` | disabled | Set to 'online' for logging |

---

## Troubleshooting

### Out of Memory
- Reduce `--num_solver_samples` (e.g., 3 instead of 5)
- Use smaller model (`Qwen2.5-VL-3B-Instruct`)
- Add `--gradient_checkpointing` if available

### Model Download Issues
- Set `export HF_HOME=/path/to/cache` for custom cache location
- Set `export HF_TOKEN=<your_token>` for gated models

### CUDA Issues
- Ensure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set
- Check GPU availability: `nvidia-smi`

---

## Last Successful Test

```
Date: 2026-02-27 05:58
Model: Qwen/Qwen2.5-VL-3B-Instruct
Steps: 5
Status: ✅ All steps completed successfully
Logs: runs/Qwen2.5-VL-3B-Instruct_1772171856/iter_log.jsonl
```
