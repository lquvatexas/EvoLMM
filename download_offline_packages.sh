#!/bin/bash

#
# Offline Package Preparation Script
# Run this on a machine WITH internet access to download packages
# Then transfer the packages/ directory to your cluster for offline installation
#

echo "=============================================="
echo "EvoLMM Offline Package Download Script"
echo "=============================================="
echo ""
echo "This script downloads all required packages for offline installation."
echo "Run this on a machine WITH internet access."
echo ""

# Create packages directory
mkdir -p evolmm_offline_packages
cd evolmm_offline_packages

# ============================================
# 1. Download Python Packages
# ============================================
echo "1. Downloading Python packages..."
echo ""

# Download all requirements
pip download \
    torch==2.7.0 \
    torchvision==0.22.0 \
    torchaudio==2.7.0 \
    transformers==4.57.1 \
    accelerate==1.11.0 \
    peft==0.17.1 \
    qwen-vl-utils==0.0.14 \
    datasets==4.3.0 \
    evaluate==0.4.6 \
    timm==1.0.21 \
    einops==0.8.1 \
    omegaconf==2.3.0 \
    ftfy==6.3.1 \
    opencv-python-headless==4.11.0.86 \
    Pillow==11.3.0 \
    sentencepiece==0.2.1 \
    sacrebleu==2.5.1 \
    rouge_score==0.1.2 \
    sentence-transformers==5.1.2 \
    wandb \
    -d ./python_packages/

echo ""
echo "✓ Python packages downloaded to ./python_packages/"
echo ""

# ============================================
# 2. Download Models
# ============================================
echo "2. Downloading Qwen models (this will take a while)..."
echo ""

# Install huggingface-cli if not present
pip install -q huggingface-hub

# Download Qwen 3B
echo "Downloading Qwen 2.5 VL 3B (~6 GB)..."
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct \
    --local-dir ./models/Qwen2.5-VL-3B-Instruct \
    --local-dir-use-symlinks False

echo ""
echo "✓ Qwen 3B model downloaded"
echo ""

# Optionally download 7B
read -p "Also download Qwen 7B model (~14 GB)? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Downloading Qwen 2.5 VL 7B (~14 GB)..."
    huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct \
        --local-dir ./models/Qwen2.5-VL-7B-Instruct \
        --local-dir-use-symlinks False
    echo "✓ Qwen 7B model downloaded"
fi

echo ""

# ============================================
# 3. Download Sample Data
# ============================================
echo "3. Downloading sample training data..."
echo ""

python3 << 'EOF'
from datasets import load_dataset
from PIL import Image
import os

os.makedirs("training_data/chartqa", exist_ok=True)

print("Downloading ChartQA samples...")
ds = load_dataset("ahmed-masry/ChartQA", split="train")

for i, sample in enumerate(ds):
    if i >= 100:
        break
    img = sample["image"]
    if hasattr(img, 'convert'):
        img = img.convert("RGB")
    img.save(f"training_data/chartqa/{i:04d}.png")
    print(f"Downloaded {i+1}/100", end="\r")

print("\n✓ Sample data downloaded")
EOF

echo ""

# ============================================
# 4. Create Installation Instructions
# ============================================
cat > INSTALL_OFFLINE.txt << 'EOF'
======================================
OFFLINE INSTALLATION INSTRUCTIONS
======================================

1. Transfer this entire 'evolmm_offline_packages' directory to your cluster:
   scp -r evolmm_offline_packages/ user@cluster:/storage/home/lqiu/

2. On the cluster, navigate to the directory:
   cd /storage/home/lqiu/evolmm_offline_packages

3. Install Python packages:
   pip install --no-index --find-links=./python_packages/ \
       torch torchvision torchaudio transformers accelerate peft \
       qwen-vl-utils datasets evaluate timm einops omegaconf ftfy \
       opencv-python-headless Pillow sentencepiece sacrebleu \
       rouge_score sentence-transformers wandb

4. Copy models to HuggingFace cache:
   mkdir -p ~/.cache/huggingface/hub/
   cp -r models/Qwen2.5-VL-3B-Instruct \
       ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct

   # If you downloaded 7B:
   cp -r models/Qwen2.5-VL-7B-Instruct \
       ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct

5. Copy training data:
   cp -r training_data/* /storage/home/lqiu/EvoLMM/images/train/

6. Test installation:
   cd /storage/home/lqiu/EvoLMM
   python3 -c "import peft, accelerate, qwen_vl_utils; print('Packages OK')"
   python3 -c "import torch; print('GPU:', torch.cuda.is_available())"

7. Run training:
   cd /storage/home/lqiu/EvoLMM
   HF_HUB_OFFLINE=1 bash run_train.sh

======================================
EOF

echo ""
echo "=============================================="
echo "✓ All packages downloaded successfully!"
echo "=============================================="
echo ""
echo "Directory contents:"
du -sh ./python_packages ./models ./training_data 2>/dev/null || true
echo ""
echo "Total size:"
du -sh .
echo ""
echo "Next steps:"
echo "  1. Read INSTALL_OFFLINE.txt for installation instructions"
echo "  2. Transfer this directory to your cluster"
echo "  3. Follow the installation steps"
echo ""
echo "Transfer command example:"
echo "  scp -r evolmm_offline_packages/ user@cluster:/path/to/destination/"
echo ""
