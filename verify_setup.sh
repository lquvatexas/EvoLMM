#!/bin/bash

#
# EvoLMM Environment Verification and Setup Script
# Run this after resolving network/proxy issues
#

set -e  # Exit on error

echo "========================================"
echo "EvoLMM Environment Setup & Verification"
echo "========================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

function check_pass() {
    echo -e "${GREEN}✓${NC} $1"
}

function check_fail() {
    echo -e "${RED}✗${NC} $1"
}

function check_warn() {
    echo -e "${YELLOW}⚠${NC} $1"
}

# ============================================
# 1. Check Network Connectivity
# ============================================
echo "1. Checking network connectivity..."

if curl -s --max-time 5 -I https://pypi.org > /dev/null 2>&1; then
    check_pass "PyPI accessible"
else
    check_fail "Cannot reach PyPI (pip installs will fail)"
    NETWORK_ISSUE=1
fi

if curl -s --max-time 5 -I https://huggingface.co > /dev/null 2>&1; then
    check_pass "HuggingFace accessible"
else
    check_fail "Cannot reach HuggingFace (model/data downloads will fail)"
    NETWORK_ISSUE=1
fi

if [ -n "$NETWORK_ISSUE" ]; then
    echo ""
    check_warn "Network issues detected. Check proxy settings:"
    env | grep -i proxy || echo "  No proxy environment variables set"
    echo ""
fi

# ============================================
# 2. Check Python and Core Dependencies
# ============================================
echo ""
echo "2. Checking Python environment..."

python3 --version || { check_fail "Python3 not found"; exit 1; }
check_pass "Python3 available"

# Check critical packages
MISSING_PACKAGES=()

for pkg in torch transformers peft accelerate qwen_vl_utils datasets omegaconf; do
    if python3 -c "import $pkg" 2>/dev/null; then
        VERSION=$(python3 -c "import $pkg; print(getattr($pkg, '__version__', 'unknown'))" 2>/dev/null)
        check_pass "$pkg ($VERSION)"
    else
        check_fail "$pkg not installed"
        MISSING_PACKAGES+=($pkg)
    fi
done

# ============================================
# 3. Check GPU Availability
# ============================================
echo ""
echo "3. Checking GPU availability..."

GPU_CHECK=$(python3 << 'EOF'
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device count: {torch.cuda.device_count()}")
    print(f"Device 0: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
else:
    print("No GPU detected - training will use CPU (very slow)")
EOF
)

echo "$GPU_CHECK"

if echo "$GPU_CHECK" | grep -q "CUDA available: True"; then
    check_pass "GPU detected"
else
    check_warn "No GPU detected (CPU training will be extremely slow)"
fi

# ============================================
# 4. Check Model Cache
# ============================================
echo ""
echo "4. Checking model cache..."

QWEN_3B_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct"
QWEN_7B_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct"

MODEL_MISSING=0

if [ -d "$QWEN_3B_PATH/snapshots" ] && [ -n "$(ls -A $QWEN_3B_PATH/snapshots 2>/dev/null)" ]; then
    check_pass "Qwen 3B model cached"
else
    check_fail "Qwen 3B model not cached"
    MODEL_MISSING=1
fi

if [ -d "$QWEN_7B_PATH/snapshots" ] && [ -n "$(ls -A $QWEN_7B_PATH/snapshots 2>/dev/null)" ]; then
    check_pass "Qwen 7B model cached"
else
    check_warn "Qwen 7B model not cached (optional, uses more memory)"
fi

# ============================================
# 5. Check Training Data
# ============================================
echo ""
echo "5. Checking training data..."

IMAGE_COUNT=$(find images/train -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" -o -name "*.webp" \) 2>/dev/null | wc -l)

if [ "$IMAGE_COUNT" -ge 100 ]; then
    check_pass "Training data available ($IMAGE_COUNT images)"
elif [ "$IMAGE_COUNT" -gt 0 ]; then
    check_warn "Limited training data ($IMAGE_COUNT images, recommend 100+)"
else
    check_fail "No training data found in images/train/"
    NO_DATA=1
fi

# ============================================
# 6. Installation Phase (if needed)
# ============================================
echo ""
echo "========================================"

if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then
    echo "Missing packages detected: ${MISSING_PACKAGES[*]}"
    echo ""
    read -p "Install missing packages now? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Installing dependencies from requirements.txt..."
        pip install -r requirements.txt
        check_pass "Dependencies installed"
    fi
fi

if [ -n "$NO_DATA" ]; then
    echo ""
    read -p "Download sample ChartQA data (100 images)? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Downloading sample data..."
        python3 download_data.py
        check_pass "Sample data downloaded"
    fi
fi

if [ -n "$MODEL_MISSING" ]; then
    echo ""
    read -p "Pre-download Qwen 3B model? This will take several GB. (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Downloading Qwen 3B model (this may take a while)..."
        python3 << 'EOF'
from transformers import AutoModelForVision2Seq, AutoProcessor
print("Downloading model and processor...")
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
model = AutoModelForVision2Seq.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", device_map="cpu")
print("Model downloaded successfully!")
EOF
        check_pass "Model downloaded and cached"
    fi
fi

# ============================================
# 7. Run Test Training (optional)
# ============================================
echo ""
echo "========================================"
echo "Setup verification complete!"
echo ""

# Final summary
ISSUES=0
[ -n "$NETWORK_ISSUE" ] && ((ISSUES++))
[ ${#MISSING_PACKAGES[@]} -gt 0 ] && ((ISSUES++))
[ "$IMAGE_COUNT" -lt 10 ] && ((ISSUES++))
[ -n "$MODEL_MISSING" ] && ((ISSUES++))

if [ $ISSUES -eq 0 ]; then
    check_pass "All checks passed! Ready to train."
    echo ""
    read -p "Run test training (2 steps, ~1-2 min)? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo ""
        echo "Starting test training..."
        echo "========================================"

        # Run minimal test
        python3 src/train.py \
            --data_dir images/train \
            --solver_model Qwen/Qwen2.5-VL-3B-Instruct \
            --proposer_model Qwen/Qwen2.5-VL-3B-Instruct \
            --use_lora_solver --use_lora_proposer \
            --total_steps 2 \
            --wandb_mode disabled

        if [ $? -eq 0 ]; then
            echo ""
            echo "========================================"
            check_pass "Test training completed successfully!"
            echo ""
            echo "Next steps:"
            echo "  - For quick test: bash run_train.sh (10 steps)"
            echo "  - For full training: Edit run_train.sh and increase --total_steps to 16180"
            echo "  - Monitor with wandb: Set --wandb_mode online"
        else
            check_fail "Test training failed. Check error messages above."
        fi
    fi
else
    check_warn "$ISSUES issue(s) found. Resolve them and re-run this script."
    echo ""
    echo "Quick fixes:"
    echo "  - Network: Check proxy settings or contact admin"
    echo "  - Packages: pip install -r requirements.txt"
    echo "  - Data: python download_data.py"
    echo "  - Models: Will download automatically on first training run"
fi

echo ""
echo "For detailed status, see: SETUP_STATUS.md"
echo ""
