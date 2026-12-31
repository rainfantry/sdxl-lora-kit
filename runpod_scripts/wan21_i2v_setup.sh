#!/bin/bash
# Wan2.1 Image-to-Video setup for RunPod
# GPU: A100 40GB+ required (14B model uses ~30GB VRAM)
# NOTE: RTX 4090 (24GB) will OOM. Use animatediff_setup.sh for 24GB cards.
# Disk: 100GB minimum
# Time: ~10 min setup, then ready to generate
#
# USAGE:
#   curl -fsSL https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts/wan21_i2v_setup.sh | bash

set -e

echo "[1/6] Cloning Wan2.1..."
cd /workspace
git clone https://github.com/Wan-Video/Wan2.1.git
cd Wan2.1

echo "[2/6] Installing torch 2.6 + torchvision 0.21 (required by Wan2.1)..."
pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

echo "[3/6] Installing dependencies..."
pip install -q -r requirements.txt
pip install -q gradio

echo "[4/6] Downloading Wan2.1-I2V-14B-480P model (~82GB)..."
python -c "from huggingface_hub import snapshot_download; snapshot_download('Wan-AI/Wan2.1-I2V-14B-480P', local_dir='./models/Wan2.1-I2V-14B-480P')"

echo "[5/6] Enabling public gradio URL..."
sed -i 's/share=False/share=True/' gradio/i2v_14B_singleGPU.py

echo ""
echo "============================================"
echo "SETUP COMPLETE"
echo ""
echo "To launch the UI, run:"
echo "  cd /workspace/Wan2.1/gradio"
echo "  python i2v_14B_singleGPU.py --ckpt_dir_480p ../models/Wan2.1-I2V-14B-480P"
echo ""
echo "You'll get a public https://xxxxx.gradio.live URL."
echo "============================================"
