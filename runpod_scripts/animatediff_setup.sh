#!/bin/bash
# AnimateDiff + ComfyUI setup for RunPod
# GPU: RTX 3090/4090 (24GB) works fine
# Disk: 50GB minimum
# Use case: Explicit video generation with your SDXL LoRAs
#
# USAGE:
#   curl -fsSL https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts/animatediff_setup.sh | bash

set -e

echo "[1/6] Installing ComfyUI..."
cd /workspace
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
pip install -q -r requirements.txt

echo "[2/6] Installing ComfyUI Manager..."
cd custom_nodes
git clone https://github.com/ltdrdata/ComfyUI-Manager.git

echo "[3/6] Installing AnimateDiff nodes..."
git clone https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved.git
pip install -q -r ComfyUI-AnimateDiff-Evolved/requirements.txt

echo "[4/6] Downloading AnimateDiff motion modules..."
cd /workspace/ComfyUI/models
mkdir -p animatediff_models
cd animatediff_models
# SDXL motion module
wget -q https://huggingface.co/guoyww/animatediff/resolve/main/mm_sdxl_v10_beta.ckpt
# SD1.5 motion module (backup)
wget -q https://huggingface.co/guoyww/animatediff/resolve/main/mm_sd_v15_v2.ckpt

echo "[5/6] Downloading RealVisXL checkpoint..."
cd /workspace/ComfyUI/models/checkpoints
wget -q -O realvisxl_v5.safetensors "https://civitai.com/api/download/models/789646?type=Model&format=SafeTensor"

echo "[6/6] Starting ComfyUI..."
cd /workspace/ComfyUI
python main.py --listen 0.0.0.0 --port 8188 &

sleep 5
echo ""
echo "============================================"
echo "SETUP COMPLETE"
echo ""
echo "ComfyUI running at: http://0.0.0.0:8188"
echo ""
echo "To access publicly, use RunPod's HTTP proxy or:"
echo "  pip install pyngrok"
echo "  python -c \"from pyngrok import ngrok; print(ngrok.connect(8188))\""
echo ""
echo "Put your LoRAs in: /workspace/ComfyUI/models/loras/"
echo "============================================"
