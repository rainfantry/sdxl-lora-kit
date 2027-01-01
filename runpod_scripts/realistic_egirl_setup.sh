#!/bin/bash
# Realistic Egirl/FanVue ComfyUI Setup
# GPU: RTX 3090/4090 (24GB)
# For: Instagram-quality AI influencer photos
#
# USAGE:
#   curl -fsSL https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts/realistic_egirl_setup.sh | bash

set -e

cd /workspace

# Assumes ComfyUI is already installed at /workspace/ComfyUI or /workspace/runpod-slim/ComfyUI
if [ -d "/workspace/runpod-slim/ComfyUI" ]; then
    COMFY_DIR="/workspace/runpod-slim/ComfyUI"
elif [ -d "/workspace/ComfyUI" ]; then
    COMFY_DIR="/workspace/ComfyUI"
else
    echo "ComfyUI not found. Install it first."
    exit 1
fi

echo "Using ComfyUI at: $COMFY_DIR"

echo "[1/5] Downloading Juggernaut XL v9 checkpoint (~6.5GB)..."
cd "$COMFY_DIR/models/checkpoints/"
wget -q --show-progress -O juggernautXL_v9.safetensors \
    "https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/resolve/main/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"

echo "[2/5] Downloading SDXL VAE..."
cd "$COMFY_DIR/models/vae/"
wget -q --show-progress -O sdxl_vae.safetensors \
    "https://huggingface.co/stabilityai/sdxl-vae/resolve/main/sdxl_vae.safetensors"

echo "[3/5] Downloading 4x UltraSharp upscaler..."
cd "$COMFY_DIR/models/upscale_models/"
wget -q --show-progress -O 4x-UltraSharp.pth \
    "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"

echo "[4/5] Downloading add-detail-xl LoRA..."
cd "$COMFY_DIR/models/loras/"
wget -q --show-progress -O add-detail-xl.safetensors \
    "https://huggingface.co/vladmandic/add-detail-xl/resolve/main/add-detail-xl.safetensors"

echo "[5/5] Downloading workflow..."
cd "$COMFY_DIR"
mkdir -p workflows
wget -q -O workflows/realistic_egirl_workflow.json \
    "https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts/realistic_egirl_workflow.json"

echo ""
echo "============================================"
echo "SETUP COMPLETE"
echo ""
echo "Models downloaded to: $COMFY_DIR/models/"
echo "Workflow saved to: $COMFY_DIR/workflows/realistic_egirl_workflow.json"
echo ""
echo "To use your LoRA, copy it to: $COMFY_DIR/models/loras/"
echo "Then load the workflow in ComfyUI."
echo ""
echo "Trigger word: sks_nova, woman"
echo "Recommended strength: 0.7-0.8"
echo "============================================"
