#!/bin/bash
# ═══════════════════════════════════════════════════════════════════
# FULL INSTAGRAM CONTENT FARM SETUP
# One command: installs everything, downloads models, ready to bulk gen
# GPU: RTX 3090/4090 (24GB)
# ═══════════════════════════════════════════════════════════════════
#
# USAGE:
#   curl -fsSL https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts/full_insta_setup.sh | bash
#
# AFTER SETUP:
#   python /workspace/bulk_generate.py
#   python /workspace/bulk_generate.py
#   python /workspace/bulk_generate.py
#   # Walk away, come back to 240+ images
#
# ═══════════════════════════════════════════════════════════════════

set -e
cd /workspace

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  INSTAGRAM CONTENT FARM - FULL SETUP"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ─────────────────────────────────────────────────────────────────
# 1. COMFYUI
# ─────────────────────────────────────────────────────────────────
if [ ! -d "ComfyUI" ]; then
    echo "[1/7] Installing ComfyUI..."
    git clone https://github.com/comfyanonymous/ComfyUI.git
    cd ComfyUI
    pip install -q -r requirements.txt
    cd ..
else
    echo "[1/7] ComfyUI already installed"
fi

COMFY="/workspace/ComfyUI"

# ─────────────────────────────────────────────────────────────────
# 2. CHECKPOINTS
# ─────────────────────────────────────────────────────────────────
# Juggernaut XL v9 (realistic SFW/light NSFW)
if [ ! -f "$COMFY/models/checkpoints/juggernautXL_v9.safetensors" ]; then
    echo "[2/9] Downloading Juggernaut XL v9 (~6.5GB)..."
    wget -q --show-progress -O "$COMFY/models/checkpoints/juggernautXL_v9.safetensors" \
        "https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/resolve/main/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
else
    echo "[2/9] Juggernaut XL already downloaded"
fi

# Lustify v2 (NSFW-trained)
if [ ! -f "$COMFY/models/checkpoints/lustify_v2.safetensors" ]; then
    echo "[3/9] Downloading Lustify v2 NSFW (~7GB)..."
    wget -q --show-progress -O "$COMFY/models/checkpoints/lustify_v2.safetensors" \
        "https://huggingface.co/TheImposterImposters/LUSTIFY-v2.0/resolve/main/lustifySDXLNSFWSFW_v20.safetensors"
else
    echo "[3/9] Lustify already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 3. VAE - SDXL VAE for better colors
# ─────────────────────────────────────────────────────────────────
if [ ! -f "$COMFY/models/vae/sdxl_vae.safetensors" ]; then
    echo "[3/7] Downloading SDXL VAE..."
    wget -q --show-progress -O "$COMFY/models/vae/sdxl_vae.safetensors" \
        "https://huggingface.co/stabilityai/sdxl-vae/resolve/main/sdxl_vae.safetensors"
else
    echo "[3/7] SDXL VAE already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 4. UPSCALER - 4x UltraSharp
# ─────────────────────────────────────────────────────────────────
if [ ! -f "$COMFY/models/upscale_models/4x-UltraSharp.pth" ]; then
    echo "[4/7] Downloading 4x UltraSharp upscaler..."
    wget -q --show-progress -O "$COMFY/models/upscale_models/4x-UltraSharp.pth" \
        "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"
else
    echo "[4/7] Upscaler already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 5. LORAS - Download from HuggingFace
# ─────────────────────────────────────────────────────────────────
pip install -q huggingface_hub

# Nova LoRA
if [ ! -f "$COMFY/models/loras/sks_nova_lora_v1.safetensors" ]; then
    echo "[5/8] Downloading Nova LoRA..."
    python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('rainfantry/nova-lora', 'sks_nova_lora_v1.safetensors',
                local_dir='$COMFY/models/loras/')
" 2>/dev/null || echo "    NOTE: Login required. Run: python -c \"from huggingface_hub import login; login()\""
else
    echo "[5/8] Nova LoRA already downloaded"
fi

# Woman LoRA v3
if [ ! -f "$COMFY/models/loras/sks_woman_lora_v3.safetensors" ]; then
    echo "[6/8] Downloading Woman LoRA v3..."
    python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('rainfantry/sdx_vere', 'sks_woman_lora_v3.safetensors',
                local_dir='$COMFY/models/loras/')
" 2>/dev/null || echo "    NOTE: Login required. Run: python -c \"from huggingface_hub import login; login()\""
else
    echo "[6/8] Woman LoRA already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 7. BULK GENERATOR SCRIPTS
# ─────────────────────────────────────────────────────────────────
echo "[7/8] Downloading bulk generation scripts..."
REPO="https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts"
wget -q -O /workspace/bulk_generate.py "$REPO/bulk_generate.py"
wget -q -O /workspace/bulk_nsfw.py "$REPO/bulk_nsfw.py"
wget -q -O /workspace/bulk_generate_woman.py "$REPO/bulk_generate_woman.py"
wget -q -O /workspace/bulk_nsfw_woman.py "$REPO/bulk_nsfw_woman.py"
wget -q -O /workspace/bulk_insta_workflow.json "$REPO/bulk_insta_workflow.json"

# ─────────────────────────────────────────────────────────────────
# 8. START COMFYUI
# ─────────────────────────────────────────────────────────────────
echo "[8/8] Starting ComfyUI..."
cd $COMFY
nohup python main.py --listen 0.0.0.0 --port 18188 > /workspace/comfyui.log 2>&1 &
sleep 5

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  SETUP COMPLETE!"
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo "  ComfyUI running at: http://0.0.0.0:18188"
echo ""
echo "  BULK GENERATORS (fire and forget, 80 images each):"
echo ""
echo "    Nova LoRA (sks_nova):"
echo "      python /workspace/bulk_generate.py      # SFW Instagram"
echo "      python /workspace/bulk_nsfw.py          # NSFW"
echo ""
echo "    Woman LoRA (sks_woman):"
echo "      python /workspace/bulk_generate_woman.py  # SFW Instagram"
echo "      python /workspace/bulk_nsfw_woman.py      # NSFW"
echo ""
echo "  OUTPUT: $COMFY/output/nova_insta/ or nova_nsfw/ or woman_*/"
echo ""
echo "  TO DOWNLOAD LATER:"
echo "    cd $COMFY/output/nova_insta/"
echo "    zip -r /workspace/nova_batch.zip ."
echo "    # Then download via FileBrowser (port 8080)"
echo ""
echo "═══════════════════════════════════════════════════════════════"
