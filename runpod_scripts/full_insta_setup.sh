#!/bin/bash
# ═══════════════════════════════════════════════════════════════════
# FULL INSTAGRAM CONTENT FARM SETUP v2
# One command: installs everything, downloads models, ready to bulk gen
# GPU: RTX 3090/4090 (24GB)
# ═══════════════════════════════════════════════════════════════════
#
# USAGE:
#   curl -fsSL https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts/full_insta_setup.sh | bash
#
# FOR CIVITAI MODELS (optional):
#   export CIVITAI_TOKEN="your_api_key_here"
#   curl -fsSL ... | bash
#
# ═══════════════════════════════════════════════════════════════════

set -e
cd /workspace

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  INSTAGRAM CONTENT FARM - FULL SETUP v2"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ─────────────────────────────────────────────────────────────────
# 1. COMFYUI
# ─────────────────────────────────────────────────────────────────
if [ ! -d "ComfyUI" ]; then
    echo "[1/12] Installing ComfyUI..."
    git clone https://github.com/comfyanonymous/ComfyUI.git
    cd ComfyUI
    pip install -q -r requirements.txt
    cd ..
else
    echo "[1/12] ComfyUI already installed"
fi

COMFY="/workspace/ComfyUI"

# ─────────────────────────────────────────────────────────────────
# 2. CUSTOM NODES - Impact Pack (FaceDetailer, etc.)
# ─────────────────────────────────────────────────────────────────
if [ ! -d "$COMFY/custom_nodes/ComfyUI-Impact-Pack" ]; then
    echo "[2/12] Installing Impact Pack (FaceDetailer)..."
    cd $COMFY/custom_nodes
    git clone https://github.com/ltdrdata/ComfyUI-Impact-Pack.git
    cd ComfyUI-Impact-Pack && pip install -q -r requirements.txt
    cd /workspace
else
    echo "[2/12] Impact Pack already installed"
fi

# ─────────────────────────────────────────────────────────────────
# 3. CUSTOM NODES - ControlNet Aux
# ─────────────────────────────────────────────────────────────────
if [ ! -d "$COMFY/custom_nodes/comfyui_controlnet_aux" ]; then
    echo "[3/12] Installing ControlNet Aux..."
    cd $COMFY/custom_nodes
    git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git
    pip install -q -r comfyui_controlnet_aux/requirements.txt
    cd /workspace
else
    echo "[3/12] ControlNet Aux already installed"
fi

# ─────────────────────────────────────────────────────────────────
# 4. FACE DETECTION MODELS
# ─────────────────────────────────────────────────────────────────
mkdir -p "$COMFY/models/ultralytics/bbox"
if [ ! -f "$COMFY/models/ultralytics/bbox/face_yolov8n.pt" ]; then
    echo "[4/12] Downloading face detection model..."
    wget -q --show-progress -O "$COMFY/models/ultralytics/bbox/face_yolov8n.pt" \
        "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n.pt"
else
    echo "[4/12] Face detection model already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 5. CHECKPOINTS
# ─────────────────────────────────────────────────────────────────
# Juggernaut XL v9 (realistic SFW/light NSFW)
if [ ! -f "$COMFY/models/checkpoints/juggernautXL_v9.safetensors" ]; then
    echo "[5/12] Downloading Juggernaut XL v9 (~6.5GB)..."
    wget -q --show-progress -O "$COMFY/models/checkpoints/juggernautXL_v9.safetensors" \
        "https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/resolve/main/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
else
    echo "[5/12] Juggernaut XL already downloaded"
fi

# Lustify v2 (NSFW-trained)
if [ ! -f "$COMFY/models/checkpoints/lustify_v2.safetensors" ]; then
    echo "[6/12] Downloading Lustify v2 NSFW (~7GB)..."
    wget -q --show-progress -O "$COMFY/models/checkpoints/lustify_v2.safetensors" \
        "https://huggingface.co/TheImposterImposters/LUSTIFY-v2.0/resolve/main/lustifySDXLNSFWSFW_v20.safetensors"
else
    echo "[6/12] Lustify already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 6. VAE - SDXL VAE for better colors
# ─────────────────────────────────────────────────────────────────
if [ ! -f "$COMFY/models/vae/sdxl_vae.safetensors" ]; then
    echo "[7/12] Downloading SDXL VAE..."
    wget -q --show-progress -O "$COMFY/models/vae/sdxl_vae.safetensors" \
        "https://huggingface.co/stabilityai/sdxl-vae/resolve/main/sdxl_vae.safetensors"
else
    echo "[7/12] SDXL VAE already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 7. UPSCALER - 4x UltraSharp
# ─────────────────────────────────────────────────────────────────
if [ ! -f "$COMFY/models/upscale_models/4x-UltraSharp.pth" ]; then
    echo "[8/12] Downloading 4x UltraSharp upscaler..."
    wget -q --show-progress -O "$COMFY/models/upscale_models/4x-UltraSharp.pth" \
        "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"
else
    echo "[8/12] Upscaler already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 8. LORAS - Download from HuggingFace
# ─────────────────────────────────────────────────────────────────
pip install -q huggingface_hub

# Nova LoRA
if [ ! -f "$COMFY/models/loras/sks_nova_lora_v1.safetensors" ]; then
    echo "[9/12] Downloading Nova LoRA..."
    python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('rainfantry/nova-lora', 'sks_nova_lora_v1.safetensors',
                local_dir='$COMFY/models/loras/')
" 2>/dev/null || echo "    NOTE: Login required. Run: python -c \"from huggingface_hub import login; login()\""
else
    echo "[9/12] Nova LoRA already downloaded"
fi

# Woman LoRA v3
if [ ! -f "$COMFY/models/loras/sks_woman_lora_v3.safetensors" ]; then
    echo "[10/12] Downloading Woman LoRA v3..."
    python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('rainfantry/sdx_vere', 'sks_woman_lora_v3.safetensors',
                local_dir='$COMFY/models/loras/')
" 2>/dev/null || echo "    NOTE: Login required. Run: python -c \"from huggingface_hub import login; login()\""
else
    echo "[10/12] Woman LoRA already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# 9. CIVITAI CHECKPOINTS (Optional - requires CIVITAI_TOKEN)
# ─────────────────────────────────────────────────────────────────
if [ -n "$CIVITAI_TOKEN" ]; then
    echo "[CIVITAI] Token found, downloading additional models..."

    # PornMaster Pro (Asian NSFW checkpoint)
    if [ ! -f "$COMFY/models/checkpoints/pornmaster.safetensors" ]; then
        echo "    Downloading PornMaster Pro (~7GB)..."
        wget -q --show-progress -O "$COMFY/models/checkpoints/pornmaster.safetensors" \
            "https://civitai.red/api/download/models/2551619?fileId=2440003&token=$CIVITAI_TOKEN"
    else
        echo "    PornMaster Pro already downloaded"
    fi
else
    echo "[CIVITAI] No token set. To download CivitAI models:"
    echo "    export CIVITAI_TOKEN='your_key'"
    echo "    Then re-run this script"
fi

# ─────────────────────────────────────────────────────────────────
# 10. BULK GENERATOR SCRIPTS
# ─────────────────────────────────────────────────────────────────
echo "[11/12] Downloading bulk generation scripts..."
REPO="https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts"
wget -q -O /workspace/bulk_generate.py "$REPO/bulk_generate.py"
wget -q -O /workspace/bulk_nsfw.py "$REPO/bulk_nsfw.py"
wget -q -O /workspace/bulk_generate_woman.py "$REPO/bulk_generate_woman.py"
wget -q -O /workspace/bulk_nsfw_woman.py "$REPO/bulk_nsfw_woman.py"
wget -q -O /workspace/bulk_fullbody.py "$REPO/bulk_fullbody.py"
wget -q -O /workspace/bulk_fullbody_woman.py "$REPO/bulk_fullbody_woman.py"
wget -q -O /workspace/bulk_nsfw_lustify.py "$REPO/bulk_nsfw_lustify.py"
wget -q -O /workspace/refine_folder.py "$REPO/refine_folder.py"
wget -q -O /workspace/bulk_insta_workflow.json "$REPO/bulk_insta_workflow.json"

# ─────────────────────────────────────────────────────────────────
# 11. INSTALL ZIP
# ─────────────────────────────────────────────────────────────────
apt-get update -qq && apt-get install -y -qq zip > /dev/null 2>&1 || true

# ─────────────────────────────────────────────────────────────────
# 12. START COMFYUI
# ─────────────────────────────────────────────────────────────────
echo "[12/12] Starting ComfyUI..."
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
echo "      python /workspace/bulk_generate.py        # SFW Instagram"
echo "      python /workspace/bulk_nsfw.py            # NSFW"
echo "      python /workspace/bulk_fullbody.py        # Full body shots"
echo "      python /workspace/bulk_nsfw_lustify.py    # NSFW with Lustify"
echo ""
echo "    Woman LoRA (sks_woman):"
echo "      python /workspace/bulk_generate_woman.py    # SFW Instagram"
echo "      python /workspace/bulk_nsfw_woman.py        # NSFW"
echo "      python /workspace/bulk_fullbody_woman.py    # Full body shots"
echo ""
echo "    Refinement:"
echo "      python /workspace/refine_folder.py nova_insta  # Polish images"
echo ""
echo "  OUTPUT: $COMFY/output/nova_insta/ or nova_nsfw/ or woman_*/"
echo ""
echo "  TO DOWNLOAD:"
echo "    cd $COMFY/output && zip -r /workspace/all.zip ."
echo "    # Then download via FileBrowser (port 8080)"
echo ""
echo "  CIVITAI DOWNLOADS:"
echo "    export CIVITAI_TOKEN='your_key'"
echo "    wget -O $COMFY/models/checkpoints/name.safetensors \\"
echo "        'https://civitai.com/api/download/models/VERSION_ID?token=\$CIVITAI_TOKEN'"
echo ""
echo "═══════════════════════════════════════════════════════════════"
