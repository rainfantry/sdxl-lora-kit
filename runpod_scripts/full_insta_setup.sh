#!/bin/bash
# ═══════════════════════════════════════════════════════════════════
# FULL INSTAGRAM CONTENT FARM SETUP v3
# Supports both /workspace/ComfyUI and /workspace/runpod-slim/ComfyUI
# Includes IP-Adapter Face for consistent faces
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

# Install essentials first
apt-get update -qq && apt-get install -y -qq unzip zip > /dev/null 2>&1 || true

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  INSTAGRAM CONTENT FARM - FULL SETUP v3 (+ IP-Adapter)"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ─────────────────────────────────────────────────────────────────
# DETECT COMFYUI LOCATION
# ─────────────────────────────────────────────────────────────────
if [ -d "/workspace/runpod-slim/ComfyUI" ]; then
    COMFY="/workspace/runpod-slim/ComfyUI"
    echo "[DETECTED] Using runpod-slim ComfyUI: $COMFY"
elif [ -d "/workspace/ComfyUI" ]; then
    COMFY="/workspace/ComfyUI"
    echo "[DETECTED] Using standard ComfyUI: $COMFY"
else
    echo "[1/14] Installing ComfyUI..."
    git clone https://github.com/comfyanonymous/ComfyUI.git
    cd ComfyUI && pip install -q -r requirements.txt && cd ..
    COMFY="/workspace/ComfyUI"
fi

# ─────────────────────────────────────────────────────────────────
# CUSTOM NODES
# ─────────────────────────────────────────────────────────────────
# Impact Pack
if [ ! -d "$COMFY/custom_nodes/ComfyUI-Impact-Pack" ]; then
    echo "[2/14] Installing Impact Pack..."
    cd $COMFY/custom_nodes
    git clone https://github.com/ltdrdata/ComfyUI-Impact-Pack.git
    cd ComfyUI-Impact-Pack && pip install -q -r requirements.txt
    cd /workspace
else
    echo "[2/14] Impact Pack already installed"
fi

# ControlNet Aux
if [ ! -d "$COMFY/custom_nodes/comfyui_controlnet_aux" ]; then
    echo "[3/14] Installing ControlNet Aux..."
    cd $COMFY/custom_nodes
    git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git
    pip install -q -r comfyui_controlnet_aux/requirements.txt
    cd /workspace
else
    echo "[3/14] ControlNet Aux already installed"
fi

# IP-Adapter Plus
if [ ! -d "$COMFY/custom_nodes/ComfyUI_IPAdapter_plus" ]; then
    echo "[4/14] Installing IP-Adapter Plus..."
    cd $COMFY/custom_nodes
    git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus.git
    pip install -q insightface onnxruntime-gpu
    cd /workspace
else
    echo "[4/14] IP-Adapter Plus already installed"
    pip install -q insightface onnxruntime-gpu
fi

# ─────────────────────────────────────────────────────────────────
# FACE DETECTION MODELS
# ─────────────────────────────────────────────────────────────────
mkdir -p "$COMFY/models/ultralytics/bbox"
if [ ! -f "$COMFY/models/ultralytics/bbox/face_yolov8n.pt" ]; then
    echo "[5/14] Downloading face detection model..."
    wget -q --show-progress -O "$COMFY/models/ultralytics/bbox/face_yolov8n.pt" \
        "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n.pt"
else
    echo "[5/14] Face detection model already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# CHECKPOINTS
# ─────────────────────────────────────────────────────────────────
mkdir -p "$COMFY/models/checkpoints"

# Juggernaut XL v9
if [ ! -f "$COMFY/models/checkpoints/juggernautXL_v9.safetensors" ]; then
    echo "[6/14] Downloading Juggernaut XL v9 (~6.5GB)..."
    wget -q --show-progress -O "$COMFY/models/checkpoints/juggernautXL_v9.safetensors" \
        "https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/resolve/main/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
else
    echo "[6/14] Juggernaut XL already downloaded"
fi

# Lustify v2
if [ ! -f "$COMFY/models/checkpoints/lustify_v2.safetensors" ]; then
    echo "[7/14] Downloading Lustify v2 (~7GB)..."
    wget -q --show-progress -O "$COMFY/models/checkpoints/lustify_v2.safetensors" \
        "https://huggingface.co/TheImposterImposters/LUSTIFY-v2.0/resolve/main/lustifySDXLNSFWSFW_v20.safetensors"
else
    echo "[7/14] Lustify already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# VAE
# ─────────────────────────────────────────────────────────────────
mkdir -p "$COMFY/models/vae"
if [ ! -f "$COMFY/models/vae/sdxl_vae.safetensors" ]; then
    echo "[8/14] Downloading SDXL VAE..."
    wget -q --show-progress -O "$COMFY/models/vae/sdxl_vae.safetensors" \
        "https://huggingface.co/stabilityai/sdxl-vae/resolve/main/sdxl_vae.safetensors"
else
    echo "[8/14] SDXL VAE already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# UPSCALER
# ─────────────────────────────────────────────────────────────────
mkdir -p "$COMFY/models/upscale_models"
if [ ! -f "$COMFY/models/upscale_models/4x-UltraSharp.pth" ]; then
    echo "[9/14] Downloading 4x UltraSharp..."
    wget -q --show-progress -O "$COMFY/models/upscale_models/4x-UltraSharp.pth" \
        "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"
else
    echo "[9/14] Upscaler already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# IP-ADAPTER MODELS
# ─────────────────────────────────────────────────────────────────
mkdir -p "$COMFY/models/clip_vision" "$COMFY/models/ipadapter" "$COMFY/models/insightface/models"

# CLIP Vision
if [ ! -f "$COMFY/models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors" ]; then
    echo "[10/14] Downloading CLIP Vision for IP-Adapter..."
    wget -q --show-progress -O "$COMFY/models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors" \
        "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors"
else
    echo "[10/14] CLIP Vision already downloaded"
fi

# IP-Adapter FaceID SDXL
if [ ! -f "$COMFY/models/ipadapter/ip-adapter-faceid_sdxl.bin" ]; then
    echo "[11/14] Downloading IP-Adapter FaceID SDXL..."
    wget -q --show-progress -O "$COMFY/models/ipadapter/ip-adapter-faceid_sdxl.bin" \
        "https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid_sdxl.bin"
else
    echo "[11/14] IP-Adapter FaceID already downloaded"
fi

# InsightFace (antelopev2)
if [ ! -d "$COMFY/models/insightface/models/antelopev2" ]; then
    echo "[12/14] Downloading InsightFace model..."
    cd "$COMFY/models/insightface/models"
    wget -q --show-progress -O antelopev2.zip "https://huggingface.co/MonsterMMORPG/tools/resolve/main/antelopev2.zip"
    unzip -q -o antelopev2.zip
    rm antelopev2.zip
    cd /workspace
else
    echo "[12/14] InsightFace already downloaded"
fi

# ─────────────────────────────────────────────────────────────────
# LORAS
# ─────────────────────────────────────────────────────────────────
mkdir -p "$COMFY/models/loras"
pip install -q huggingface_hub

echo "[13/14] LoRA download (requires HuggingFace login for private repos)..."
echo "    Run: huggingface-cli login"
echo "    Or upload manually via FileBrowser/SCP"

# ─────────────────────────────────────────────────────────────────
# CIVITAI (Optional)
# ─────────────────────────────────────────────────────────────────
if [ -n "$CIVITAI_TOKEN" ]; then
    if [ ! -f "$COMFY/models/checkpoints/pornmaster.safetensors" ]; then
        echo "[CIVITAI] Downloading PornMaster Pro (~7GB)..."
        wget -q --show-progress -O "$COMFY/models/checkpoints/pornmaster.safetensors" \
            "https://civitai.red/api/download/models/2551619?fileId=2440003&token=$CIVITAI_TOKEN"
    fi
else
    echo "[CIVITAI] No token. Set CIVITAI_TOKEN to download PornMaster"
fi

# ─────────────────────────────────────────────────────────────────
# BULK SCRIPTS
# ─────────────────────────────────────────────────────────────────
echo "[14/14] Downloading bulk scripts..."
REPO="https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts"
wget -q -O /workspace/bulk_curated.py "$REPO/bulk_curated.py"
wget -q -O /workspace/bulk_ipadapter.py "$REPO/bulk_ipadapter.py"


# ─────────────────────────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  SETUP COMPLETE!"
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo "  ComfyUI: $COMFY"
echo ""
echo "  GENERATORS:"
echo "    python /workspace/bulk_curated.py     # 20 curated prompts"
echo "    python /workspace/bulk_ipadapter.py   # With face consistency"
echo ""
echo "  IP-ADAPTER USAGE:"
echo "    1. Upload reference face to: $COMFY/input/reference_face.png"
echo "    2. Run: python /workspace/bulk_ipadapter.py"
echo ""
echo "  OUTPUT: $COMFY/output/nova_*/..."
echo ""
echo "═══════════════════════════════════════════════════════════════"
