#!/usr/bin/env python3
"""
IP-Adapter Bulk Generator v2
Randomized prompts + Face consistency
Upload reference image to ComfyUI/input first!
"""

import json
import urllib.request
import random
import time

COMFY_URL = "http://127.0.0.1:18188"
NUM_IMAGES = 50

NEGATIVE = "airbrushed, plastic skin, smooth skin, cartoon, drawing, painting, cgi, blurry, watermark, text, logo, oversaturated, overexposed, painted lips, bad hands, malformed fingers"

# ═══════════════════════════════════════════════════════════════════
# RANDOMIZATION POOLS
# ═══════════════════════════════════════════════════════════════════

TOPS = [
    ("cutout crop top", ["white", "black", "pink", "nude"]),
    ("halter crop top", ["black", "white", "red"]),
    ("strappy top", ["yellow", "white", "pink"]),
    ("bodycon dress", ["black", "white", "pink", "red", "nude"]),
    ("strapless dress", ["black", "white", "red"]),
    ("wrap mini dress", ["pink", "black", "white", "red"]),
    ("bikini top", ["black", "white", "pink", "red"]),
    ("sports bra", ["black", "white", "grey"]),
    ("oversized tee", ["white", "black", "grey"]),
    ("silk pajama set", ["pink", "white", "black"]),
    ("fitted top", ["black", "white", "nude"]),
]

BOTTOMS = [
    "mini skirt",
    "high waisted jeans",
    "yoga pants",
    "shorts",
    "",  # for dresses
]

BOTTOM_COLORS = ["black", "white", "pink", "nude", "blue"]

ACCESSORIES = [
    "belly button piercing",
    "gold necklace",
    "small hoop earrings",
    "choker necklace",
    "",
    "",  # empty = no accessory sometimes
]

HAIR = [
    "long black hair straight",
    "long dark hair",
    "ponytail",
    "messy hair",
    "hair down",
]

POSES = [
    "mirror selfie, standing pose, phone in hand",
    "close up selfie, looking at camera",
    "sitting on bed, looking down, candid",
    "full body, hand touching hair",
    "close up portrait, slight pout",
    "laying down, relaxed pose",
    "medium shot, natural pose",
]

LOCATIONS = [
    "bedroom mirror, natural window light",
    "bedroom with plants, soft lighting",
    "bathroom mirror, warm lighting",
    "minimalist bedroom, afternoon sun",
    "cozy bedroom, soft moody lighting",
    "gym mirror, bright lighting",
    "living room, natural light",
    "hotel room mirror",
]

QUALITY = ", ultra realistic, natural skin texture, visible pores, film grain, soft natural lighting"

# ═══════════════════════════════════════════════════════════════════


def build_prompt():
    # Pick top and its color
    top_item, top_colors = random.choice(TOPS)
    top_color = random.choice(top_colors)
    top = f"{top_color} {top_item}"

    # Bottom (skip if dress)
    if "dress" in top_item or "pajama" in top_item:
        bottom = ""
    else:
        bottom_item = random.choice([b for b in BOTTOMS if b])
        bottom_color = random.choice(BOTTOM_COLORS)
        bottom = f", {bottom_color} {bottom_item}"

    accessory = random.choice(ACCESSORIES)
    if accessory:
        accessory = f", {accessory}"

    hair = random.choice(HAIR)
    pose = random.choice(POSES)
    location = random.choice(LOCATIONS)

    prompt = f"sks_nova, woman, {top}{bottom}{accessory}, {hair}, {pose}, {location}{QUALITY}"
    return prompt


def queue_prompt(workflow):
    data = json.dumps({"prompt": workflow}).encode("utf-8")
    req = urllib.request.Request(
        f"{COMFY_URL}/prompt",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    try:
        response = urllib.request.urlopen(req)
        result = json.loads(response.read())
        return result.get("prompt_id")
    except Exception as e:
        print(f"Error: {e}")
        return None


def main():
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "juggernautXL_v9.safetensors"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "sdxl_vae.safetensors"}},
        "3": {"class_type": "LoraLoader", "inputs": {
            "model": ["1", 0], "clip": ["1", 1],
            "lora_name": "sks_nova_lora_v1.safetensors",
            "strength_model": 0.75, "strength_clip": 0.75
        }},
        "4": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x-UltraSharp.pth"}},
        "5": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"}},
        "6": {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": "ip-adapter-faceid_sdxl.bin"}},
        "7": {"class_type": "LoadImage", "inputs": {"image": "reference_face.png"}},
        "9": {"class_type": "IPAdapterInsightFaceLoader", "inputs": {"provider": "CUDA"}},
        "8": {"class_type": "IPAdapterFaceID", "inputs": {
            "model": ["3", 0],
            "ipadapter": ["6", 0],
            "image": ["7", 0],
            "clip_vision": ["5", 0],
            "insightface": ["9", 0],
            "weight": 0.7,
            "weight_faceidv2": 1,
            "weight_type": "linear",
            "combine_embeds": "concat",
            "start_at": 0,
            "end_at": 1,
            "embeds_scaling": "V only"
        }},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": "placeholder"}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": NEGATIVE}},
        "12": {"class_type": "EmptyLatentImage", "inputs": {"width": 864, "height": 1152, "batch_size": 1}},
        "13": {"class_type": "KSampler", "inputs": {
            "model": ["8", 0],
            "positive": ["10", 0],
            "negative": ["11", 0],
            "latent_image": ["12", 0],
            "seed": 0,
            "control_after_generate": "increment",
            "steps": 49,
            "cfg": 3,
            "sampler_name": "dpmpp_2m_sde",
            "scheduler": "karras",
            "denoise": 0.65
        }},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["2", 0]}},
        "15": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["4", 0], "image": ["14", 0]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": "nova_ipadapter/img"}}
    }

    print("═══════════════════════════════════════════════════════════")
    print(f"  IP-ADAPTER BULK GENERATOR v2")
    print(f"  {NUM_IMAGES} randomized images")
    print(f"  Make sure reference_face.png is in ComfyUI/input/")
    print("═══════════════════════════════════════════════════════════")

    queued = 0
    base_seed = random.randint(0, 2**32 - 1)

    for i in range(NUM_IMAGES):
        prompt = build_prompt()
        cfg = random.choice([3, 4])

        print(f"\n[{i+1}/{NUM_IMAGES}] CFG={cfg}")
        print(f"    {prompt[:70]}...")

        workflow["10"]["inputs"]["text"] = prompt
        workflow["13"]["inputs"]["seed"] = base_seed + i
        workflow["13"]["inputs"]["cfg"] = cfg

        prompt_id = queue_prompt(workflow)
        if prompt_id:
            print(f"    Queued: {prompt_id}")
            queued += 1

        time.sleep(0.3)

    print(f"\n═══════════════════════════════════════════════════════════")
    print(f"  DONE! Queued {queued} images")
    print(f"  Output: ComfyUI/output/nova_ipadapter/")
    print("═══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
