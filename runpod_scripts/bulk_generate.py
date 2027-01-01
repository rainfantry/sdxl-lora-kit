#!/usr/bin/env python3
"""
Bulk Instagram Content Generator for ComfyUI
Fire-and-forget: queues multiple prompts, each with batch_size images
Run on RunPod alongside ComfyUI

Usage:
    python bulk_generate.py

Output: /workspace/ComfyUI/output/nova_insta/
"""

import json
import urllib.request
import random
import time

COMFY_URL = "http://127.0.0.1:8188"

# ═══════════════════════════════════════════════════════════════════
# PROMPT TEMPLATES - Shy Asian Girl Instagram Aesthetic
# ═══════════════════════════════════════════════════════════════════

# Base trigger (always included)
TRIGGER = "sks_nova, shy asian woman"

# Quality suffix (always included)
QUALITY = "ultra realistic skin texture, visible pores, 8k uhd, dslr, soft lighting, high quality, instagram photo, iphone quality"

# Negative prompt
NEGATIVE = "ugly, deformed, noisy, blurry, distorted, disfigured, bad anatomy, bad proportions, duplicate, cropped, lowres, jpeg artifacts, watermark, text, logo, cartoon, 3d render, anime, drawing, painting, illustration, cgi, doll, plastic skin, oversaturated, overexposed, phone in hand, holding phone"

# ═══════════════════════════════════════════════════════════════════
# PROMPT VARIATIONS - Mix and match these
# ═══════════════════════════════════════════════════════════════════

LOCATIONS = [
    "mirror selfie, bedroom, soft natural window light",
    "mirror selfie, bathroom, warm lighting",
    "bedroom, sitting on bed, natural daylight",
    "living room, cozy lighting, on couch",
    "vanity mirror, soft pink lighting",
    "closet mirror, getting ready",
    "outdoor park, golden hour sunlight",
    "cafe window seat, soft ambient light",
]

OUTFITS = [
    "white crop top, high waisted jeans",
    "black mini skirt, strappy top",
    "oversized hoodie, shorts",
    "yellow bikini top, mini skirt",
    "white tank top, denim shorts",
    "black lace bralette, cardigan",
    "pink crop top, yoga pants",
    "off-shoulder sweater, leggings",
    "halter top, pleated skirt",
    "satin camisole, pajama shorts",
    "sports bra, sweatpants",
    "tube top, cargo pants",
    "cropped sweater, mini skirt",
    "bodysuit, high waisted pants",
    "floral sundress",
]

HAIR = [
    "long black hair, straight",
    "long black hair, wavy",
    "blonde highlights, long hair",
    "silver blonde hair, straight",
    "dark brown hair, soft curls",
    "black hair with bangs",
    "ponytail, face framing pieces",
    "messy bun, loose strands",
]

EXPRESSIONS = [
    "subtle smile, looking at camera",
    "soft pout, eye contact",
    "looking down shyly, slight smile",
    "playful expression, head tilt",
    "serene expression, relaxed",
    "confident gaze, soft smile",
    "candid laugh, natural",
    "dreamy look, soft eyes",
]

DETAILS = [
    "belly button piercing",
    "delicate necklace, belly button piercing",
    "small earrings, minimal jewelry",
    "layered necklaces",
    "hair clips, cute accessories",
    "choker necklace",
]

# ═══════════════════════════════════════════════════════════════════
# GENERATION SETTINGS
# ═══════════════════════════════════════════════════════════════════

NUM_PROMPT_VARIATIONS = 20  # How many different prompts to generate
BATCH_SIZE = 4              # Images per prompt (4 = good balance)
STEPS = 35                  # Sampling steps (35 = quality)
CFG = 7.5                   # CFG scale
WIDTH = 864                 # Base width (upscaled later)
HEIGHT = 1152               # Base height (4:5.3 ratio)
LORA_STRENGTH = 0.85        # Face LoRA strength

# ═══════════════════════════════════════════════════════════════════

def build_prompt():
    """Generate a random prompt combination"""
    parts = [
        TRIGGER,
        random.choice(LOCATIONS),
        random.choice(OUTFITS),
        random.choice(HAIR),
        random.choice(EXPRESSIONS),
        random.choice(DETAILS),
        QUALITY,
    ]
    return ", ".join(parts)


def queue_prompt(workflow, prompt_text):
    """Queue a workflow to ComfyUI"""
    # Update prompt in workflow
    workflow["5"]["widgets_values"][0] = prompt_text
    workflow["5"]["inputs"] = {"clip": ["3", 1]}  # Ensure connection

    # Randomize seed
    workflow["8"]["widgets_values"][0] = random.randint(0, 2**32 - 1)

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
        print(f"Error queuing prompt: {e}")
        return None


def main():
    # Load base workflow
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workflow_path = os.path.join(script_dir, "bulk_insta_workflow.json")

    # If running from /workspace, try alternate path
    if not os.path.exists(workflow_path):
        workflow_path = "/workspace/bulk_insta_workflow.json"
    if not os.path.exists(workflow_path):
        # Download from repo
        print("Downloading workflow...")
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/rainfantry/sdxl-lora-kit/master/runpod_scripts/bulk_insta_workflow.json",
            "/workspace/bulk_insta_workflow.json"
        )
        workflow_path = "/workspace/bulk_insta_workflow.json"

    with open(workflow_path, "r") as f:
        base_workflow = json.load(f)

    # Build workflow dict from nodes
    workflow = {}
    for node in base_workflow["nodes"]:
        node_id = str(node["id"])
        workflow[node_id] = {
            "class_type": node["type"],
            "inputs": {}
        }
        if "widgets_values" in node:
            workflow[node_id]["widgets_values"] = node["widgets_values"]
        if "inputs" in node:
            for inp in node["inputs"]:
                if inp.get("link"):
                    # Find the link
                    for link in base_workflow["links"]:
                        if link[0] == inp["link"]:
                            workflow[node_id]["inputs"][inp["name"]] = [str(link[1]), link[2]]
                            break

    # Properly structure for API
    api_workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "juggernautXL_v9.safetensors"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "sdxl_vae.safetensors"}},
        "3": {"class_type": "LoraLoader", "inputs": {
            "model": ["1", 0], "clip": ["1", 1],
            "lora_name": "sks_nova_lora_v1.safetensors",
            "strength_model": LORA_STRENGTH, "strength_clip": LORA_STRENGTH
        }},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": "placeholder"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": NEGATIVE}},
        "7": {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": BATCH_SIZE}},
        "8": {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
            "seed": 0, "control_after_generate": "randomize",
            "steps": STEPS, "cfg": CFG, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 1
        }},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["2", 0]}},
        "10": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x-UltraSharp.pth"}},
        "11": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["10", 0], "image": ["9", 0]}},
        "12": {"class_type": "ImageScaleBy", "inputs": {"image": ["11", 0], "upscale_method": "lanczos", "scale_by": 0.375}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": "nova_insta/batch"}}
    }

    print(f"═══════════════════════════════════════════════════════════")
    print(f"  BULK INSTAGRAM GENERATOR")
    print(f"  Queuing {NUM_PROMPT_VARIATIONS} prompts x {BATCH_SIZE} images = {NUM_PROMPT_VARIATIONS * BATCH_SIZE} total")
    print(f"═══════════════════════════════════════════════════════════")

    queued = 0
    for i in range(NUM_PROMPT_VARIATIONS):
        prompt = build_prompt()
        print(f"\n[{i+1}/{NUM_PROMPT_VARIATIONS}] {prompt[:80]}...")

        # Update workflow with this prompt
        api_workflow["5"]["inputs"]["text"] = prompt
        api_workflow["8"]["inputs"]["seed"] = random.randint(0, 2**32 - 1)

        prompt_id = queue_prompt(api_workflow, prompt)
        if prompt_id:
            print(f"    Queued: {prompt_id}")
            queued += 1

        # Small delay to not overwhelm
        time.sleep(0.5)

    print(f"\n═══════════════════════════════════════════════════════════")
    print(f"  DONE! Queued {queued} prompts ({queued * BATCH_SIZE} images)")
    print(f"  Output: /workspace/ComfyUI/output/nova_insta/")
    print(f"  Monitor progress in ComfyUI queue")
    print(f"═══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
