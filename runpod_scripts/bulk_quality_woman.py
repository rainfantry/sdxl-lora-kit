#!/usr/bin/env python3
"""
Quality Pipeline Generator - Full Factory
Generate → Upscale → Face Detail → Save
Uses PornMaster for Asian realism
1 image at a time, fully polished
80% SFW / 20% NSFW, natural aesthetic only
"""

import json
import urllib.request
import random
import time

COMFY_URL = "http://127.0.0.1:18188"

TRIGGER = "sks_woman, beautiful asian woman"
QUALITY = "ultra realistic, natural skin texture, visible pores, film grain, candid photo, professional photography, 8k uhd, soft natural lighting"
NEGATIVE = "gothic, corset, alternative, punk, goth, dark makeup, excessive makeup, heavy makeup, airbrushed, plastic skin, smooth skin, cartoon, drawing, painting, cgi, blurry, watermark, text, logo, oversaturated, overexposed"

# ═══════════════════════════════════════════════════════════════════
# SFW OUTFITS - Natural cute aesthetic
# ═══════════════════════════════════════════════════════════════════
SFW_OUTFITS = [
    # Basics
    "white crop top, high waisted jeans, casual",
    "beige ribbed tank top, denim mini skirt",
    "black tank top, denim shorts, summer",
    "white bodycon mini dress, simple elegant",
    "cropped sweater, yoga pants, cozy",
    "tube top, low rise jeans, 2000s aesthetic",
    "oversized band tee, no pants visible, lazy day",
    "halter top, pleated mini skirt",
    "spaghetti strap top, shorts, casual",

    # Cute casual
    "plaid shirt tied at waist, denim shorts, cowgirl vibes",
    "pink sundress, summer day",
    "floral mini dress, feminine",
    "cropped hoodie, bike shorts, athleisure",
    "off shoulder sweater, boyfriend jeans",
    "button up shirt partially unbuttoned, relaxed",
    "tennis skirt, fitted top, sporty",

    # Swimwear
    "bikini, beach day",
    "string bikini, poolside",
    "one piece swimsuit, vacation vibes",

    # Loungewear
    "sports bra, sweatpants, gym",
    "silk cami, shorts, bedroom morning",
    "bralette visible under sheer top",
]

# ═══════════════════════════════════════════════════════════════════
# NSFW - Natural, nothing staged
# ═══════════════════════════════════════════════════════════════════
NSFW_OUTFITS = [
    "topless, covering chest with arm, shy expression, bedroom",
    "topless, hand on chest, natural pose, morning light",
    "nude, sitting on bed, white sheets covering lower body",
    "just panties, topless, mirror selfie, hand covering one breast",
    "sheer top, nipples visible, casual at home",
    "naked, towel around waist, just out of shower, wet hair",
    "white lace bra and panties, simple lingerie",
    "nude laying in bed, sheets tangled, morning",
    "topless, back to camera, looking over shoulder, bedroom",
    "oversized shirt only, slight underboob, no pants",
    "nude selfie, hand between legs for modesty",
    "taking off shirt, caught mid-action",
]

# ═══════════════════════════════════════════════════════════════════
# POSES - Mixed distances
# ═══════════════════════════════════════════════════════════════════
POSES = [
    # Selfies
    "selfie angle, phone visible in frame, close up",
    "selfie, looking at phone camera, slight smile",
    "selfie, peace sign, playful",
    "selfie from above, looking up at camera",

    # Medium
    "mirror selfie, phone covering face partially, waist up",
    "sitting on bed, relaxed pose",
    "standing in doorway, half body visible",
    "leaning against wall, casual",

    # Full body
    "full body mirror selfie, phone at chest level",
    "full body, sitting on floor, legs crossed",
    "standing pose, hand on hip, full length mirror",
    "kneeling on bed, full body visible",
]

LOCATIONS = [
    "bedroom, natural window light, plants visible",
    "bathroom mirror, warm lighting",
    "messy bedroom, fairy lights in background",
    "minimalist apartment, bright and clean",
    "hotel room, large mirror",
    "closet mirror, clothes hanging",
    "living room, afternoon sun",
]

HAIR = [
    "long black hair, straight, glossy",
    "dark brown hair, natural waves",
    "mint green hair, trendy",
    "silver blonde highlights",
    "messy bun, effortless",
    "high ponytail, sleek",
    "hair down, side part",
    "curtain bangs, trendy",
]

EXTRAS = [
    "", "", "",  # most of the time nothing
    "pink phone case",
    "gold layered necklaces",
    "small hoop earrings",
    "belly button piercing",
]

# ═══════════════════════════════════════════════════════════════════

NUM_PROMPTS = 20
BATCH_SIZE = 1  # Quality over quantity
STEPS = 50  # More steps
CFG = 7.0
WIDTH = 864
HEIGHT = 1152
LORA_STRENGTH = 0.75  # Slightly lower for better realism

HIRES_SCALE = 1.5  # Upscale factor
HIRES_DENOISE = 0.35  # Refine during upscale

NSFW_RATIO = 0.2


def build_prompt():
    if random.random() < NSFW_RATIO:
        outfit = random.choice(NSFW_OUTFITS)
    else:
        outfit = random.choice(SFW_OUTFITS)

    parts = [
        TRIGGER,
        outfit,
        random.choice(POSES),
        random.choice(LOCATIONS),
        random.choice(HAIR),
        random.choice(EXTRAS),
        QUALITY,
    ]
    parts = [p for p in parts if p]
    return ", ".join(parts)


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
    # Full quality workflow:
    # 1. Load checkpoint + LoRA
    # 2. Generate base image at higher steps
    # 3. Upscale with model
    # 4. HiRes fix (KSampler on upscaled latent)
    # 5. Save

    workflow = {
        # Load models
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "pornmaster.safetensors"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "sdxl_vae.safetensors"}},
        "3": {"class_type": "LoraLoader", "inputs": {
            "model": ["1", 0], "clip": ["1", 1],
            "lora_name": "sks_woman_lora_v3.safetensors",
            "strength_model": LORA_STRENGTH, "strength_clip": LORA_STRENGTH
        }},
        "4": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x-UltraSharp.pth"}},

        # Encode prompts
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": "placeholder"}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": NEGATIVE}},

        # Generate base image
        "20": {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": BATCH_SIZE}},
        "21": {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "positive": ["10", 0], "negative": ["11", 0], "latent_image": ["20", 0],
            "seed": 0, "control_after_generate": "randomize",
            "steps": STEPS, "cfg": CFG, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 1
        }},
        "22": {"class_type": "VAEDecode", "inputs": {"samples": ["21", 0], "vae": ["2", 0]}},

        # Upscale with model
        "30": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["4", 0], "image": ["22", 0]}},

        # Scale down to reasonable size (1.5x original)
        "31": {"class_type": "ImageScale", "inputs": {
            "image": ["30", 0],
            "upscale_method": "lanczos",
            "width": int(WIDTH * HIRES_SCALE),
            "height": int(HEIGHT * HIRES_SCALE),
            "crop": "disabled"
        }},

        # Encode to latent for HiRes fix
        "32": {"class_type": "VAEEncode", "inputs": {"pixels": ["31", 0], "vae": ["2", 0]}},

        # HiRes fix pass
        "33": {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "positive": ["10", 0], "negative": ["11", 0], "latent_image": ["32", 0],
            "seed": 0, "control_after_generate": "randomize",
            "steps": 25, "cfg": CFG, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras",
            "denoise": HIRES_DENOISE
        }},
        "34": {"class_type": "VAEDecode", "inputs": {"samples": ["33", 0], "vae": ["2", 0]}},

        # Save final
        "50": {"class_type": "SaveImage", "inputs": {"images": ["34", 0], "filename_prefix": "woman_quality/img"}}
    }

    print("═══════════════════════════════════════════════════════════")
    print("  QUALITY PIPELINE (PornMaster + HiRes Fix)")
    print(f"  {NUM_PROMPTS} images, fully processed each")
    print(f"  Base: {WIDTH}x{HEIGHT} → Final: {int(WIDTH*HIRES_SCALE)}x{int(HEIGHT*HIRES_SCALE)}")
    print("═══════════════════════════════════════════════════════════")

    queued = 0
    for i in range(NUM_PROMPTS):
        prompt = build_prompt()
        is_nsfw = any(word in prompt.lower() for word in ["topless", "nude", "naked", "nipple", "panties", "sheer"])
        tag = "[NSFW]" if is_nsfw else "[SFW] "
        print(f"\n[{i+1}/{NUM_PROMPTS}] {tag} {prompt[:55]}...")

        workflow["10"]["inputs"]["text"] = prompt
        seed = random.randint(0, 2**32 - 1)
        workflow["21"]["inputs"]["seed"] = seed
        workflow["33"]["inputs"]["seed"] = seed

        prompt_id = queue_prompt(workflow)
        if prompt_id:
            print(f"    Queued: {prompt_id}")
            queued += 1

        time.sleep(0.5)

    print(f"\n═══════════════════════════════════════════════════════════")
    print(f"  DONE! Queued {queued} images")
    print(f"  Output: ComfyUI/output/woman_quality/")
    print(f"  Final size: {int(WIDTH*HIRES_SCALE)}x{int(HEIGHT*HIRES_SCALE)} per image")
    print("═══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
