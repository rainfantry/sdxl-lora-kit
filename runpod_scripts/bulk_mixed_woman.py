#!/usr/bin/env python3
"""
Bulk Mixed Generator - Natural Instagram Aesthetic
Mix of selfies, full body, 20% nudity
No gothic/corset - casual cute only
"""

import json
import urllib.request
import random
import time

COMFY_URL = "http://127.0.0.1:18188"

TRIGGER = "sks_woman, asian woman"
QUALITY = "ultra realistic, natural skin texture, candid photo, iphone quality, 8k"
NEGATIVE = "gothic, corset, alternative, punk, goth makeup, dark makeup, excessive makeup, airbrushed, plastic skin, cartoon, drawing, painting, cgi, blurry, watermark, text"

# ═══════════════════════════════════════════════════════════════════
# SFW OUTFITS (80% of prompts)
# ═══════════════════════════════════════════════════════════════════
SFW_OUTFITS = [
    # Crop tops & basics
    "white crop top, high waisted jeans",
    "beige tank top, mini skirt",
    "black tank top, denim shorts",
    "white bodycon dress, simple",
    "cropped sweater, yoga pants",
    "tube top, low rise jeans",
    "ribbed tank top, sweatpants, cozy",
    "oversized t-shirt, no pants visible",
    "halter top, pleated skirt",
    "spaghetti strap top, shorts",

    # Cute casual
    "plaid shirt tied at waist, denim shorts, cowgirl aesthetic",
    "pink sundress, summer vibes",
    "floral mini dress, strappy sandals",
    "cropped hoodie, bike shorts",
    "off shoulder top, jeans",
    "babydoll dress, cute",
    "button up shirt partially unbuttoned",
    "tennis skirt, polo shirt",
    "cheerleader aesthetic, crop top, mini skirt",

    # Swimwear (counts as SFW)
    "bikini top, sarong",
    "one piece swimsuit, beach vibes",
    "string bikini, pool background",

    # Casual loungewear
    "sports bra, sweatpants, gym aesthetic",
    "bralette, cardigan, cozy",
    "silk pajama set, morning light",
]

# ═══════════════════════════════════════════════════════════════════
# NSFW OUTFITS (20% of prompts) - Natural, nothing too staged
# ═══════════════════════════════════════════════════════════════════
NSFW_OUTFITS = [
    "topless, covering with arm, shy",
    "topless, hand on chest, bedroom",
    "nude, sitting on bed, sheets covering lower body",
    "just panties, topless, mirror selfie, hand covering",
    "sheer top, visible nipples, casual",
    "naked, towel around waist, just out of shower",
    "lingerie set, lace bra and panties, simple",
    "nude laying in bed, morning light, sheets tangled",
    "topless, back to camera, looking over shoulder",
    "just wearing oversized shirt, no pants, slight underboob",
]

# ═══════════════════════════════════════════════════════════════════
# POSES - Mix of distances
# ═══════════════════════════════════════════════════════════════════
POSES = [
    # Close selfies (40%)
    "selfie, phone in hand, close up face and shoulders",
    "selfie angle, looking at camera, slight smile",
    "duck face selfie, playful",
    "selfie, peace sign",

    # Medium shots (30%)
    "mirror selfie, waist up visible",
    "sitting on bed, medium shot",
    "standing in doorway, half body",
    "leaning against wall, casual pose",

    # Full body (30%)
    "full body mirror selfie, standing",
    "full body, sitting on floor",
    "full length mirror, hand on hip",
    "standing pose, full body visible",
]

LOCATIONS = [
    "bedroom mirror, natural light from window",
    "bathroom mirror, warm lighting",
    "messy bedroom, fairy lights",
    "living room, plants in background",
    "hotel room, big mirror",
    "closet mirror, clothes visible",
    "bright apartment, minimalist",
]

HAIR = [
    "long black hair, straight",
    "dark brown hair, wavy",
    "mint green hair, trendy",
    "silver blonde hair",
    "hair in messy bun",
    "ponytail, casual",
    "hair down, natural",
]

EXTRAS = [
    "",  # nothing extra most of the time
    "",
    "",
    "pink phone case",
    "gold necklace",
    "small earrings",
    "scrunchie on wrist",
    "holding phone up",
]

# ═══════════════════════════════════════════════════════════════════

NUM_PROMPTS = 20
BATCH_SIZE = 4
STEPS = 35
CFG = 7.5
WIDTH = 864
HEIGHT = 1152
LORA_STRENGTH = 0.80

NSFW_RATIO = 0.2  # 20% nudity


def build_prompt():
    # 20% chance of NSFW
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
    # Filter empty strings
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
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "juggernautXL_v9.safetensors"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "sdxl_vae.safetensors"}},
        "3": {"class_type": "LoraLoader", "inputs": {
            "model": ["1", 0], "clip": ["1", 1],
            "lora_name": "sks_woman_lora_v3.safetensors",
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
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "woman_mixed/batch"}}
    }

    print("═══════════════════════════════════════════════════════════")
    print(f"  MIXED BULK GENERATOR (80% SFW / 20% NSFW)")
    print(f"  Queuing {NUM_PROMPTS} prompts x {BATCH_SIZE} images = {NUM_PROMPTS * BATCH_SIZE} total")
    print("═══════════════════════════════════════════════════════════")

    queued = 0
    for i in range(NUM_PROMPTS):
        prompt = build_prompt()
        is_nsfw = any(word in prompt.lower() for word in ["topless", "nude", "naked", "nipple", "panties"])
        tag = "[NSFW]" if is_nsfw else "[SFW] "
        print(f"\n[{i+1}/{NUM_PROMPTS}] {tag} {prompt[:60]}...")

        workflow["5"]["inputs"]["text"] = prompt
        workflow["8"]["inputs"]["seed"] = random.randint(0, 2**32 - 1)

        prompt_id = queue_prompt(workflow)
        if prompt_id:
            print(f"    Queued: {prompt_id}")
            queued += 1

        time.sleep(0.3)

    print(f"\n═══════════════════════════════════════════════════════════")
    print(f"  DONE! Queued {queued} prompts ({queued * BATCH_SIZE} images)")
    print(f"  Output: ComfyUI/output/woman_mixed/")
    print("═══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
