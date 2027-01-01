#!/usr/bin/env python3
"""
Bulk Full Body Instagram Generator
Focus: Full body shots, varied outfits, mirror selfies
"""

import json
import urllib.request
import random
import time

COMFY_URL = "http://127.0.0.1:18188"

TRIGGER = "sks_woman, asian woman"
QUALITY = "full body shot, ultra realistic skin texture, 8k uhd, dslr, high quality, professional photography"

NEGATIVE = "close up, face only, portrait crop, ugly, deformed, noisy, blurry, distorted, bad anatomy, bad proportions, duplicate, cropped, lowres, jpeg artifacts, watermark, text, logo, cartoon, 3d render, anime, drawing, cgi, doll, plastic skin"

# ═══════════════════════════════════════════════════════════════════
# FULL BODY SCENES - All explicitly full body
# ═══════════════════════════════════════════════════════════════════

OUTFITS = [
    # Casual Instagram
    "white crop top, white mini skirt, platform heels, belly button piercing",
    "black crop top, high waisted jeans, sneakers",
    "pink sundress, sandals, summer vibes",
    "oversized band tee, denim shorts, chunky sneakers",
    "white tank top, yoga pants, athletic",
    "floral mini dress, strappy heels",
    "tube top, cargo pants, trendy",
    "bodycon dress, heels, night out",
    "cropped sweater, pleated skirt, thigh highs",
    "halter top, low rise jeans, 2000s style",

    # Egirl/Gothic
    "red and black corset, lace tights, platform boots, gothic",
    "black corset, fishnet stockings, combat boots, alternative",
    "cat ears headband, corset top, patterned tights, egirl aesthetic",
    "plaid skirt, black crop top, knee high socks, schoolgirl",
    "leather pants, lace bralette, choker, edgy",
    "vinyl skirt, mesh top, platform shoes, alt fashion",
    "goth dress, layered chains, dark makeup, alternative",
    "striped tights, black mini skirt, band tee, punk",

    # Lingerie/Boudoir
    "red corset, black lace tights, sitting on bed, boudoir",
    "black lingerie set, sheer robe, bedroom",
    "white lace bodysuit, heels, elegant",
    "satin slip dress, barefoot, intimate",
    "lace bra and panties, sheer kimono, morning light",
    "corset and garter belt, stockings, vintage boudoir",

    # Swimwear
    "bikini, standing by pool, summer",
    "one piece swimsuit, beach cover up, vacation",
    "string bikini, sarong wrap, tropical",
]

POSES = [
    "full body mirror selfie, standing",
    "full body shot, standing in doorway",
    "full body, leaning against wall",
    "full body mirror selfie, hand on hip",
    "standing pose, one leg bent, full body",
    "full body, sitting on bed edge, legs visible",
    "full body kneeling on bed",
    "standing in room, full body visible",
    "full body, walking pose",
    "full length mirror selfie",
]

LOCATIONS = [
    "bedroom mirror, natural light, plants in background",
    "bathroom mirror, warm lighting",
    "full length mirror, messy bedroom, fairy lights",
    "arched mirror, modern apartment",
    "closet mirror, getting ready",
    "hotel room, large mirror",
    "bedroom, moody red lighting",
    "living room, natural daylight",
]

HAIR = [
    "long black hair straight",
    "blonde highlights wavy",
    "silver hair",
    "dark hair with bangs",
    "messy ponytail",
    "twin tails, egirl style",
]

# ═══════════════════════════════════════════════════════════════════

NUM_PROMPTS = 20
BATCH_SIZE = 4
STEPS = 35
CFG = 7.5
WIDTH = 768
HEIGHT = 1344  # Taller for full body
LORA_STRENGTH = 0.85


def build_prompt():
    parts = [
        TRIGGER,
        random.choice(OUTFITS),
        random.choice(POSES),
        random.choice(LOCATIONS),
        random.choice(HAIR),
        QUALITY,
    ]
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
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "woman_fullbody/batch"}}
    }

    print("═══════════════════════════════════════════════════════════")
    print(f"  FULL BODY BULK GENERATOR")
    print(f"  Queuing {NUM_PROMPTS} prompts x {BATCH_SIZE} images = {NUM_PROMPTS * BATCH_SIZE} total")
    print("═══════════════════════════════════════════════════════════")

    queued = 0
    for i in range(NUM_PROMPTS):
        prompt = build_prompt()
        print(f"\n[{i+1}/{NUM_PROMPTS}] {prompt[:70]}...")

        workflow["5"]["inputs"]["text"] = prompt
        workflow["8"]["inputs"]["seed"] = random.randint(0, 2**32 - 1)

        prompt_id = queue_prompt(workflow)
        if prompt_id:
            print(f"    Queued: {prompt_id}")
            queued += 1

        time.sleep(0.3)

    print(f"\n═══════════════════════════════════════════════════════════")
    print(f"  DONE! Queued {queued} prompts ({queued * BATCH_SIZE} images)")
    print(f"  Output: ComfyUI/output/woman_fullbody/")
    print("═══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
