#!/usr/bin/env python3
"""
Curated Bulk Generator
Hand-picked prompts matching reference images
PornMaster + Nova LoRA + 4x Upscale
"""

import json
import urllib.request
import random
import time

COMFY_URL = "http://127.0.0.1:18188"

NEGATIVE = "airbrushed, plastic skin, smooth skin, cartoon, drawing, painting, cgi, blurry, watermark, text, logo, oversaturated, overexposed"

# ═══════════════════════════════════════════════════════════════════
# CURATED PROMPTS - Based on reference images
# ═══════════════════════════════════════════════════════════════════
PROMPTS = [
    # Mirror selfies - full body
    "sks_nova, woman, white cutout crop top, white ruched mini skirt, platform heels, belly button piercing, full body mirror selfie, standing pose, bedroom with plants, arched mirror, natural lighting, long black hair straight, gold necklace, phone in hand",
    "sks_nova, woman, black halter cutout crop top, black mini skirt, full body mirror selfie, pink phone case, black handbag on shoulder, belly button piercing, long black straight hair, bedroom mirror, standing pose",
    "sks_nova, woman, yellow strappy cutout top, yellow skirt, blonde highlights, ponytail, mirror selfie, pink sparkly phone case, bathroom, medium shot, belly button piercing",

    # Close ups / selfies
    "sks_nova, woman, close up selfie, dark hair center part, natural minimal makeup, small hoop earrings, soft lighting, looking at camera, slight pout, candid",
    "sks_nova, woman, black halter top, close up portrait, long dark straight hair, small nose ring, minimal makeup, light grey background, looking slightly away, natural lighting",
    "sks_nova, woman, gold chunky choker necklace with fringe, black top, close up selfie, long dark hair, natural daylight, warm tones, looking at camera",

    # Casual / cozy
    "sks_nova, woman, silver white hair, black top, holding grey cat, laying down, soft lighting, bedroom, close up face, relaxed pose, natural makeup",
    "sks_nova, woman, black strapless dress, sitting on bed, short brown hair, looking down, soft moody lighting, candid pose, hand touching head",

    # Outdoor / vacation
    "sks_nova, woman, bikini, back to camera, walking toward ocean, beach cave framing, full body silhouette, dramatic rocks, sunny day, long dark hair",
    "sks_nova, woman, green floral print sundress, beach background, golden hour, smiling looking down, brown hair, tourists in background, candid vacation photo",
    "sks_nova, woman, black fitted dress, outdoor field, mountains in background, holding wine glass, hand touching hair, full body, golden hour lighting, elegant pose",
    "sks_nova, woman, pink wrap mini dress, long sleeves, outdoor by pool, full body, gold chunky necklace, strappy heels, hands touching hair, long dark hair, sunny day",

    # Extra variety
    "sks_nova, woman, white bodycon dress, full body mirror selfie, minimalist bedroom, afternoon sun, long black hair, simple gold jewelry",
    "sks_nova, woman, cropped sweater, high waisted jeans, sitting on couch, cozy vibes, natural lighting, casual pose, looking at phone",
    "sks_nova, woman, sports bra, yoga pants, gym selfie, mirror, athletic, ponytail, natural no makeup look",
    "sks_nova, woman, silk pajama set, morning light, bedroom, sitting on bed, coffee cup, lazy morning vibes",
    "sks_nova, woman, bikini top, denim shorts, rooftop, city background, sunset, summer vibes, candid",
    "sks_nova, woman, oversized band tee, no pants visible, bedroom mirror selfie, messy hair, lazy day vibes",
    "sks_nova, woman, tennis skirt, fitted polo, sporty aesthetic, outdoor, sunny day, ponytail",
    "sks_nova, woman, floral sundress, cafe outdoor seating, golden hour, iced coffee, candid street style",
]

QUALITY = ", ultra realistic, natural skin texture, visible pores, film grain, candid photo, professional photography, 8k uhd, soft natural lighting"

# ═══════════════════════════════════════════════════════════════════

BATCH_SIZE = 1
STEPS = 50
CFG = 7
WIDTH = 864
HEIGHT = 1152
LORA_STRENGTH = 0.75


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
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "pornmaster.safetensors"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "sdxl_vae.safetensors"}},
        "3": {"class_type": "LoraLoader", "inputs": {
            "model": ["1", 0], "clip": ["1", 1],
            "lora_name": "sks_nova_lora_v1.safetensors",
            "strength_model": LORA_STRENGTH, "strength_clip": LORA_STRENGTH
        }},
        "4": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x-UltraSharp.pth"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": NEGATIVE}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": "placeholder"}},
        "11": {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": BATCH_SIZE}},
        "12": {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "positive": ["10", 0], "negative": ["5", 0], "latent_image": ["11", 0],
            "seed": 0, "control_after_generate": "randomize",
            "steps": STEPS, "cfg": CFG, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 1
        }},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["2", 0]}},
        "14": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["4", 0], "image": ["13", 0]}},
        "15": {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": "nova_curated/img"}}
    }

    print("═══════════════════════════════════════════════════════════")
    print(f"  CURATED BULK GENERATOR")
    print(f"  {len(PROMPTS)} prompts, {BATCH_SIZE} per prompt = {len(PROMPTS) * BATCH_SIZE} images")
    print("═══════════════════════════════════════════════════════════")

    queued = 0
    for i, prompt in enumerate(PROMPTS):
        full_prompt = prompt + QUALITY
        print(f"\n[{i+1}/{len(PROMPTS)}] {prompt[:55]}...")

        workflow["10"]["inputs"]["text"] = full_prompt
        workflow["12"]["inputs"]["seed"] = random.randint(0, 2**32 - 1)

        prompt_id = queue_prompt(workflow)
        if prompt_id:
            print(f"    Queued: {prompt_id}")
            queued += 1

        time.sleep(0.3)

    print(f"\n═══════════════════════════════════════════════════════════")
    print(f"  DONE! Queued {queued} prompts ({queued * BATCH_SIZE} images)")
    print(f"  Output: ComfyUI/output/nova_curated/")
    print("═══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
