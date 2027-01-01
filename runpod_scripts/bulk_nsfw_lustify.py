#!/usr/bin/env python3
"""
Bulk NSFW Content Generator for Heretic/ComfyUI
Fire-and-forget: queues 20 prompts x 4 images = 80 total

Usage:
    python bulk_nsfw.py

Requires: ComfyUI running locally at 127.0.0.1:8188
Output: ComfyUI/output/nova_nsfw_lustify/
"""

import json
import urllib.request
import random
import time

COMFY_URL = "http://127.0.0.1:18188"

# ═══════════════════════════════════════════════════════════════════
# PROMPT TEMPLATES - NSFW Shy Asian Girl
# ═══════════════════════════════════════════════════════════════════

TRIGGER = "sks_nova, shy asian woman"
QUALITY = "matte skin, natural skin texture, subsurface scattering, visible pores, 8k uhd, dslr, soft lighting, high quality, professional photography"

NEGATIVE = "ugly, deformed, noisy, blurry, distorted, disfigured, bad anatomy, bad proportions, duplicate, cropped, lowres, jpeg artifacts, watermark, text, logo, cartoon, 3d render, anime, drawing, painting, illustration, cgi, doll, plastic skin"

# ═══════════════════════════════════════════════════════════════════
# NSFW PROMPT VARIATIONS
# ═══════════════════════════════════════════════════════════════════

SCENES = [
    # Explicit from comfyweb
    "topless, hands covering breasts, artistic nude, soft studio lighting, elegant pose, fine art",
    "nude, lying on bed, silk sheets, soft morning light, intimate boudoir, tasteful angles",
    "lingerie, on all fours on bed, looking back at camera, dim bedroom lighting, seductive",
    "nude, standing in shower, water running down body, steam, wet hair, sensual",
    "topless, denim jeans only, hands in hair, confident pose, studio lighting",
    "lace bodysuit, sheer fabric, lying on silk sheets, bedroom, soft warm lighting, sensual",
    "unbuttoned white shirt, nothing underneath, sitting on kitchen counter, morning light, messy hair, teasing",
    "tight dress, deep neckline, bent forward slightly, club lighting, flirty expression",
    "wet white t-shirt, denim shorts, water dripping, provocative",
    "lingerie and open robe, standing in doorway, inviting pose, soft backlight, intimate",
    "off shoulder top falling down, looking back over shoulder, bed, intimate morning, teasing",
    "bikini, lying on stomach, looking at camera, beach towel, sun kissed, flirty smile",
    "sheer dress, silhouette lighting, backlit, standing in doorway, artistic full body",
    "lingerie set, sitting on bed edge, legs together, soft bedroom light, intimate full body shot",
    "knit cardigan open, lace bralette underneath, cozy bed, warm fairy lights, soft intimate mood",
    "mesh top, high waisted jeans, choker necklace, wild hair, euphoric",
    "silk robe, lace trim, morning light through curtains, soft and intimate, boudoir",
    "micro mini skirt, crop top, bending over, playful, natural light",
    "tight leather dress, hands running through hair, red lighting, seductive",
    "bodycon dress hiking up, adjusting hem, mirror reflection, getting ready, candid sexy",
    # Explicit solo
    "nude, kneeling on bed, hands on thighs, soft backlight, intimate silhouette",
    "sheer lingerie, see through, lying on stomach, looking over shoulder, bedroom",
    "nude, back view, looking over shoulder, natural light, artistic full body",
    "lingerie set, spread legs sitting on chair, confident, dim lighting, boudoir",
    "nude, hands between legs, sitting on bed edge, intimate, soft lighting",
    "topless, wet from pool, dripping water, outdoor, sun kissed skin",
    "fully nude, legs spread wide, lying on back on bed, inviting expression, explicit full body",
    "nude, bent over bed, ass up, looking back seductively, bedroom lighting",
    "nude, touching herself, hand between legs, eyes closed, pleasure expression, intimate",
    "nude, legs open, sitting against headboard, exposed, bedroom, soft lighting",
    "nude, doggy position on bed, looking back",
    "nude, spreading legs with hands, lying on bed, inviting",
    "nude, arched back, hands on breasts, squeezing, pleasure expression, sensual",
    "nude, on knees, mouth open, tongue out, submissive expression, looking up",
    "nude, lying on side, leg raised, seductive smile, bedroom",
    "nude, squatting, spread position, view from front, confident expression",
    "nude, hands and knees, looking back over shoulder, explicit",
    "nude, riding position, straddling, hips forward, dominant expression",
    "nude, face down ass up, pillow under hips, submissive",
    "nude, standing bent forward, touching toes",
    "nude, flexible, athletic, explicit",
    # Realistic nude/partial selfies
    "nude mirror selfie, bedroom, natural pose",
    "topless mirror selfie, panties only, bedroom",
    "nude on bed, lying down, relaxed, natural light",
    "ass selfie in mirror, looking back, thong",
    "nude bent over slightly, mirror selfie, bathroom",
    "topless, pulling up shirt, teasing, bedroom mirror",
    "nude bathtub, wet skin, relaxed",
    "post-shower nude, towel dropped, wet hair, steamy mirror",
    "nude lying on stomach, looking at camera, bed",
    "topless in bed, messy sheets, morning light",
    "nude sitting on bed edge, natural pose",
    "bottomless, oversized shirt only, kitchen counter",
    "nude standing in doorway, silhouette, backlit",
    "topless in jeans, unbuttoned, bedroom",
    "nude kneeling on bed, soft lighting",
]

POSES = []  # Merged into SCENES

HAIR = [
    "long black hair, messy",
    "blonde highlights, wavy",
    "silver hair, straight",
    "dark hair in ponytail",
    "hair down, face framing",
    "messy bun, loose strands",
]

EXPRESSIONS = [
    "subtle seductive smile",
    "soft pout, half-lidded eyes",
    "innocent look, slight blush",
    "confident gaze",
    "playful expression, biting lip",
    "dreamy expression, relaxed",
]

DETAILS = [
    "belly button piercing, delicate necklace",
    "choker, subtle jewelry",
    "no jewelry, natural",
    "small earrings, bracelet",
]

# ═══════════════════════════════════════════════════════════════════
# GENERATION SETTINGS
# ═══════════════════════════════════════════════════════════════════

NUM_PROMPTS = 20
BATCH_SIZE = 4
STEPS = 35
CFG = 7.5
WIDTH = 864
HEIGHT = 1152
LORA_STRENGTH = 0.85

# ═══════════════════════════════════════════════════════════════════

def build_prompt():
    parts = [
        TRIGGER,
        random.choice(SCENES),
        random.choice(HAIR),
        random.choice(EXPRESSIONS),
        random.choice(DETAILS),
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
    # API workflow format
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "lustify_v2.safetensors"}},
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
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "nova_nsfw_lustify/batch"}}
    }

    print("═══════════════════════════════════════════════════════════")
    print(f"  NSFW BULK GENERATOR")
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
    print(f"  Output: ComfyUI/output/nova_nsfw_lustify/")
    print("═══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
