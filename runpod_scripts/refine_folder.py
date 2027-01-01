#!/usr/bin/env python3
"""
Batch img2img refinement for ComfyUI
Takes a folder of images, refines each at low denoise, saves to _refined folder

Usage:
    python refine_folder.py nova_insta
    # Creates nova_insta_refined/ with polished versions
"""

import json
import urllib.request
import os
import sys
import time
import base64

COMFY_URL = "http://127.0.0.1:18188"

DENOISE = 0.3  # Low = keep composition, just polish
STEPS = 25
CFG = 7.0

POSITIVE = "ultra realistic, detailed skin texture, natural lighting, high quality photo, 8k"
NEGATIVE = "blurry, smooth skin, airbrushed, plastic, cartoon, drawing, painting, cgi"


def upload_image(image_path):
    """Upload image to ComfyUI and return filename"""
    with open(image_path, 'rb') as f:
        image_data = f.read()

    # Multipart form data
    boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
    filename = os.path.basename(image_path)

    body = (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f'Content-Type: image/png\r\n\r\n'
    ).encode('utf-8') + image_data + f'\r\n--{boundary}--\r\n'.encode('utf-8')

    req = urllib.request.Request(
        f"{COMFY_URL}/upload/image",
        data=body,
        headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}
    )

    try:
        response = urllib.request.urlopen(req)
        result = json.loads(response.read())
        return result.get('name')
    except Exception as e:
        print(f"Upload error: {e}")
        return None


def queue_refine(image_name, output_prefix):
    """Queue img2img refinement"""
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "juggernautXL_v9.safetensors"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "sdxl_vae.safetensors"}},
        "3": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "4": {"class_type": "VAEEncode", "inputs": {"pixels": ["3", 0], "vae": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": POSITIVE}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": NEGATIVE}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0],
            "positive": ["5", 0],
            "negative": ["6", 0],
            "latent_image": ["4", 0],
            "seed": 0,
            "control_after_generate": "randomize",
            "steps": STEPS,
            "cfg": CFG,
            "sampler_name": "dpmpp_2m_sde",
            "scheduler": "karras",
            "denoise": DENOISE
        }},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["2", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": output_prefix}}
    }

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
        print(f"Queue error: {e}")
        return None


def main():
    if len(sys.argv) < 2:
        print("Usage: python refine_folder.py <folder_name>")
        print("Example: python refine_folder.py nova_insta")
        sys.exit(1)

    folder = sys.argv[1]
    input_dir = f"/workspace/runpod-slim/ComfyUI/output/{folder}"
    output_prefix = f"{folder}_refined/img"

    if not os.path.exists(input_dir):
        print(f"Folder not found: {input_dir}")
        sys.exit(1)

    images = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    print("═══════════════════════════════════════════════════════════")
    print(f"  BATCH REFINER")
    print(f"  Input: {folder}/ ({len(images)} images)")
    print(f"  Output: {folder}_refined/")
    print(f"  Denoise: {DENOISE}")
    print("═══════════════════════════════════════════════════════════")

    queued = 0
    for i, img in enumerate(images):
        img_path = os.path.join(input_dir, img)
        print(f"\n[{i+1}/{len(images)}] {img}")

        # Upload
        uploaded_name = upload_image(img_path)
        if not uploaded_name:
            print("    Failed to upload")
            continue

        # Queue refinement
        prompt_id = queue_refine(uploaded_name, output_prefix)
        if prompt_id:
            print(f"    Queued: {prompt_id}")
            queued += 1

        time.sleep(0.3)

    print(f"\n═══════════════════════════════════════════════════════════")
    print(f"  DONE! Queued {queued} images for refinement")
    print(f"  Output: /workspace/runpod-slim/ComfyUI/output/{folder}_refined/")
    print("═══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
