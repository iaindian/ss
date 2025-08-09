#!/usr/bin/env python3
"""
Module: comfyui_inference.py

Executes a ComfyUI workflow via HTTP API in fire-and-forget mode, injecting prompts,
images, and parameters based on a provided request_id. Outputs are uploaded to DigitalOcean
Spaces under a folder named after the request_id. Includes a __main__ block for local testing.
"""
import os
import time
import json
import logging
from pathlib import Path
from urllib.parse import urlparse, unquote
import mimetypes
import hashlib
import requests
from PIL import Image
from io import BytesIO
import boto3
from botocore.client import Config
from dotenv import load_dotenv

load_dotenv()


# Configuration (via environment variables)
COMFYUI_HOST    = os.getenv("COMFYUI_HOST", "http://127.0.0.1:8188")
WORKFLOW_JSON   = os.getenv("WORKFLOW_JSON", "wf-api/ss-v1-api.json")
SPACES_KEY      = os.getenv("DO_SPACES_KEY")
SPACES_SECRET   = os.getenv("DO_SPACES_SECRET")
SPACES_REGION   = os.getenv("DO_SPACES_REGION", "ams3")
SPACES_ENDPOINT = os.getenv("DO_SPACES_ENDPOINT", f"https://{SPACES_REGION}.digitaloceanspaces.com")
SPACES_BUCKET   = os.getenv("DO_SPACES_BUCKET")
CALLBACK_URL    = os.getenv("BACKEND_CALLBACK_URL")  # Optional
COMFYUI_TIMEOUT = float(os.getenv("COMFYUI_TIMEOUT", "300"))

# Workspace directories under project root
WS_BASE    = Path("ComfyUI")
INPUT_BASE = WS_BASE / "input"
OUTPUT_BASE = WS_BASE / "output"

# Setup S3 client for DigitalOcean Spaces
spaces_client = boto3.client(
    's3',
    region_name=SPACES_REGION,
    endpoint_url=SPACES_ENDPOINT,
    aws_access_key_id=SPACES_KEY,
    aws_secret_access_key=SPACES_SECRET,
    config=Config(signature_version='s3v4')
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)


def load_workflow(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def download_image_to_input(image_url: str, input_dir: Path) -> str:
    response = requests.get(image_url)
    response.raise_for_status()
    parsed = urlparse(image_url)
    raw = Path(parsed.path).name or "downloaded_image"
    clean = unquote(raw)
    ct = response.headers.get("Content-Type", "")
    ext = mimetypes.guess_extension(ct.split(";")[0].strip()) or ""
    if not clean.lower().endswith(ext):
        clean += ext
    stamp = int(time.time())
    url_hash = hashlib.md5(image_url.encode()).hexdigest()[:8]
    name = f"{stamp}_{url_hash}_{clean}"
    input_dir.mkdir(parents=True, exist_ok=True)
    path = input_dir / name
    logging.info(f"file name is: {name}")
    Image.open(BytesIO(response.content)).save(path)
    return name


def upload_inputs_to_comfyui(image_names: list, input_dir: Path):
    url = f"{COMFYUI_HOST.rstrip('/')}/upload/image"
    for name in image_names:
        path = input_dir / name
        with open(path, 'rb') as f:
            files = {'image': (name, f, 'application/octet-stream')}
            data = {'type': 'input', 'overwrite': 'true'}
            resp = requests.post(url, files=files, data=data)
            resp.raise_for_status()
            logging.info(f"Uploaded input image {name}")


def inject_workflow(template: dict, blob: dict, image_names: list) -> dict:
    wf = json.loads(json.dumps(template))  # deep copy
    img_idx = 0
    for node_id, node in wf.items():
        inputs = node.setdefault('inputs', {})
        ctype = node.get('class_type', '')
        if node_id == "999":
            logging.info(f"using positive prompt: {blob['positive']}")
            inputs['wildcard_text'] = blob['positive']

        if ctype == 'LoadImage' and img_idx < len(image_names):
            inputs['image'] = image_names[img_idx]
            img_idx += 1
    return wf


def queue_and_wait(workflow: dict, output_node: str) -> list:
    response = requests.post(
        f"{COMFYUI_HOST.rstrip('/')}/prompt",
        json={'prompt': workflow, 'outputs': [output_node]}
    )
    response.raise_for_status()
    pid = response.json().get('prompt_id') or response.json().get('id')
    logging.info(f"Queued workflow, prompt_id={pid}")

    url = f"{COMFYUI_HOST.rstrip('/')}/history/{pid}"
    deadline = time.time() + COMFYUI_TIMEOUT
    while time.time() < deadline:
        resp = requests.get(url)
        resp.raise_for_status()
        outputs = resp.json().get(str(pid), {}).get('outputs', {})
        imgs = [img for node in outputs.values() for img in node.get('images', [])]
        if imgs:
            logging.info(f"Received {len(imgs)} output images")
            return imgs
        time.sleep(1)
    raise RuntimeError(f"Timeout after {COMFYUI_TIMEOUT}s")


def download_and_upload_outputs(images_info: list, output_dir: Path, request_id: str, username: str, prompt_idx: int) -> list:
    """
    Download output images from ComfyUI and upload to Spaces.
    Filenames formatted as <username/request_id>-p<prompt_idx>-i<image_idx>.<ext>
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    urls = []
    for img_idx, img in enumerate(images_info):
        ext = Path(img['filename']).suffix or '.png'
        base = username if username else request_id
        unique_name = f"{base}-p{prompt_idx:02d}-i{img_idx:02d}{ext}"
        params = {
            'filename': img['filename'],
            'subfolder': img.get('subfolder', ''),
            'type': img.get('type', 'output')
        }
        r = requests.get(f"{COMFYUI_HOST.rstrip('/')}/view", params=params)
        r.raise_for_status()
        path = output_dir / unique_name
        path.write_bytes(r.content)
        key = f"{request_id}/{unique_name}"
        spaces_client.upload_file(
            Filename=str(path),
            Bucket=SPACES_BUCKET,
            Key=key,
            ExtraArgs={
                'ACL': 'public-read',
                'ContentType': mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            }
        )
        public_url = f"{SPACES_ENDPOINT}/{SPACES_BUCKET}/{key}"
        urls.append(public_url)
        logging.info(f"Uploaded {unique_name} to Spaces at {public_url}")
    # Note: callback moved to run_inference only
    return urls


def run_inference(request_id: str, blob: dict) -> list:
    """
    Handles single 'positive' or list 'positives' in blob.
    Iterates through prompts, using original inject_workflow logic, and names outputs to avoid collisions.
    """
    # Determine prompts list
    prompts = blob.get('positives') or ([blob['positive']] if 'positive' in blob else [])
    all_urls = []
    input_dir = INPUT_BASE / request_id
    output_dir = OUTPUT_BASE / request_id
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare input images once
    image_names = []
    if blob.get('image_url'):
        image_names.append(download_image_to_input(blob['image_url'], input_dir))
    else:
        image_names = sorted(p.name for p in input_dir.iterdir() if p.is_file())
    upload_inputs_to_comfyui(image_names, input_dir)

    # Process each prompt
    for p_idx, prompt in enumerate(prompts):
        # set the positive prompt for this iteration
        blob['positive'] = prompt
        # use original inject_workflow
        template = load_workflow(WORKFLOW_JSON)
        workflow = inject_workflow(template, blob, image_names)
        outputs_info = queue_and_wait(workflow, blob.get('output_node', '1191'))
        # download and upload with prompt index
        urls = download_and_upload_outputs(outputs_info, output_dir, request_id, blob.get('username'), prompt_idx=p_idx)
        all_urls.extend(urls)

    # single callback with all URLs
    
    if CALLBACK_URL:
        requests.post(
            CALLBACK_URL,
            json={'request_id': request_id, 'status': 'COMPLETED', 'urls': all_urls}
        )
    return all_urls


if __name__ == "__main__":
    # Local test
    test_id = "localtest123"
    sample_blob = {
        "positives": [
  "A stunning 36-year-old woman with a full, curvy figure and a round, prominent ass steps onto a white luxury yacht under midday sun, wearing a form-fitting neon green one-piece swimsuit that hugs her hips and accentuates her curves, oversized sunglasses, champagne flute in hand, ocean glinting behind her, photorealistic, vibrant colors",
  "A stunning 36-year-old woman with a full, curvy figure and a round, prominent ass leans over the yacht’s sunken pool edge, her neon green one-piece straps slipping off her shoulders to reveal a hint of side-boob, water droplets tracing the curves of her hips and ass, a playful wink at the camera, crew in the background adjusting the sail, warm golden light, ultra-detailed skin textures",
  "A stunning 36-year-old woman with a full, curvy figure and a round, prominent ass sits on a high barstool at the yacht’s deck bar, her neon green one-piece partially unzipped at the side, revealing her bikini bottom under a sheer silk sarong tied low on her hips, one hand stirring a colorful cocktail, the other brushing hair from her face, sunset sky reflecting on the water, cinematic evening glow, photorealistic",
  "A stunning 36-year-old woman with a full, curvy figure and a round, prominent ass dances under twinkling string lights on the yacht’s aft deck, her sheer silk sarong untied and falling away to reveal her high-cut bikini bottom, she sways her hips seductively with hands in the air, fellow guests cheering around her, DJ booth with neon accents, rich contrast, hyper-detailed",
  "A stunning 36-year-old woman with a full, curvy figure and a round, prominent ass stands on the moonlit bow of the yacht, stripping off her one-piece to reveal a matching neon green bikini, her curves illuminated by soft uplighting, her body glistening with sweat and sea spray, playful grin as she holds the top above her head, vast starry sky and calm sea as a backdrop, photorealistic, sexy high-resolution detail"
],
        "image_url": "https://ss-source.ams3.cdn.digitaloceanspaces.com/s1.png",
        "output_node": "1191",
        "username":"test"
    }
    urls = run_inference(test_id, sample_blob)
    print(f"Generated {len(urls)} images:")
    for u in urls:
        print("  ", u)
    print("Local output dir:", OUTPUT_BASE / test_id)
