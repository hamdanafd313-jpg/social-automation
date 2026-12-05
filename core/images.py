"""Image generation using Pollinations.ai (primary) and Hugging Face (fallback) with prompt-hash caching."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_IMAGE_DIR = Path("state/cache/images")
POLLINATIONS_URL = "https://image.pollinations.ai/prompt/{prompt}"
HF_MODEL_URL = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
NO_REAL_FACES_SUFFIX = ", abstract or stylized digital illustration, no real people, no celebrity likeness"


class ImageGenerationError(RuntimeError):
    """Raised when all image generation providers fail."""


def prompt_hash(prompt: str, width: int = 1080, height: int = 1920) -> str:
    """Return a deterministic short SHA-256 hash for a prompt and dimensions."""
    key = f"{prompt.strip()}|{width}x{height}".encode("utf-8")
    return hashlib.sha256(key).hexdigest()[:16]


def sanitize_prompt(prompt: str) -> str:
    """Append safety guidance to avoid generating real people's faces or likenesses."""
    cleaned = prompt.strip()
    if "no real people" not in cleaned.lower():
        cleaned = f"{cleaned}{NO_REAL_FACES_SUFFIX}"
    return cleaned


def _validate_and_save_png(raw_bytes: bytes, output_path: Path) -> Path:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(output_path, format="PNG")
    return output_path


def _fetch_pollinations(prompt: str, width: int, height: int) -> bytes:
    encoded = quote(prompt, safe="")
    url = POLLINATIONS_URL.format(prompt=encoded)
    resp = requests.get(
        url,
        params={"width": width, "height": height, "nologo": "true"},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.content


def _fetch_huggingface(prompt: str) -> bytes:
    headers: dict[str, str] = {}
    hf_token = os.getenv("HF_TOKEN", "")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    resp = requests.post(
        HF_MODEL_URL,
        headers=headers,
        json={"inputs": prompt},
        timeout=90,
    )
    resp.raise_for_status()
    return resp.content


def _generate_local_fallback(
    prompt: str,
    output_path: Path,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Generate a deterministic, stylish abstract gradient PNG when remote APIs fail."""
    from PIL import ImageDraw

    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    c1 = (20 + digest[0] % 60, 25 + digest[1] % 60, 55 + digest[2] % 80)
    c2 = (15 + digest[3] % 50, 45 + digest[4] % 70, 80 + digest[5] % 100)

    img = Image.new("RGB", (width, height), c1)
    draw = ImageDraw.Draw(img)
    for y in range(0, height, 4):
        ratio = y / max(1, height - 1)
        r = int(c1[0] * (1 - ratio) + c2[0] * ratio)
        g = int(c1[1] * (1 - ratio) + c2[1] * ratio)
        b = int(c1[2] * (1 - ratio) + c2[2] * ratio)
        draw.rectangle([(0, y), (width, min(height, y + 4))], fill=(r, g, b))

    # Subtle abstract geometric accents seeded by prompt hash
    for i in range(4):
        cx = int((digest[6 + i] / 255.0) * width)
        cy = int((digest[10 + i] / 255.0) * height)
        rad = 120 + (digest[14 + i] % 180)
        accent = (
            min(255, c2[0] + 45),
            min(255, c2[1] + 55),
            min(255, c2[2] + 65),
        )
        draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], outline=accent, width=4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return output_path


def generate_image(
    prompt: str,
    *,
    cache_dir: str | Path = DEFAULT_IMAGE_DIR,
    width: int = 1080,
    height: int = 1920,
    max_retries: int = 3,
    backoff_base: float = 2.0,
) -> Path:
    """Generate or return a cached PNG image for `prompt`."""
    safe_prompt = sanitize_prompt(prompt)
    out_path = Path(cache_dir) / f"{prompt_hash(safe_prompt, width, height)}.png"
    if out_path.exists():
        logger.debug("Image cache hit: %s", out_path)
        return out_path

    providers = [
        ("pollinations", lambda: _fetch_pollinations(safe_prompt, width, height)),
        ("huggingface", lambda: _fetch_huggingface(safe_prompt)),
    ]

    errors: list[str] = []
    for idx, (name, fetcher) in enumerate(providers):
        for attempt in range(max_retries):
            try:
                raw_bytes = fetcher()
                return _validate_and_save_png(raw_bytes, out_path)
            except (requests.RequestException, OSError, ValueError) as exc:
                errors.append(f"{name}[{attempt + 1}]: {exc}")
                if attempt < max_retries - 1:
                    time.sleep(backoff_base ** attempt)
        if idx < len(providers) - 1:
            logger.warning("Image provider %s failed; falling back to Hugging Face.", name)

    logger.warning(
        "Remote image providers failed (%s); falling back to local abstract background.",
        " | ".join(errors),
    )
    return _generate_local_fallback(safe_prompt, out_path, width=width, height=height)
