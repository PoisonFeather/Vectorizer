"""Nano Banana (Google Gemini image editing) — raw REST, stdlib only.

Cheia se ia din env `NANO_BANANA_API_KEY` / `GEMINI_API_KEY`, sau din fișierul
`data/.nano_key` (nu se comite în git).
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = os.environ.get("NANO_BANANA_MODEL", "gemini-3-pro-image-preview")


class NanoError(RuntimeError):
    pass


def _data_dir() -> Path:
    root = os.environ.get("VECTORIZER_DATA")
    if root:
        return Path(root)
    return Path(__file__).resolve().parents[2] / "data"


def api_key() -> str:
    for name in ("NANO_BANANA_API_KEY", "GEMINI_API_KEY"):
        v = os.environ.get(name, "").strip()
        if v:
            return v
    p = _data_dir() / ".nano_key"
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return ""


def has_key() -> bool:
    return bool(api_key())


def edit_image(img: Image.Image, prompt: str, model: str | None = None,
               timeout: int = 240) -> Image.Image:
    """Send *img* + *prompt* to nano banana, return the edited image."""
    key = api_key()
    if not key:
        raise NanoError("cheia NANO_BANANA_API_KEY lipsește (env sau data/.nano_key)")

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/png", "data": b64}},
            ],
        }],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }
    model = model or DEFAULT_MODEL
    url = f"{API_BASE}/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")[:400]
        raise NanoError(f"HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise NanoError(f"rețeaua: {exc}") from exc

    for cand in body.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and str(inline.get("mimeType", inline.get("mime_type", ""))).startswith("image/"):
                raw = base64.b64decode(inline["data"])
                return Image.open(io.BytesIO(raw)).convert("RGB")
    raise NanoError("răspuns fără imagine: " + json.dumps(body)[:300])
