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
DEFAULT_MODEL = os.environ.get("NANO_BANANA_MODEL", "gemini-nano-banana-3")


SYSTEM_PROMPT = (
    "You edit images inside a print-production pipeline. Apply ONLY the change "
    "explicitly requested in the user's instruction. Everything else must stay "
    "faithful to the supplied image: same layout, same typography and wording, "
    "same colours, textures, lighting, shadows, objects, crop and resolution. "
    "Do not restyle, redraw, upscale, sharpen or re-render the image. Do not add "
    "or remove any element that was not requested. If a mask is supplied, modify "
    "ONLY the white area; pixels in the black area must remain identical. Keep "
    "text sharp, legible and unchanged except where the request asks for it. "
    "The result is printed as-is, so avoid artefacts, halos and invented details."
)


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
               mask: Image.Image | None = None, timeout: int = 300) -> Image.Image:
    """Send *img* + *prompt* to nano banana, return the edited image."""
    key = api_key()
    if not key:
        raise NanoError("cheia NANO_BANANA_API_KEY lipsește (env sau data/.nano_key)")

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    parts: list[dict] = [{"text": prompt}]
    base = {"inlineData": {"mimeType": "image/png", "data": b64}}
    if mask is not None:
        # nano banana 3 hard mask: white (>127) = editable, black = locked
        mbuf = io.BytesIO()
        mask.convert("L").save(mbuf, format="PNG")
        mb64 = base64.b64encode(mbuf.getvalue()).decode("ascii")
        parts.append({**base, "imageMetadata": {"referenceType": "BASE_IMAGE"}})
        parts.append({"inlineData": {"mimeType": "image/png", "data": mb64},
                      "imageMetadata": {"referenceType": "MASK"}})
    else:
        parts.append(base)

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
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
            if part.get("thought"):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and str(inline.get("mimeType", inline.get("mime_type", ""))).startswith("image/"):
                raw = base64.b64decode(inline["data"])
                return Image.open(io.BytesIO(raw)).convert("RGB")
    raise NanoError("răspuns fără imagine: " + json.dumps(body)[:300])
