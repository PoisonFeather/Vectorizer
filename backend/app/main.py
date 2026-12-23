"""Vectorizer — raster -> vector web service.

POST /api/vectorize  (multipart: file, mode=color|bw, preset=logo|illustration|detailed|photo)
GET  /api/health
GET  /api/jobs/{id}
GET  /files/{id}/{name}
"""
from __future__ import annotations

import io
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .pipeline import MODES, PRESETS, VectorizeError, vectorize

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend"
DATA = Path(os.environ.get("VECTORIZER_DATA", str(ROOT / "data")))
JOBS = DATA / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD = 40 * 1024 * 1024
ALLOWED_SUFFIX = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

app = FastAPI(title="Vectorizer", version="0.1.0")


def _job_urls(job_id: str) -> dict:
    base = f"/files/{job_id}"
    return {
        "original": f"{base}/original.png",
        "svg": f"{base}/out.svg",
        "pdf": f"{base}/out.pdf",
        "eps": f"{base}/out.eps",
        "cmyk": f"{base}/out_cmyk.pdf",
    }


@app.get("/api/health")
def health():
    from . import nano
    return {"status": "ok", "service": "vectorizer", "nano_key": nano.has_key()}


@app.post("/api/vectorize")
async def api_vectorize(
    file: UploadFile = File(...),
    mode: str = Form("color"),
    preset: str = Form("detailed"),
    simplify: float = Form(0),
    max_colors: int = Form(0),
    upscale: int = Form(2),
    sharpen: int = Form(1),
    multistep: int = Form(0),
    clean: int = Form(0),
    ocr: int = Form(0),
    ocr_font: str = Form("DejaVu Sans"),
    palette: int = Form(0),
    remove_bg: int = Form(0),
    palette_k: int = Form(16),
    text_clean: int = Form(0),
    job_id: str = Form(""),
):
    if mode not in MODES:
        raise HTTPException(400, f"mod necunoscut: {mode}")
    if mode == "color" and preset not in PRESETS:
        raise HTTPException(400, f"preset necunoscut: {preset}")
    if simplify < 0 or simplify > 5:
        raise HTTPException(400, "simplify trebuie între 0 și 5")
    if max_colors != 0 and not (2 <= max_colors <= 256):
        raise HTTPException(400, "max_colors trebuie 0 (auto) sau între 2 și 256")
    if upscale not in (0, 1, 2, 3, 4):
        raise HTTPException(400, "upscale trebuie 0, 2, 3 sau 4")
    if sharpen not in (0, 1):
        raise HTTPException(400, "sharpen trebuie 0 sau 1")
    if multistep not in (0, 1):
        raise HTTPException(400, "multistep trebuie 0 sau 1")
    if clean not in (0, 1):
        raise HTTPException(400, "clean trebuie 0 sau 1")
    if ocr not in (0, 1):
        raise HTTPException(400, "ocr trebuie 0 sau 1")
    if palette != 0 and palette != -1 and not (2 <= palette <= 32):
        raise HTTPException(400, "palette trebuie 0 (off), -1 (auto) sau 2..32")
    if remove_bg not in (0, 1):
        raise HTTPException(400, "remove_bg trebuie 0 sau 1")
    if not (2 <= palette_k <= 64):
        raise HTTPException(400, "palette_k trebuie între 2 și 64")
    if text_clean not in (0, 1):
        raise HTTPException(400, "text_clean trebuie 0 sau 1")

    raw = await file.read()
    if not raw:
        raise HTTPException(400, "fișier gol")
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "fișier prea mare (limită 40 MB)")

    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "fișierul nu este o imagine validă")

    if not (len(job_id) == 12 and all(c in "0123456789abcdef" for c in job_id)):
        job_id = uuid.uuid4().hex[:12]
    out_dir = JOBS / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save a PNG copy of the upload (flattened RGB) for both tracing and preview.
    original_png = out_dir / "original.png"
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img.convert("RGBA").save(original_png)
    else:
        img.convert("RGB").save(original_png)

    try:
        stats = vectorize(
            original_png, out_dir, mode=mode,
            preset=preset if mode == "color" else "logo",
            simplify=simplify if mode == "color" else None,
            max_colors=max_colors if mode == "color" else None,
            scale=2.0 if upscale == 1 else (float(upscale) if upscale else 1.0),
            clean=bool(clean),
            ocr=bool(ocr),
            ocr_font=ocr_font,
            palette=palette,
            remove_bg=bool(remove_bg),
            palette_k=palette_k,
            text_clean=bool(text_clean),
            sharpen=bool(sharpen),
            multistep=bool(multistep),
        )
    except VectorizeError as exc:
        raise HTTPException(500, f"vectorizarea a eșuat: {exc}")

    meta = {
        "id": job_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": file.filename or "",
        "mode": mode,
        "preset": preset if mode == "color" else None,
        "simplify": simplify if mode == "color" else None,
        "max_colors": max_colors if mode == "color" else None,
        "upscale": upscale,
        "sharpen": bool(sharpen),
        "multistep": bool(multistep),
        "clean": bool(clean),
        "ocr": bool(ocr),
        "ocr_font": ocr_font if ocr else None,
        "palette": palette if palette else None,
        "remove_bg": bool(remove_bg),
        "palette_k": palette_k if palette else None,
        "text_clean": bool(text_clean),
        "stats": stats,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    return {"id": job_id, "urls": _job_urls(job_id), "stats": stats, "mode": mode,
            "preset": meta["preset"], "simplify": meta["simplify"], "max_colors": meta["max_colors"],
            "upscale": meta["upscale"], "sharpen": meta["sharpen"], "multistep": meta["multistep"], "clean": meta["clean"], "ocr": meta["ocr"],
            "ocr_font": meta["ocr_font"], "palette": meta["palette"], "remove_bg": meta["remove_bg"], "palette_k": meta["palette_k"], "text_clean": meta["text_clean"]}


@app.get("/api/settings")
def api_settings():
    from . import nano
    return {"nano_key": nano.has_key()}


@app.post("/api/settings/nano_key")
def api_set_nano_key(key: str = Form("")):
    """Salvează (sau șterge, cu câmp gol) cheia nano banana în data/.nano_key."""
    from . import nano
    p = nano._data_dir() / ".nano_key"
    if not key.strip():
        if p.exists():
            p.unlink()
        return {"nano_key": False}
    p.write_text(key.strip(), encoding="utf-8")
    try:
        p.chmod(0o600)
    except OSError:
        pass
    return {"nano_key": True}


@app.post("/api/jobs/{job_id}/edit")
async def api_edit(job_id: str, prompt: str = Form(...), mask: UploadFile | None = File(None)):
    """Edit a job's image with nano banana. The edited image becomes a new job
    (preview only — export/vectorize is a separate, explicit step)."""
    from . import nano

    orig = JOBS / job_id / "original.png"
    if not orig.exists():
        raise HTTPException(404, "job inexistent")
    if not prompt.strip():
        raise HTTPException(400, "prompt gol")
    base_img = Image.open(orig).convert("RGB")
    mk = None
    if mask is not None:
        raw = await mask.read()
        if raw:
            try:
                mk = Image.open(io.BytesIO(raw)).convert("L")
                if mk.size != base_img.size:
                    mk = mk.resize(base_img.size)
            except Exception:
                raise HTTPException(400, "masca nu e o imagine validă")
    try:
        edited = nano.edit_image(base_img, prompt, mask=mk)
    except nano.NanoError as exc:
        raise HTTPException(502, f"nano banana: {exc}")

    new_id = uuid.uuid4().hex[:12]
    out_dir = JOBS / new_id
    out_dir.mkdir(parents=True, exist_ok=True)
    edited.save(out_dir / "original.png")
    meta = {
        "id": new_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": job_id + " (editat)",
        "edited_from": job_id,
        "prompt": prompt,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"id": new_id, "original": f"/files/{new_id}/original.png",
            "edited_from": job_id, "prompt": prompt}


@app.post("/api/jobs/{job_id}/export")
def api_export(job_id: str, mode: str = Form("color"), preset: str = Form("detailed"),
               simplify: float = Form(0), max_colors: int = Form(0),
               upscale: int = Form(2), clean: int = Form(1), palette: int = Form(-1),
               remove_bg: int = Form(0), palette_k: int = Form(48),
               text_clean: int = Form(0), sharpen: int = Form(1), multistep: int = Form(0)):
    """Vectorize the image of an existing job (e.g. after a nano banana edit)."""
    orig = JOBS / job_id / "original.png"
    if not orig.exists():
        raise HTTPException(404, "job inexistent")
    if mode not in MODES:
        raise HTTPException(400, f"mod necunoscut: {mode}")
    try:
        stats = vectorize(
            orig, JOBS / job_id, mode=mode,
            preset=preset if mode == "color" else "logo",
            simplify=simplify if mode == "color" else None,
            max_colors=max_colors if mode == "color" else None,
            scale=2.0 if upscale == 1 else (float(upscale) if upscale else 1.0),
            clean=bool(clean),
            palette=palette,
            remove_bg=bool(remove_bg),
            palette_k=palette_k,
            text_clean=bool(text_clean),
            sharpen=bool(sharpen),
            multistep=bool(multistep),
        )
    except VectorizeError as exc:
        raise HTTPException(500, f"vectorizarea a eșuat: {exc}")

    mp = JOBS / job_id / "meta.json"
    meta = {}
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except ValueError:
            meta = {}
    meta.update({"mode": mode, "preset": preset if mode == "color" else None,
                 "simplify": simplify, "max_colors": max_colors, "upscale": upscale,
                 "clean": bool(clean), "palette": palette, "remove_bg": bool(remove_bg),
                 "palette_k": palette_k, "text_clean": bool(text_clean),
                 "sharpen": bool(sharpen), "multistep": bool(multistep),
                 "stats": stats})
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"id": job_id, "urls": _job_urls(job_id), "stats": stats,
            "simplify": simplify, "max_colors": max_colors, "upscale": upscale,
            "sharpen": bool(sharpen), "clean": bool(clean), "palette": palette,
            "remove_bg": bool(remove_bg), "text_clean": bool(text_clean),
            "palette_k": palette_k, "multistep": bool(multistep)}


@app.get("/api/jobs")
def api_jobs(limit: int = 24):
    """Recent conversions (newest first) — for the history gallery."""
    dirs = [d for d in JOBS.iterdir() if d.is_dir()]
    dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    items = []
    for d in dirs[: max(1, min(limit, 100))]:
        mp = d / "meta.json"
        if not mp.exists():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta["urls"] = _job_urls(d.name)
        items.append(meta)
    return items


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    meta_path = JOBS / job_id / "meta.json"
    if not meta_path.exists():
        raise HTTPException(404, "job inexistent")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["urls"] = _job_urls(job_id)
    return meta


@app.get("/files/{job_id}/{name}")
def files(job_id: str, name: str):
    if name != Path(name).name or job_id != Path(job_id).name:
        raise HTTPException(400, "nume invalid")
    path = JOBS / job_id / name
    if not path.is_file():
        raise HTTPException(404, "fișier inexistent")
    media = {
        ".svg": "image/svg+xml",
        ".pdf": "application/pdf",
        ".eps": "application/postscript",
        ".png": "image/png",
        ".jpg": "image/jpeg",
    }.get(path.suffix.lower(), "application/octet-stream")
    if media in ("image/svg+xml", "image/png", "image/jpeg"):
        return FileResponse(path, media_type=media)  # inline (preview)
    return FileResponse(path, media_type=media, filename=name)  # download


app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="static")
