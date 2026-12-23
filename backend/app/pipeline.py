"""Raster -> vector pipeline.

Two tracing engines:
  * color -> vtracer (full-colour, layered areas)
  * bw    -> potrace (single-colour shapes, good for cutting/engraving)

The SVG is then exported to PDF (cairosvg) and EPS (ghostscript).
Everything runs as plain subprocess/library calls so the same code can be
used from the API, a CLI or a batch folder.
"""
from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import cairosvg
import vtracer
from PIL import Image, ImageFilter

# preset -> (color_precision, layer_difference, filter_speckle) for vtracer
PRESETS: dict[str, tuple[int, int, int]] = {
    "logo": (6, 16, 4),
    "illustration": (5, 24, 8),
    "detailed": (7, 8, 2),
    "photo": (8, 48, 16),
}

try:  # Pillow >= 9.1
    LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # pragma: no cover
    LANCZOS = Image.LANCZOS

MODES = ("color", "bw")


class VectorizeError(RuntimeError):
    pass


def _flatten(img: Image.Image) -> Image.Image:
    """Alpha -> white background, everything else -> RGB."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


def prepare(img: Image.Image, upscale: bool = True, scale: float = 1.0) -> Image.Image:
    """Flatten transparency, cap at 8 MP and (optionally) upscale.

    AI images are often 1024 px; tracing works better with a bit more room,
    and a 2x Lanczos upscale is cheap and gives smoother splines.
    ```scale``` is the explicit "upscale 2x" option — needed for small text
    (forms, documents) where thin strokes disappear at 1x.
    """
    img = _flatten(img)
    w, h = img.size
    if w * h > 8_000_000:  # keep memory bounded (vtracer uses ~250 MB at 6 MP)
        f = (8_000_000 / (w * h)) ** 0.5
        img = img.resize((max(1, int(w * f)), max(1, int(h * f))), LANCZOS)
        w, h = img.size
    if upscale and max(img.size) < 900:
        factor = 2.0 if max(img.size) < 600 else 1.5
        img = img.resize((int(w * factor), int(h * factor)), LANCZOS)
        w, h = img.size
    if scale and scale > 1.0:
        nw, nh = int(w * scale), int(h * scale)
        if nw * nh <= 8_000_000:
            img = img.resize((nw, nh), LANCZOS)
    return img


def otsu_threshold(gray: Image.Image) -> int:
    """Otsu threshold for a greyscale image."""
    hist = gray.histogram()
    total = sum(hist)
    if total == 0:
        return 128
    sum_all = sum(i * h for i, h in enumerate(hist))
    sum_b = 0.0
    w_b = 0
    best = 0.0
    threshold = 128
    for i in range(256):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * hist[i]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best:
            best = var
            threshold = i
    return threshold


def _ensure_viewbox(svg: Path) -> None:
    """vtracer writes width/height but no viewBox; add it so the SVG scales."""
    text = svg.read_text(encoding="utf-8", errors="ignore")
    if "viewBox" in text[:2000]:
        return
    m = re.search(r'<svg[^>]*\bwidth="([\d.]+)"[^>]*\bheight="([\d.]+)"', text)
    if not m:
        return
    text = text.replace("<svg ", f'<svg viewBox="0 0 {m.group(1)} {m.group(2)}" ', 1)
    svg.write_text(text, encoding="utf-8")


def _trace_color(src: Path, dst: Path, preset: str, simplify=None, max_colors=None) -> None:
    cp, ld, speckle = PRESETS.get(preset, PRESETS["logo"])
    kwargs = dict(
        colormode="color",
        hierarchical="cutout",
        mode="spline",
        filter_speckle=speckle,
        color_precision=cp,
        layer_difference=ld,
        corner_threshold=60,
        length_threshold=4.0,
        max_iterations=10,
        splice_threshold=45,
        path_precision=3,
    )
    if hasattr(vtracer, "Config"):  # vtracer >= 1.0 API
        cfg_kwargs = {k: v for k, v in kwargs.items() if k != "colormode"}
        if simplify is not None:
            cfg_kwargs["simplify"] = float(simplify)
        if max_colors:
            cfg_kwargs["max_colors"] = int(max_colors)
        config = vtracer.Config(**cfg_kwargs)
        config.convert_file(str(src), str(dst))
    else:  # vtracer 0.6.x
        vtracer.convert_image_to_svg_py(str(src), str(dst), **kwargs)
    if not dst.exists() or dst.stat().st_size == 0:
        raise VectorizeError("vtracer nu a produs SVG")
    _ensure_viewbox(dst)


def _trace_bw(src: Path, dst: Path, out_dir: Path, clean: bool = False) -> None:
    gray = Image.open(src).convert("L")
    if clean:
        gray = gray.filter(ImageFilter.GaussianBlur(1.0))
    thr = otsu_threshold(gray)
    mask = gray.point(lambda p: 0 if p < thr else 255, mode="1")
    if clean:
        # opening (erode+dilate) drops specks and smooths the glyph outline
        mask = mask.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    pbm = out_dir / "mask.pbm"
    mask.save(pbm)
    proc = subprocess.run(
        ["potrace", "-s", "-t", "4" if clean else "2",
         "-a", "0.8" if clean else "1.0", "-O", "0.5" if clean else "0.2",
         "-o", str(dst), str(pbm)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        raise VectorizeError(f"potrace a eșuat: {proc.stderr.strip()[:300]}")


def export_pdf(svg: Path, pdf: Path) -> None:
    cairosvg.svg2pdf(url=str(svg), write_to=str(pdf))
    if not pdf.exists() or pdf.stat().st_size == 0:
        raise VectorizeError("exportul PDF a eșuat")


def export_eps(pdf: Path, eps: Path) -> None:
    proc = subprocess.run(
        [
            "gs",
            "-q",
            "-dNOPAUSE",
            "-dBATCH",
            "-dSAFER",
            "-sDEVICE=eps2write",
            f"-sOutputFile={eps}",
            str(pdf),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not eps.exists() or eps.stat().st_size == 0:
        raise VectorizeError(f"exportul EPS a eșuat: {proc.stderr.strip()[:300]}")


def count_paths(svg: Path) -> int:
    text = svg.read_text(encoding="utf-8", errors="ignore")
    return text.count("<path")


def vectorize(src: Path, out_dir: Path, mode: str = "color", preset: str = "logo",
              simplify=None, max_colors=None, scale: float = 1.0, clean: bool = False,
              ocr: bool = False, ocr_font: str = "DejaVu Sans") -> dict:
    """Trace *src* into out_dir/out.svg (+ out.pdf, out.eps) and return stats.

    With ``ocr=True`` the text lines are detected (tesseract), wiped from the
    raster and re-emitted as real <text> elements (editable, font-perfect) on
    top of the traced artwork.
    """
    if mode not in MODES:
        raise VectorizeError(f"mod necunoscut: {mode}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    img = prepare(Image.open(src), scale=scale)
    if clean:
        # denoise before tracing: JPEG speckles become vector specks otherwise
        img = img.filter(ImageFilter.MedianFilter(3))

    text_svg = ""
    ocr_lines = 0
    if ocr:
        from . import ocr as ocr_mod  # local import: tesseract is optional at import time
        lines = ocr_mod.tesseract_lines(img, out_dir)
        ocr_lines = len(lines)
        if lines:
            text_svg = ocr_mod.build_text_svg(lines, img, font_family=ocr_font)
            img = ocr_mod.erase_text(img, lines)

    prepared = out_dir / "prepared.png"
    img.save(prepared)

    svg = out_dir / "out.svg"
    if mode == "bw":
        _trace_bw(prepared, svg, out_dir, clean=clean)
    else:
        _trace_color(prepared, svg, preset, simplify=simplify, max_colors=max_colors)

    if text_svg:
        from . import ocr as ocr_mod
        ocr_mod.inject_text(svg, text_svg)

    pdf = out_dir / "out.pdf"
    eps = out_dir / "out.eps"
    export_pdf(svg, pdf)
    export_eps(pdf, eps)

    return {
        "width": img.size[0],
        "height": img.size[1],
        "paths": count_paths(svg),
        "svg_bytes": svg.stat().st_size,
        "pdf_bytes": pdf.stat().st_size,
        "eps_bytes": eps.stat().st_size,
        "seconds": round(time.time() - t0, 2),
        "ocr_lines": ocr_lines,
    }
