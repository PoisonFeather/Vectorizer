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
import numpy as np
import vtracer
from PIL import Image, ImageDraw, ImageFilter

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


def prepare(img: Image.Image, upscale: bool = True, scale: float = 1.0,
            sharpen: bool = False) -> Image.Image:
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
        if nw * nh > 12_000_000:
            f = (12_000_000 / (w * h)) ** 0.5
            nw, nh = int(w * f), int(h * f)
        img = img.resize((nw, nh), LANCZOS)
    if sharpen:
        img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=130, threshold=3))
    return img


def _kmeans_colors(samples: np.ndarray, k: int, iters: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    cent = samples[rng.choice(len(samples), k, replace=False)].copy()
    lab = np.zeros(len(samples), dtype=np.int32)
    for _ in range(iters):
        d = ((samples[:, None, :] - cent[None, :, :]) ** 2).sum(2)
        lab = d.argmin(1)
        for j in range(k):
            mask = lab == j
            if mask.any():
                cent[j] = samples[mask].mean(0, dtype=np.float64)
    return cent, lab


def _mode_color(flat: np.ndarray) -> np.ndarray:
    """Exact most frequent colour (average of its pixels) = the background."""
    code = (flat[:, 0].astype(np.int64) * 65536 + flat[:, 1].astype(np.int64) * 256
            + flat[:, 2].astype(np.int64))
    vals, cnt = np.unique(code, return_counts=True)
    mode = int(vals[cnt.argmax()])
    return flat[code == mode].mean(0, dtype=np.float64)


def _detail_settings(k: int) -> dict:
    """Higher 'Detaliu culori' (k) also relaxes the anti-alias filters:
    watercolours/soft shading need more, closer clusters to keep their tints."""
    t = min(2.0, max(0.0, (k - 8) / 24.0))
    return {"merge_dist": max(2.0, 35 - 20 * t),
            "min_cover": max(0.0, 0.02 - 0.015 * t),
            "erode_min": max(0.0, 0.12 - 0.09 * t)}


def _clamp_rgb(c) -> tuple[int, int, int]:
    """RGB tuple with values clamped to 0..255 (rounding can give 256)."""
    r, g, b = (min(255, max(0, int(round(float(v))))) for v in c)
    return (r, g, b)


def detect_palette(img: Image.Image, max_colors: int = 0, k: int = 16,
                   merge_dist: float = 35.0, min_cover: float = 0.02,
                   erode_min: float = 0.12) -> list[tuple[int, int, int]]:
    """Colours of the image, ignoring anti-alias bands and JPEG noise.

    Works on the *content* colours (everything far from the dominant
    background), so a big white area can't eat all the clusters.
    Anti-alias bands are dropped with an erosion test (they are thin: after
    two 3x3 erosions almost nothing is left; a real coloured shape survives).
    Returns ``[bg, ...]`` as RGB tuples; ``max_colors`` > 0 caps the total.
    The list is then handed to vtracer (Config.palette) — no raster snapping.
    """
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w, _ = arr.shape
    flat = arr.reshape(-1, 3)

    # background = exact most frequent colour (average of its pixels)
    bg = _mode_color(flat)
    pal: list[tuple[int, int, int]] = [_clamp_rgb(bg)]

    d_bg = np.linalg.norm(flat - bg, axis=1)
    content_mask = d_bg > 60.0
    content = flat[content_mask]
    if len(content) >= 200:
        rng = np.random.default_rng(0)
        samp = content if len(content) <= 60_000 else content[rng.choice(len(content), 60_000, replace=False)]
        cent, lab = _kmeans_colors(samp, k=min(k, len(samp)))
        cov = np.bincount(lab, minlength=len(cent)) / len(lab)

        merged_c: list[np.ndarray] = []
        merged_cov: list[float] = []
        for i in np.argsort(-cov):
            c = cent[i]
            for j, m in enumerate(merged_c):
                if float(np.linalg.norm(c - m)) <= merge_dist:
                    merged_cov[j] += float(cov[i])
                    break
            else:
                merged_c.append(c.copy())
                merged_cov.append(float(cov[i]))

        cand = np.array(merged_c, dtype=np.float32)
        lab_full = np.empty(len(flat), dtype=np.int32)
        for s in range(0, len(flat), 400_000):
            ch = flat[s:s + 400_000]
            lab_full[s:s + 400_000] = (((ch[:, None, :] - cand[None, :, :]) ** 2).sum(2)).argmin(1)
        lab_img = lab_full.reshape(h, w)
        cmask = content_mask.reshape(h, w)

        for j in range(len(merged_c)):
            m = (lab_img == j) & cmask
            n = int(m.sum())
            if n < 50 or merged_cov[j] < min_cover:
                continue
            e = Image.fromarray((m * 255).astype(np.uint8))
            e = e.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MinFilter(3))
            if float((np.asarray(e) > 128).sum()) / n >= erode_min:
                pal.append(_clamp_rgb(merged_c[j]))

    if max_colors and max_colors > 0:
        pal = pal[:max_colors]
    return pal


def _drop_border_blobs(mask: np.ndarray) -> np.ndarray:
    """Keep only ink blobs that don't touch the word-box border.

    Decorations (leaves, petals) cut by the bounding box survive inside the
    rectangle but touch its edge; glyph strokes don't.
    """
    from collections import deque

    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    out = mask.copy()
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            comp, q, border = [], deque([(y, x)]), False
            seen[y, x] = True
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                if cy == 0 or cy == h - 1 or cx == 0 or cx == w - 1:
                    border = True
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            if border:
                for cy, cx in comp:
                    out[cy, cx] = False
    return out


def bilateral_smooth(img: Image.Image, radius: int = 1, sigma_color: float = 22.0,
                     sigma_space: float = 1.6) -> Image.Image:
    """Edge-preserving smoothing (bilateral): kills grain/halo inside flat
    areas without softening real edges."""
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w, _ = a.shape
    ap = np.pad(a, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    acc = np.zeros_like(a)
    wsum = np.zeros((h, w), dtype=np.float32)
    inv_c = 1.0 / (2.0 * sigma_color * sigma_color)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            sw = float(np.exp(-(dx * dx + dy * dy) / (2.0 * sigma_space ** 2)))
            sh = ap[radius + dy: radius + dy + h, radius + dx: radius + dx + w, :]
            diff = sh - a
            wgt = np.exp(-(diff * diff).sum(2) * inv_c) * sw
            acc += sh * wgt[:, :, None]
            wsum += wgt
    return Image.fromarray((acc / wsum[:, :, None]).astype(np.uint8))


def multistep_clean(img: Image.Image, palette: list[tuple[int, int, int]]) -> Image.Image:
    """Multi-step clean-up: snap to palette, then a 3x3 mode filter on labels.

    Antialias fringes and paper grain show up as single-pixel label specks that
    vtracer then traces as tiny shapes (halo). A mode filter on the label map
    deletes them while keeping the edges of the real shapes.
    """
    arr = np.asarray(img.convert("RGB")).astype(np.int32)
    h, w, _ = arr.shape
    pal = np.array(palette, dtype=np.int32)
    flat = arr.reshape(-1, 3)
    lab = np.empty(len(flat), dtype=np.int32)
    for s in range(0, len(flat), 400_000):
        ch = flat[s:s + 400_000]
        lab[s:s + 400_000] = (((ch[:, None, :] - pal[None, :, :]) ** 2).sum(2)).argmin(1)
    lab = lab.reshape(h, w).astype(np.uint8)
    lab = np.asarray(Image.fromarray(lab).filter(ImageFilter.ModeFilter(3)))
    return Image.fromarray(pal[lab.astype(np.int32)].astype(np.uint8))


def flatten_text(img: Image.Image, palette: list[tuple[int, int, int]],
                 work_dir: Path) -> tuple[Image.Image, int]:
    """Force OCR-detected words to 2 colours (paper + ink).

    Watercolour / shaded lettering otherwise gets one palette tone per shade
    (mottled letters). Words keep their shapes; inside each word box every
    palette colour is snapped to the closest of {background, ink}.
    """
    from .ocr import tesseract_lines

    arr = np.asarray(img.convert("RGB")).astype(np.int32)
    out = arr.copy()
    h, w, _ = arr.shape
    pal = np.array(palette, dtype=np.int32)
    flat = arr.reshape(-1, 3)
    lab = np.empty(len(flat), dtype=np.int32)
    for s in range(0, len(flat), 400_000):
        ch = flat[s:s + 400_000]
        lab[s:s + 400_000] = (((ch[:, None, :] - pal[None, :, :]) ** 2).sum(2)).argmin(1)
    lab = lab.reshape(h, w)

    lines = tesseract_lines(img, work_dir)
    done = 0
    for ln in lines:
        words = ln.get("words", [])
        hline = max((w["h"] for w in words), default=0)
        # whole line decides, so neighbours never look different; small ALL-CAPS
        # serif lines (thin hairlines) are left to the palette trace
        letters = [w["text"] for w in words if any(c.isalpha() for c in w["text"])]
        if letters and all(t.upper() == t for t in letters) and hline < 60:
            continue
        # 1-2 letter tokens far from any neighbour are decoration read as text (leaf "Ae")
        isolated = set()
        for k, wd in enumerate(words):
            if len(wd["text"].strip()) > 2:
                continue
            gaps = []
            if k > 0:
                gaps.append(wd["x"] - (words[k - 1]["x"] + words[k - 1]["w"]))
            if k + 1 < len(words):
                gaps.append(words[k + 1]["x"] - (wd["x"] + wd["w"]))
            if not gaps or min(gaps) > 1.2 * hline:
                isolated.add(id(wd))
        for wd in words:
            if id(wd) in isolated:
                continue
            if wd["conf"] >= 0 and wd["conf"] < 55:
                continue
            x0, y0 = max(0, wd["x"] - 2), max(0, wd["y"] - 2)
            x1, y1 = min(w, wd["x"] + wd["w"] + 2), min(h, wd["y"] + wd["h"] + 2)
            cell = lab[y0:y1, x0:x1]
            n = cell.size
            if n < 9:
                continue
            cov = np.bincount(cell.ravel(), minlength=len(pal)) / n
            bg_i = int(cov.argmax())
            cand = [i for i in range(len(pal)) if i != bg_i and cov[i] >= 0.005]
            if not cand:
                continue
            ink_i = max(cand, key=lambda i: int(((pal[i] - pal[bg_i]) ** 2).sum()))
            if int(((pal[ink_i] - pal[bg_i]) ** 2).sum()) < 60 * 60:
                continue
            remap = np.array([
                ink_i if int(((c - pal[ink_i]) ** 2).sum()) < int(((c - pal[bg_i]) ** 2).sum()) else bg_i
                for c in pal
            ], dtype=np.int32)
            hit = remap[cell] == ink_i
            # hit = _drop_border_blobs(hit)
            out[y0:y1, x0:x1] = pal[np.where(hit, ink_i, bg_i)]
            done += 1

    return Image.fromarray(out.astype(np.uint8)), done


def dominant_color(img: Image.Image) -> tuple[int, int, int]:
    """Exact most frequent colour — the background."""
    flat = np.asarray(img.convert("RGB")).reshape(-1, 3)
    return tuple(int(v) for v in _mode_color(flat).round())


def strip_background(svg: Path, bg: tuple[int, int, int], tol: float = 45.0) -> int:
    """Drop the <path>s filled with the background colour (transparent bg)."""
    raw = svg.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(r'<path\b[^>]*?fill="(#[0-9a-fA-F]{6})"[^>]*?/>')
    removed = 0

    def repl(m: "re.Match[str]") -> str:
        nonlocal removed
        h = m.group(1)
        r, g, b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
        if ((r - bg[0]) ** 2 + (g - bg[1]) ** 2 + (b - bg[2]) ** 2) ** 0.5 <= tol:
            removed += 1
            return ""
        return m.group(0)

    svg.write_text(pat.sub(repl, raw), encoding="utf-8")
    return removed


SENTINEL = (255, 0, 255)


def mask_outer_background(img: Image.Image, bg: tuple[int, int, int], thresh: int = 60):
    """Flood-fill the background connected to the image border with a sentinel.

    Only the outer background becomes the sentinel colour — interior whites
    (snow, white details) are left alone. Returns (new image, sentinel).
    """
    orig = img.convert("RGB").copy()
    _oa = np.asarray(orig)
    white = _oa.min(2) >= 245
    _blk = _oa.copy()
    if white.any():
        _blk[white] = (1, 2, 3)   # pure-white details (QR boxes, snow) must not flood
    work = Image.fromarray(_blk)
    w, h = work.size
    px = work.load()
    seeds = ([(x, 0) for x in range(0, w, max(1, w // 64))]
             + [(x, h - 1) for x in range(0, w, max(1, w // 64))]
             + [(0, y) for y in range(0, h, max(1, h // 64))]
             + [(w - 1, y) for y in range(0, h, max(1, h // 64))])
    for (x, y) in seeds:
        c = px[x, y]
        if (c[0] - bg[0]) ** 2 + (c[1] - bg[1]) ** 2 + (c[2] - bg[2]) ** 2 <= 40 * 40:
            ImageDraw.floodfill(work, (x, y), SENTINEL, thresh=thresh)
    # the main background may be enclosed by a frame — seed it from inside too
    inner = [(w // 2, h // 2), (w // 4, h // 4), (3 * w // 4, h // 4),
             (w // 4, 3 * h // 4), (3 * w // 4, 3 * h // 4),
             (w // 2, h // 4), (w // 2, 3 * h // 4), (w // 4, h // 2), (3 * w // 4, h // 2)]
    for (x, y) in inner:
        c = px[x, y]
        if (c[0] - bg[0]) ** 2 + (c[1] - bg[1]) ** 2 + (c[2] - bg[2]) ** 2 <= 40 * 40:
            ImageDraw.floodfill(work, (x, y), SENTINEL, thresh=thresh)
    if white.any():
        _wa = np.asarray(work).copy()
        _wa[white] = _oa[white]
        work = Image.fromarray(_wa)
    return work, SENTINEL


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


def _trace_color(src: Path, dst: Path, preset: str, simplify=None, max_colors=None,
                 palette: list[tuple[int, int, int]] | None = None) -> None:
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
        if palette and len(palette) >= 2:
            # let vtracer do the quantisation: fixed palette -> no AA halo
            cfg_kwargs["palette"] = ["#%02x%02x%02x" % tuple(c) for c in palette]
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


def _cmyk_rewrite_ops(content: bytes, neutral_tol: float = 0.15) -> bytes:
    """Near-neutral CMYK fills -> K-only (GCR), TAC capped at 3.0."""
    import re

    def repl(mm):
        c, m, y, k = (float(x) for x in mm.group(1, 2, 3, 4))
        if max(c, m, y) - min(c, m, y) <= neutral_tol:
            kk = 1 - (1 - c) * (1 - m) * (1 - y) * (1 - k)
            return f"0 0 0 {kk:.3f} ".encode() + mm.group(5)
        tot = c + m + y + k
        if tot > 3.0:
            f = (3.0 - k) / max(1e-6, c + m + y)
            return f"{c * f:.3f} {m * f:.3f} {y * f:.3f} {k:.3f} ".encode() + mm.group(5)
        return mm.group(0)

    return re.sub(rb"([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+) (k|K)", repl, content)


def cmyk_k_only(pdf: Path, neutral_tol: float = 0.15) -> int:
    """Post-process a Ghostscript CMYK PDF: neutrals to K-only, TAC <= 300%."""
    import re
    import zlib

    raw = pdf.read_bytes()
    out = bytearray()
    i = 0
    changed = 0
    fixes: dict[bytes, int] = {}
    while True:
        k = raw.find(b"stream", i)
        if k < 0:
            break
        j = k + 6
        if raw[j:j + 2] == b"\r\n":
            j += 2
        elif raw[j:j + 1] == b"\n":
            j += 1
        else:
            i = k + 6
            continue
        e = raw.find(b"endstream", j)
        if e < 0:
            break
        head = raw[i:k]
        if b"FlateDecode" in head and b"/Length" in head:
            try:
                content = zlib.decompress(raw[j:e].rstrip(b"\r\n"))
            except Exception:
                content = None
            if content is not None:
                new = _cmyk_rewrite_ops(content, neutral_tol)
                if new != content:
                    comp = zlib.compress(new)
                    ref = re.search(rb"/Length\s+(\d+)\s+\d+\s+R", head)
                    if ref:
                        fixes[ref.group(1)] = len(comp)
                        head2 = head
                    else:
                        head2 = re.sub(rb"(/Length\s+)\d+", lambda m: m.group(1) + str(len(comp)).encode(), head, count=1)
                    out += head2 + b"stream\n" + comp + b"\nendstream"
                    changed += 1
                    i = e + len(b"endstream")
                    continue
        out += raw[i:e + len(b"endstream")]
        i = e + len(b"endstream")
    out += raw[i:]
    data = bytes(out)
    for num, newlen in fixes.items():
        pat = re.compile(rb"(\b" + num + rb" 0 obj\s*\r?\n)(\d+)(\s*\r?\n?\s*endobj)")
        data = pat.sub(lambda m, n=newlen: m.group(1) + str(n).encode() + m.group(3), data, count=1)
    if changed:
        pdf.write_bytes(data)
    return changed


def export_cmyk(pdf: Path, out: Path) -> None:
    """PDF for print: convert RGB to DeviceCMYK with ghostscript."""
    proc = subprocess.run(
        ["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
         "-dPDFSETTINGS=/prepress", "-sColorConversionStrategy=CMYK",
         "-sProcessColorModel=DeviceCMYK", "-dOverrideICC=true",
         f"-sOutputFile={out}", str(pdf)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        raise VectorizeError(f"exportul CMYK a eșuat: {proc.stderr.strip()[:300]}")
    cmyk_k_only(out)


def count_paths(svg: Path) -> int:
    text = svg.read_text(encoding="utf-8", errors="ignore")
    return text.count("<path")


def vectorize(src: Path, out_dir: Path, mode: str = "color", preset: str = "logo",
              simplify=None, max_colors=None, scale: float = 1.0, clean: bool = False,
              ocr: bool = False, ocr_font: str = "DejaVu Sans", palette: int = 0,
              remove_bg: bool = False, palette_k: int = 16, text_clean: bool = True,
              sharpen: bool = False, multistep: bool = False) -> dict:
    """Trace *src* into out_dir/out.svg (+ out.pdf, out.eps) and return stats.

    With ``ocr=True`` the text lines are detected (tesseract), wiped from the
    raster and re-emitted as real <text> elements (editable, font-perfect) on
    top of the traced artwork.
    """
    if mode not in MODES:
        raise VectorizeError(f"mod necunoscut: {mode}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    img = prepare(Image.open(src), scale=scale, sharpen=sharpen)
    if clean:
        # denoise before tracing: JPEG speckles become vector specks otherwise
        img = img.filter(ImageFilter.MedianFilter(3))

    if multistep:
        img = bilateral_smooth(img)

    palette_colors = 0
    palette_list: list[tuple[int, int, int]] | None = None
    if palette and mode == "color":
        # detect the flat palette; vtracer snaps to it itself (Config.palette)
        cap = palette if palette > 0 else (max_colors if max_colors else 0)
        palette_list = detect_palette(img, max_colors=cap, k=palette_k, **_detail_settings(palette_k))
        palette_colors = len(palette_list)

    if palette_list:
        _pa = np.asarray(img.convert("RGB"))
        _wpx = int((_pa.min(2) >= 250).sum())
        if _wpx > _pa.shape[0] * _pa.shape[1] * 0.002 and all(
                int(((np.array(c) - 255) ** 2).sum()) > 25 * 25 for c in palette_list):
            palette_list.append((255, 255, 255))
        palette_colors = len(palette_list)

    if multistep and palette_list:
        img = multistep_clean(img, palette_list)

    text_flats = 0
    if palette_list and text_clean:
        img, text_flats = flatten_text(img, palette_list, out_dir)

    sentinel = None
    if remove_bg and mode == "color" and palette_list:
        # outer background -> sentinel colour; vtracer traces it as its own fill
        img, sentinel = mask_outer_background(img, palette_list[0])
        palette_list.append(sentinel)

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
        _trace_color(prepared, svg, preset, simplify=simplify,
                     max_colors=None if palette_list else max_colors,
                     palette=palette_list)

    if text_svg:
        from . import ocr as ocr_mod
        ocr_mod.inject_text(svg, text_svg)

    bg_removed = 0
    if sentinel is not None:
        bg_removed = strip_background(svg, sentinel)
    elif remove_bg and mode == "color":
        bg_removed = strip_background(svg, dominant_color(img))

    pdf = out_dir / "out.pdf"
    eps = out_dir / "out.eps"
    export_pdf(svg, pdf)
    export_eps(pdf, eps)
    cmyk = out_dir / "out_cmyk.pdf"
    export_cmyk(pdf, cmyk)

    return {
        "width": img.size[0],
        "height": img.size[1],
        "paths": count_paths(svg),
        "svg_bytes": svg.stat().st_size,
        "pdf_bytes": pdf.stat().st_size,
        "eps_bytes": eps.stat().st_size,
        "cmyk_bytes": cmyk.stat().st_size,
        "seconds": round(time.time() - t0, 2),
        "ocr_lines": ocr_lines,
        "palette_colors": palette_colors,
        "bg_removed": bg_removed,
        "text_flats": text_flats,
    }
