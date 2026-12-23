"""OCR-based text reconstruction ("text editabil").

Tesseract (TSV) finds text lines; the original glyphs are erased from the raster
(filled with the local background colour) before the trace, and the OCR text is
re-emitted as real <text> elements in the SVG, so the text becomes a font again
(clean, editable, embedded in the PDF).
"""
from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont

DEFAULT_FONT = "DejaVu Sans"

# tesseract with the Romanian model often outputs the cedilla variants
_DIACRITICS = str.maketrans({"ţ": "ț", "ş": "ș", "Ţ": "Ț", "Ş": "Ș"})

# family name -> file, resolved lazily with fc-match
_FONT_CACHE: dict[str, str] = {}


def _font_path(family: str) -> str:
    if family not in _FONT_CACHE:
        proc = subprocess.run(
            ["fc-match", "-f", "%{file}", family],
            capture_output=True, text=True,
        )
        _FONT_CACHE[family] = (proc.stdout or "").strip() or "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return _FONT_CACHE[family]


def available_fonts() -> list[str]:
    """Font families we can draw with."""
    proc = subprocess.run(["fc-list", ":spacing=0", "family"], capture_output=True, text=True)
    names: set[str] = set()
    for line in (proc.stdout or "").splitlines():
        for name in line.split(","):
            name = name.strip()
            if name and not name.startswith("."):
                names.add(name)
    return sorted(names)


def _keep_word(w: dict) -> bool:
    """Drop low-confidence non-word junk (icons read as '3' or '12]')."""
    text = w["text"]
    if w["conf"] >= 0 and w["conf"] < 60 and not any(ch.isalpha() for ch in text):
        return False
    return True


def tesseract_lines(img: Image.Image, work_dir: Path, lang: str = "ron+eng") -> list[dict]:
    """Run tesseract on *img* and return text lines with pixel boxes.

    Each line: {"text", "x", "y", "w", "h", "conf", "words": [{x,y,w,h,text,conf}]}.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    src = work_dir / "ocr_in.png"
    img.save(src)
    proc = subprocess.run(
        ["tesseract", str(src), "stdout", "-l", lang, "--psm", "3", "tsv"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return []

    lines: dict[tuple, dict] = {}
    for row in proc.stdout.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        try:
            level = int(cols[0])
            conf = float(cols[10])
        except ValueError:
            continue
        if level != 5:  # word level only
            continue
        text = cols[11].strip().translate(_DIACRITICS)
        if not text:
            continue
        key = (cols[1], cols[2], cols[3], cols[4])
        left, top, wid, hei = (int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9]))
        word = {"text": text, "x": left, "y": top, "w": wid, "h": hei, "conf": conf}
        if not _keep_word(word):
            continue
        lines.setdefault(key, {"words": []})["words"].append(word)

    out: list[dict] = []
    for ln in lines.values():
        words = sorted(ln["words"], key=lambda w: w["x"])
        if not words:
            continue
        text = " ".join(w["text"] for w in words).strip()
        if not text:
            continue
        x0 = min(w["x"] for w in words)
        y0 = min(w["y"] for w in words)
        x1 = max(w["x"] + w["w"] for w in words)
        y1 = max(w["y"] + w["h"] for w in words)
        confs = [w["conf"] for w in words if w["conf"] >= 0]
        conf = round(sum(confs) / len(confs), 1) if confs else 0.0
        # only replace text we are confident about — decorative/script lettering
        # (big display glyphs, logos) reads as low-confidence garbage and must
        # stay in the trace instead of being turned into ugly DejaVu words
        if conf < 60:
            continue
        if (y1 - y0) > 0.06 * img.height:
            continue
        out.append({
            "text": text,
            "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
            "conf": conf,
            "words": words,
        })
    out.sort(key=lambda l: (l["y"], l["x"]))
    return out


def _bg_color(img: Image.Image, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    """Most common colour in the ring around *box* (the local background)."""
    x0, y0, x1, y1 = box
    W, H = img.size
    pad = 5
    ox0, oy0 = max(0, x0 - pad), max(0, y0 - pad)
    ox1, oy1 = min(W, x1 + pad), min(H, y1 + pad)
    region = img.crop((ox0, oy0, ox1, oy1)).convert("RGB")
    px = region.load()
    cnt: Counter = Counter()
    for yy in range(region.height):
        for xx in range(region.width):
            gx, gy = ox0 + xx, oy0 + yy
            if x0 <= gx < x1 and y0 <= gy < y1:
                continue  # skip the text itself
            cnt[px[xx, yy]] += 1
    if not cnt:
        return (255, 255, 255)
    return cnt.most_common(1)[0][0]


def _ink_color(img: Image.Image, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    """Colour of the text: the most common colour far from the local background
    (works both for dark-on-light and light-on-dark)."""
    region = img.crop(box).convert("RGB")
    bg = _bg_color(img, box)
    px = region.load()
    pixels = [px[x, y] for y in range(region.height) for x in range(region.width)]
    pixels.sort(key=lambda c: -((c[0] - bg[0]) ** 2 + (c[1] - bg[1]) ** 2 + (c[2] - bg[2]) ** 2))
    take = pixels[: max(1, len(pixels) // 20)]
    best = Counter(take).most_common(1)[0][0]
    return (int(best[0]), int(best[1]), int(best[2]))


def erase_text(img: Image.Image, lines: list[dict]) -> Image.Image:
    """Fill every OCR word box with its local background colour."""
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for ln in lines:
        for w in ln["words"]:
            box = (w["x"], w["y"], w["x"] + w["w"], w["y"] + w["h"])
            bg = _bg_color(out, box)
            d.rectangle((box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4), fill=bg)
    return out


def _hex(c: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % c


def build_text_svg(lines: list[dict], img: Image.Image, font_family: str = DEFAULT_FONT) -> str:
    """<text> elements (one per word, laid out on the OCR boxes), in image pixels."""
    probe = ImageFont.truetype(_font_path(font_family), 100)
    parts: list[str] = []

    for ln in lines:
        words = [w for w in ln.get("words", []) if w["text"].strip()]
        if not words:
            continue
        # font size: 1st quartile of the per-word width fits (robust against
        # OCR boxes that are a bit too wide, e.g. 'Ocupație' merged spacing)
        sizes: list[float] = []
        for w in words:
            txt = w["text"]
            if sum(ch.isalpha() for ch in txt) >= 2:
                wl = probe.getlength(txt) or 1.0
                sizes.append(100.0 * w["w"] / wl)
        sizes.sort()
        if sizes:
            size = sizes[int(len(sizes) * 0.25)]
        else:
            size = ln["h"] / 0.72
        # never taller than the line box allows (cap height ≈ 0.72 em)
        size = max(4.0, min(size, ln["h"] / 0.72))
        # nor wider than the line box (prevents overlapping the next word)
        rendered = sum(probe.getlength(w["text"]) for w in words) * size / 100.0
        if rendered > ln["w"] * 1.02:
            size *= ln["w"] * 1.02 / rendered
        baseline = ln["y"] + ln["h"] * 0.80
        ink = _ink_color(img, (ln["x"], ln["y"], ln["x"] + ln["w"], ln["y"] + ln["h"]))
        fill = _hex(ink)
        for w in words:
            parts.append(
                f'<text x="{w["x"]:.1f}" y="{baseline:.1f}" font-family="{escape(font_family)}" '
                f'font-size="{size:.1f}" fill="{fill}">{escape(w["text"])}</text>'
            )
    return "\n".join(parts)


def inject_text(svg_path: Path, text_svg: str) -> None:
    """Append the OCR text layer on top of the traced SVG."""
    if not text_svg.strip():
        return
    raw = svg_path.read_text(encoding="utf-8", errors="ignore")
    if "</svg>" not in raw:
        return
    raw = raw.replace("</svg>", text_svg + "\n</svg>", 1)
    svg_path.write_text(raw, encoding="utf-8")
