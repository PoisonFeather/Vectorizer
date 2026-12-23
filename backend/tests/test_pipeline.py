"""Smoke tests for the vector pipeline (need potrace + ghostscript + vtracer)."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # backend/

from app.pipeline import otsu_threshold, palette_snap, prepare, vectorize  # noqa: E402


def make_image(path: Path, size=(600, 400)) -> Path:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    d.ellipse((40, 40, 300, 300), fill=(200, 30, 40))
    d.rectangle((280, 120, 560, 300), fill=(20, 90, 200))
    d.text((380, 340), "ACME", fill=(0, 0, 0))
    d.line((20, 320, 580, 320), fill=(0, 0, 0), width=4)
    img.save(path)
    return path


def test_prepare_upscales_small_images(tmp_path):
    src = make_image(tmp_path / "small.png", size=(300, 200))
    img = prepare(Image.open(src))
    assert max(img.size) >= 400


def test_otsu_threshold_range(tmp_path):
    src = make_image(tmp_path / "img.png")
    gray = Image.open(src).convert("L")
    thr = otsu_threshold(gray)
    assert 0 < thr < 255


def test_vectorize_color(tmp_path):
    src = make_image(tmp_path / "in.png")
    out = tmp_path / "color"
    stats = vectorize(src, out, mode="color", preset="logo")
    for name in ("out.svg", "out.pdf", "out.eps"):
        p = out / name
        assert p.exists() and p.stat().st_size > 0, name
    svg = (out / "out.svg").read_text(encoding="utf-8", errors="ignore")
    assert "<path" in svg
    assert stats["paths"] > 0
    assert stats["svg_bytes"] > 0


def test_vectorize_bw(tmp_path):
    src = make_image(tmp_path / "in.png")
    out = tmp_path / "bw"
    stats = vectorize(src, out, mode="bw")
    for name in ("out.svg", "out.pdf", "out.eps"):
        p = out / name
        assert p.exists() and p.stat().st_size > 0, name
    assert stats["paths"] > 0


def test_simplify_and_max_colors(tmp_path):
    src = make_image(tmp_path / "in.png")
    out = tmp_path / "simp"
    stats = vectorize(src, out, mode="color", preset="detailed", simplify=2, max_colors=8)
    assert (out / "out.svg").exists()
    assert stats["paths"] > 0
    assert stats["svg_bytes"] > 0


def test_upscale_doubles_dimensions(tmp_path):
    src = make_image(tmp_path / "in.png", size=(900, 600))
    out = tmp_path / "up"
    stats = vectorize(src, out, mode="color", preset="detailed", simplify=1, scale=2.0)
    assert (stats["width"], stats["height"]) == (1800, 1200)
    assert (out / "out.svg").exists()


def test_clean_bw(tmp_path):
    src = make_image(tmp_path / "in.png")
    out = tmp_path / "cleanbw"
    stats = vectorize(src, out, mode="bw", clean=True)
    assert (out / "out.svg").exists() and stats["paths"] > 0
    out2 = tmp_path / "cleancolor"
    stats2 = vectorize(src, out2, mode="color", preset="detailed", clean=True)
    assert (out2 / "out.svg").exists() and stats2["paths"] > 0


def test_ocr_path(tmp_path):
    src = make_image(tmp_path / "in.png")
    out = tmp_path / "ocr"
    stats = vectorize(src, out, mode="bw", ocr=True)
    assert (out / "out.svg").exists()
    assert stats["ocr_lines"] >= 0


def test_palette_snap(tmp_path):
    src = make_image(tmp_path / "in.png")
    out = tmp_path / "pal"
    stats = vectorize(src, out, mode="color", preset="detailed", palette=-1)
    assert (out / "out.svg").exists()
    assert stats["palette_colors"] >= 1


def test_remove_bg(tmp_path):
    src = make_image(tmp_path / "in.png")
    out = tmp_path / "nobg"
    stats = vectorize(src, out, mode="color", preset="detailed", palette=-1, remove_bg=True)
    assert (out / "out.svg").exists()
    assert stats["bg_removed"] >= 0


def test_palette_keeps_background_colour():
    import numpy as np

    bg = (245, 231, 218)
    img = Image.new("RGB", (120, 90), bg)
    d = ImageDraw.Draw(img)
    d.ellipse((30, 20, 90, 70), fill=(104, 17, 17))
    q = palette_snap(img)
    cols, cnt = np.unique(np.asarray(q).reshape(-1, 3), axis=0, return_counts=True)
    most = tuple(int(v) for v in cols[cnt.argmax()])
    assert max(abs(a - b) for a, b in zip(most, bg)) <= 2
