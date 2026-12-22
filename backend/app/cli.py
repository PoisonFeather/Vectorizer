"""Small CLI around the same pipeline as the web service.

    cd backend && python -m app.cli input.png [outdir] [--mode color|bw] [--preset logo]

Writes out.svg, out.pdf and out.eps in outdir (default: ./vectorized next to input).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import MODES, PRESETS, vectorize


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vectorizer", description="Raster -> vector (SVG/PDF/EPS)")
    p.add_argument("input", help="imagine PNG/JPG/WebP")
    p.add_argument("outdir", nargs="?", default=None, help="director de ieșire")
    p.add_argument("--mode", default="color", choices=MODES)
    p.add_argument("--preset", default="logo", choices=tuple(PRESETS))
    a = p.parse_args(argv)

    src = Path(a.input)
    if not src.is_file():
        p.error(f"nu găsesc fișierul: {src}")
    out = Path(a.outdir) if a.outdir else src.parent / "vectorized"
    stats = vectorize(src, out, mode=a.mode, preset=a.preset)
    print(f"ok: {out / 'out.svg'} · {stats['paths']} căi · {stats['seconds']} s")
    print(f"    {out / 'out.pdf'}  {out / 'out.eps'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
