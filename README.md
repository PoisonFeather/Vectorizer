# Vectorizer

Serviciu self-hosted care transformă imagini rastru (PNG/JPG/WebP) în vector —
**SVG / PDF / EPS** — pentru producție (print textil, bannere, tăiere, gravare).

Pornit din nevoia firmei: imaginile primite de la AI (Gemini etc.) sunt doar pixeli,
iar fluxul de producție lucrează cu vectori.

## Ce face

- **Culoare (full-colour)** — trace cu [vtracer](https://github.com/visioncortex/vtracer)
  (zone de culoare stratificate, spline). Preseturi: `logo`, `illustration`, `detailed`, `photo`.
- **Alb-negru** — threshold Otsu + [potrace](https://potrace.sourceforge.net/) (o singură
  culoare: ideal pentru tăiere plotter / CNC / gravare).
- **Export** — SVG → PDF (cairosvg) → EPS (Ghostscript).
- **Interfață web** — drag & drop (sau Ctrl+V), preview cu slider original ↔ vector,
  descărcare SVG / PDF / EPS.
- **Opțiuni** — paletă automată (elimină haloul), simplificare 0–5, upscale 2×,
  eliminare fundal (fundalul devine transparent), curățare zgomot, istoric conversii.
- **API** — `POST /api/vectorize` (multipart: `file`, `mode=color|bw`, `preset=...`).
- **Scriptabil** — tot pipeline-ul e `backend/app/pipeline.py` (funcția `vectorize`), fără stare.

## Rulare

```bash
docker compose up -d --build      # http://localhost:8910
```

Local, fără Docker (are nevoie de `potrace`, `gs`, `libcairo2`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/uvicorn app.main:app --app-dir backend --port 8910
```

Variabilă de mediu: `VECTORIZER_DATA` (implicit `./data`; joburile stau în `data/jobs/<id>/`).
Când pornești compose din alt container, dă calea de pe host: `VECTORIZER_HOST_DATA=/srv/vectorizer/data`.

## API

| Metodă | Cale | Ce face |
| --- | --- | --- |
| `GET` | `/api/health` | healthcheck |
| `POST` | `/api/vectorize` | multipart: `file`, `mode` (color/bw), `preset` (logo/illustration/detailed/photo) |
| `GET` | `/api/jobs/{id}` | metadate + URL-uri job |
| `GET` | `/files/{id}/{name}` | `original.png`, `out.svg`, `out.pdf`, `out.eps` |

Răspuns `POST /api/vectorize`:

```json
{
  "id": "ab12cd34ef56",
  "urls": {"original": "/files/.../original.png", "svg": "...", "pdf": "...", "eps": "..."},
  "stats": {"width": 1024, "height": 1024, "paths": 1234, "svg_bytes": 82451,
            "pdf_bytes": 71002, "eps_bytes": 90013, "seconds": 1.4}
}
```

## Structură

```
backend/app/main.py       FastAPI: rute + static
backend/app/pipeline.py   trace (vtracer / potrace) + export PDF/EPS
backend/tests/            teste de fum (necesită potrace + gs)
frontend/index.html       UI drag & drop (o pagină, fără build)
Dockerfile · docker-compose.yml · requirements*.txt
```

## Teste

```bash
docker run --rm -v "$PWD":/w -w /w python:3.12-slim bash -c \
  "apt-get update -qq && apt-get install -y -qq potrace ghostscript libcairo2 >/dev/null && \
   pip install -q -r requirements-dev.txt && python -m pytest -q backend/tests"
```

Sau în containerul de build: `docker run --rm vectorizer:dev python -m pytest -q backend/tests`.

## Note tehnice

- **vtracer 1.0** nu păstrează transparența (alpha → compus pe alb) și nu scrie `viewBox`;
  pipeline-ul adaugă `viewBox="0 0 W H"` după trace ca SVG-ul să scaleze corect.
- `hierarchical='cutout'` — formele sunt decupate una din alta (fără cusături între zone).
- Imagini > **8 MP** sunt redimensionate înainte de trace (memorie ~250 MB la 6 MP).
- Export: SVG, EPS și PDF-ul normal sunt **RGB** (cairosvg, fără profile ICC). Pentru tipar,
  fiecare job produce și **`out_cmyk.pdf`** (butonul „↓ PDF CMYK"): ghostscript convertește în
  `DeviceCMYK` (`/prepress`), apoi `cmyk_k_only()` din `pipeline.py` trece neutrele (spread CMY
  ≤ 0,15) în **K-only** (GCR: k' = 1−∏(1−c)(1−m)(1−y)(1−k)) și plafonează **TAC la 300%**
  (scalând CMY). Fără profile ICC și fără spot-uri reale — pentru spot/Die-cut trebuie probă
  separată.
- Textul iese ca forme vectoriale; OCR + „fă text editabil” e următorul pas.

## Idei / următorii pași

- **text**: OCR + rescriere în font real — implementat experimental (`ocr` în API), ascuns în UI
  până când înlocuirea e sigură pe fonturi decorative;
- **coadă de joburi** (procesare asincronă) — acum e sincron;
- integrare DeepSeek (vision) pentru sugestii de preset / verdict de calitate;
- cleanup avansat cu Inkscape CLI (simplificare noduri, contururi închise);
- background removal mai deștept (doar fundalul conectat la margini, nu și albul din desen).
