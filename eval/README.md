# Perturbation Robustness Benchmark (`eval/`)

Measure how accurately **AI Media Forensics Studio** detects authentic vs. AI-generated media under real-world social compression and metadata stripping.

## Dataset Setup

Drop local evaluation images (ignored by Git via `.gitignore`) into:

- `eval/data/real/` — authentic camera photos, smartphone portraits, WhatsApp images, or stock photography (`.jpg`, `.jpeg`, `.png`, `.webp`)
- `eval/data/ai/` — synthetic outputs from Gemini/Imagen, Midjourney, Flux, SDXL, DALL-E, or ComfyUI (including raw PNGs with C2PA/XMP and re-saved JPEGs)

## Running the Benchmark (Windows PowerShell)

```powershell
# Navigate to repo root and activate .venv
cd "F:\Python Projects\ai-media-forensics"
.\.venv\Scripts\Activate.ps1

# Quick automated smoke test (no local dataset required)
python eval/benchmark.py --synthetic-smoke

# Full evaluation on your local eval/data/{real,ai} images
python eval/benchmark.py --data-dir eval/data --output-dir eval/results --max-per-class 50
```

## Evaluated Conditions

Every image is evaluated across four conditions using fast batched inference (`compute_heatmap=False`):

1. **Original:** Raw file bytes as stored.
2. **Metadata Stripped:** Clean PNG re-encode removing all EXIF, XMP, PNG text, and C2PA chunks.
3. **WhatsApp Simulation:** Aspect-preserving resize (`max side <= 1280px`), JPEG quality `72`, metadata stripped.
4. **Heavy Compression:** Aspect-preserving resize (`max side <= 640px`), JPEG quality `40`, metadata stripped.

## Generated Artifacts (`eval/results/`)

- `benchmark_summary.md` — Portfolio-ready Markdown table + worst False Positives / False Negatives breakdown.
- `latest_benchmark.json` — Detailed per-image scores, verdicts, latencies, and per-backbone diagnostics.
