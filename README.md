# AI Media Forensics Studio

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Local%20Ensemble-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-1D4ED8?logo=streamlit&logoColor=white)](https://ai-media-forensics.streamlit.app/)

**Live Demo:** https://ai-media-forensics.streamlit.app/

An explainable, multi-signal AI image forensics application combining an OpenFake-calibrated ONNX Vision Transformer & SigLIP ensemble, frequency & noise-residual analysis, structured C2PA/EXIF provenance inspection, and visual proof maps.

<!-- Add docs/preview.png or demo GIF here -->

---

## Key Features & Engineering Highlights

- **3-Layer Forensic Pipeline (`engine/`):**
  - **Weighted Multi-Crop Visual Ensemble (`engine/classifier.py`, `engine/fusion.py`):**
    - **Local Mode (`75/25` Ensemble):** Combines **`s-gehring/detectra-openfake`** (`75%` weight, OpenFake-tuned ViT-S/16 @ 384px in quantized INT8 ONNX with verified Platt scaling `sigmoid(0.552 * logit + 0.1933)`) and **`Ateeqq/ai-vs-human-image-detector`** (`25%` weight, SigLIP PyTorch), across aspect-preserving global square tiles plus 5 inner native-resolution square crops (`8%` border margins to avoid edge watermarks). Includes a primary OpenFake high-confidence safeguard (`>= 85%`) so legacy misses do not suppress confident modern AI detections into `Inconclusive` / false negatives while keeping `0.0%` FPR on real photos.
    - **Cloud Low-Memory Mode (Zero-PyTorch ONNX):** On Streamlit Community Cloud (`/mount/src`, `STREAMLIT_SHARING_MODE`, or `CLOUD_LOW_MEMORY=1`), executes **only `s-gehring/detectra-openfake`** through `onnxruntime.InferenceSession` (`CPUExecutionProvider`, `intra_op_num_threads=2`, `inter_op_num_threads=1`). `torch` and `transformers` are lazy-imported strictly inside the PyTorch backbone loader, so Cloud Low-Memory Mode never imports PyTorch/Transformers into container RAM and builds zero-autograd spatial patch heatmaps.
  - **Asymmetric 2D FFT & High-Pass Noise Residual (`engine/forensics.py`):** Combines a Hann-windowed 2D FFT log-magnitude spectrum with a `3x3` median-subtracted noise-residual consistency check scored asymmetrically so natural `1/f` camera spectra stay neutral.
  - **Provenance Override & Error Level Analysis (`engine/forensics.py`, `engine/fusion.py`):** Runs `90%` JPEG Error Level Analysis (ELA) alongside EXIF/XMP/C2PA inspection (`Pillow` + `exifread`), enforcing explicit provenance overrides (`Likely AI-Generated (Metadata/C2PA Declared)`) while treating missing EXIF neutrally (`50.0%`, capped at `<= 5%` weight).
- **Structured Container-Only Metadata Scanning:** Restricts C2PA/XMP/AI-assertion matching strictly to valid metadata containers — PNG `tEXt`/`zTXt`/`iTXt`/`caBX`/`jumb`/`c2pa` (and XMP inside `eXIf`), JPEG `APP1` XMP / `APP11` JUMBF / `COM` segments before `SOS` (`0xFFDA`), and WEBP `XMP `/`C2PA`/`JUMB` chunks — completely skipping compressed pixel streams (`IDAT`, JPEG entropy scans, `VP8`/`VP8L`/`ALPH`) to eliminate random 4-byte binary collisions.
- **Hardened Image Ingestion (`utils/image_loader.py`):** Applies `ImageOps.exif_transpose` immediately upon upload decode (keeping untouched `raw_bytes` for EXIF/C2PA provenance and preventing double rotation), selects frame `0` on animated GIF/WebP uploads, composites `RGBA`/`LA`/`PA`/transparent-`P` images onto neutral gray `(128, 128, 128)`, and safely converts `CMYK`, palette, and grayscale (`L`, `1`, `I;16`) modes into `RGB`.
- **Progressive-Disclosure Assurance UX (`app.py`):** Presents an instant, jargon-free verdict card (Likely Real / Uncertain / AI-Generated spectrum bar + 3 quick-check pills) while placing **Technical Breakdown & Model Diagnostics**, **Visual Forensic Maps (Heatmap, 2D FFT, ELA & Metadata)**, and **Export Forensic Report (JSON)** inside top-level collapsible expanders alongside 1-Click Demo Mode (`utils/samples.py`).

---

## Robustness Benchmark (168 Scans — 21 Real + 21 AI × 4 Conditions)

Evaluated across **42 real-world images** (21 authentic camera/stock photos and 21 modern AI renders) under 4 perturbation conditions (**168 scans per profile**, `compute_heatmap=False`) using [benchmark.py](file:///F:/Python%20Projects/ai-media-forensics/eval/benchmark.py):

### Local 75/25 Ensemble (`s-gehring/detectra-openfake + Ateeqq/ai-vs-human-image-detector`)

- **Generated (UTC):** `2026-12-18T11:50:56+00:00` • **Overall Avg Latency:** `2393.2 ms` (`468.11s` total wall time) • Source: [benchmark_summary.md](file:///F:/Python%20Projects/ai-media-forensics/eval/results/benchmark_summary.md)

| Condition | Samples | Decisive Accuracy (%) | ROC-AUC | False Positive Rate (%) | False Negative Rate (%) | Inconclusive Rate (%) | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 42 | 100.0% | 1.0 | 0.0% | 0.0% | 4.8% | 2628.9 ms |
| Metadata Stripped | 42 | 96.8% | 0.9955 | 0.0% | 4.8% | 26.2% | 2464.0 ms |
| WhatsApp Simulation | 42 | 83.3% | 0.898 | 0.0% | 14.3% | 57.1% | 2328.9 ms |
| Heavy Compression | 42 | N/A | 0.8107 | 0.0% | 0.0% | 100.0% | 2150.9 ms |

### Cloud Low-Memory ONNX Solo (`s-gehring/detectra-openfake`, Zero-PyTorch)

- **Generated (UTC):** `2026-12-18T11:57:52+00:00` • **CPU Latency Range:** `2026.4 ms – 2210.7 ms` (`404.51s` total wall time) • Source: [cloud_onnx_benchmark.md](file:///F:/Python%20Projects/ai-media-forensics/eval/results/cloud_onnx_benchmark.md)

| Condition | Samples | Decisive Accuracy (%) | ROC-AUC | False Positive Rate (%) | False Negative Rate (%) | Inconclusive Rate (%) | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 42 | 100.0% | 1.0 | 0.0% | 0.0% | 2.4% | 2210.7 ms |
| Metadata Stripped | 42 | 97.4% | 0.9977 | 0.0% | 4.8% | 9.5% | 2178.9 ms |
| WhatsApp Simulation | 42 | 88.9% | 0.9184 | 0.0% | 9.5% | 57.1% | 2162.8 ms |
| Heavy Compression | 42 | N/A | 0.8265 | 0.0% | 0.0% | 100.0% | 2026.4 ms |

### Perturbation Conditions & Key Takeaways

1. **Original:** Raw file bytes (`eval/data/real/` and `eval/data/ai/`).
2. **Metadata Stripped:** Clean PNG re-encode removing all EXIF, XMP, PNG text, and C2PA/JUMBF chunks.
3. **WhatsApp Simulation:** Aspect-preserving resize (`max side <= 1280px`), JPEG quality `72`, metadata stripped.
4. **Heavy Compression:** Aspect-preserving resize (`max side <= 640px`), JPEG quality `40`, metadata stripped.

- **0.0% False Positive Rate Everywhere:** Across all **168 scans in Local 75/25 mode** and all **168 scans in Cloud ONNX mode**, **zero authentic photos** were falsely flagged as AI-generated (`Worst False Positives: _None observed in this run._`).
- **Dramatic Improvement on Stripped Modern AI:** Replacing `Organika/sdxl-detector` with OpenFake-trained `detectra-openfake` + 75/25 primary-safeguard fusion lifted `Metadata Stripped` accuracy from `56.5%` → **`96.8%` Local / `97.4%` Cloud** (`ROC-AUC 0.5465` → **`0.9955` Local / `0.9977` Cloud**), and cut `Original` inconclusive verdicts on real photos from `26.2%` → **`4.8%` Local / `2.4%` Cloud**.
- **Safe Abstention Under Heavy Compression:** Under aggressive JPEG Q40 downscaling (`max 640px`), reliability guardrails intentionally route `100.0%` of inputs to `Inconclusive / Re-Compressed Media` (`0.0%` FPR, `0.0%` FNR).

---

## Known Limitations & Forensic Transparency

- **Probabilistic Decision Support Only:** Verdicts represent calibrated forensic likelihoods rather than cryptographic proof. Do not rely on automated detector scores alone for consequential decisions.
- **Residual Compression & Re-Encoded Edge Cases:** While stripped-AI detection jumped to `96.8%–97.4%` decisive accuracy, heavy JPEG compression (`WhatsApp Simulation` `FNR: 14.3%` Local / `9.5%` Cloud) and low-resolution re-encoding (`Heavy Compression` `100%` abstention) still degrade high-frequency generator cues on tricky renders (such as `image (12).png` and `image (20).png`).
- **Non-Photographic & Unseen Generator Content:** Born-digital UI screenshots, charts, heavily edited illustrations, and future diffusion architectures outside OpenFake's training mixture can drift toward mid-band or lower-confidence scores.
- **Local Mode vs. Cloud Low-Memory Mode:**
  - **Local Mode (`CLOUD_LOW_MEMORY=0`):** Runs the 75/25 2-backbone ensemble (`detectra-openfake` ONNX + `Ateeqq` SigLIP PyTorch) with gradient saliency overlays (when PyTorch leads) and higher resolution caps (`2400px` working / `1600px` ELA / `1280px` visuals).
  - **Cloud Low-Memory Mode (Streamlit Cloud / `CLOUD_LOW_MEMORY=1`):** Runs zero-PyTorch ONNX solo (`detectra-openfake`), zero-autograd crop-score spatial heatmaps, and tighter memory caps (`1440px` working / `1024px` ELA / `960px` visuals) so Streamlit Cloud containers stay safely within ~1 GB RAM.

---

## Architecture & Project Layout

```text
ai-media-forensics/
├── app.py                              # Streamlit progressive-disclosure UI (no heavy ML logic)
├── config.py                           # Model IDs, 75/25 MODEL_WEIGHTS, Platt constants, Cloud Low-Memory rules
├── requirements.txt                    # CPU-only PyTorch + ONNX Runtime cloud-safe dependencies
├── pytest.ini                          # Pytest configuration
├── .gitignore
├── .streamlit/
│   └── config.toml                     # Light theme, headless server mode, 20 MB upload cap
├── assets/
│   ├── demo_camera.jpg                 # Built-in authentic camera photo asset for 1-Click Demo Mode
│   └── styles.css                      # Forensic dashboard styling and contrast rules
├── engine/
│   ├── __init__.py
│   ├── analyzer.py                     # Unified `analyze_frame(image, raw_bytes, progress_callback, compute_heatmap)`
│   ├── classifier.py                   # ONNX wrapper (detectra-openfake), lazy PyTorch ensemble, aspect-safe multi-crop
│   ├── forensics.py                    # 2D FFT, high-pass noise residual, 90% JPEG ELA, structured C2PA/EXIF parser
│   ├── fusion.py                       # 75/25 ensemble fusion, primary OpenFake safeguard, consumer verdict mapping
│   ├── schemas.py                      # Pydantic v2 models (`SignalResult`, `QualityAudit`, `ForensicReport`, `ModelDiagnostic`)
│   └── video.py                        # v2 video deepfake scaffold (`VideoForensicsPipeline`, timeline schemas)
├── utils/
│   ├── __init__.py
│   ├── image_loader.py                 # Safe upload/URL decoding, EXIF transpose, animated first-frame, RGB normalization
│   └── samples.py                      # 1-Click Demo Mode sample loader and synthetic scenario generators
├── eval/
│   ├── __init__.py
│   ├── README.md                       # Dataset setup & perturbation benchmark usage guide
│   ├── benchmark.py                    # Automated 4-condition perturbation evaluator & ROC-AUC reporter
│   └── results/
│       ├── benchmark_summary.md        # Latest verified 168-scan Local 75/25 benchmark report
│       └── cloud_onnx_benchmark.md     # Latest verified 168-scan Cloud ONNX solo benchmark report
└── tests/
    └── test_engine.py                  # Fast local pytest suite (22 unit tests, mocked ONNX & PyTorch models)
```

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/Sub1r/ai-media-forensics.git
cd ai-media-forensics

# 2. Create and activate a Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install runtime dependencies (ONNX Runtime + CPU PyTorch)
pip install -r requirements.txt

# 4. Launch the Streamlit application locally (auto-opens browser)
streamlit run app.py --server.headless false
```

*(Optional: set `$env:CLOUD_LOW_MEMORY = "1"` before launching locally to test the zero-PyTorch Cloud ONNX single-backbone profile.)*

### Running Unit Tests & Robustness Benchmark

`requirements.txt` is kept slim for cloud deployment, so install `pytest` once in your local `.venv` before running unit tests:

```powershell
# Run the fast offline unit test suite (22 tests, mocked ONNX/PyTorch backbones)
pip install pytest
pytest -v

# Quick synthetic benchmark smoke test (no local dataset needed)
python eval\benchmark.py --synthetic-smoke

# Full 4-condition benchmark on images in eval\data\{real,ai}
python eval\benchmark.py --data-dir eval\data --output-dir eval\results --max-per-class 50
```

> **First-Run Note:** On the first scan, `s-gehring/detectra-openfake` (`model.onnx`) — and in Local Mode `Ateeqq/ai-vs-human-image-detector` — download automatically from Hugging Face Hub and cache locally; subsequent scans run from cache.

---

## Roadmap

- **v2 — Video Deepfake Timeline Analyzer (`engine/video.py`):** Plug `VideoForensicsPipeline` directly into the decoupled `analyze_frame(..., compute_heatmap=False)` entry point for OpenCV (`cv2.VideoCapture`) stride keyframe sampling, container metadata inspection, temporal inter-frame flicker cues, and interactive per-timestamp timeline scoring (`VideoTimelinePoint`, `VideoForensicReport`).
- **Additional Calibration & Cross-Generator Evaluation:** Track emerging generative models cleanly against the `eval/benchmark.py` harness while maintaining `0.0%` false positives on authentic camera and social-compressed photos.
