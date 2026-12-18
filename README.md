# AI Media Forensics Studio

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-1D4ED8?logo=streamlit&logoColor=white)](https://ai-media-forensics.streamlit.app/)

**Live Demo:** https://ai-media-forensics.streamlit.app/

An explainable, multi-signal AI image forensics application combining neural vision classification, frequency & noise-residual analysis, structured C2PA/EXIF provenance inspection, and visual proof maps.

<!-- Add docs/preview.png or demo GIF here -->

---

## Key Features & Engineering Highlights

- **3-Layer Forensic Pipeline (`engine/`):**
  - **Multi-Crop Visual AI Ensemble (`engine/classifier.py`):** Evaluates `Organika/sdxl-detector` and `Ateeqq/ai-vs-human-image-detector` across aspect-preserving global square tiles plus 5 inner native-resolution square crops (`512x512` with `8%` border margins to avoid edge watermarks), strict `id2label` class-index resolution, and cross-model disagreement dampening.
  - **Asymmetric 2D FFT & High-Pass Noise Residual (`engine/forensics.py`):** Combines a Hann-windowed 2D FFT log-magnitude spectrum with a `3x3` median-subtracted noise-residual consistency check scored asymmetrically so natural `1/f` photo textures remain neutral instead of overpowering visual anomalies.
  - **Provenance Override & Error Level Analysis (`engine/forensics.py`, `engine/fusion.py`):** Runs `90%` JPEG Error Level Analysis (ELA) alongside EXIF/XMP/C2PA inspection (`Pillow` + `exifread`), applying reliability-weighted fusion and explicit provenance overrides (`Likely AI-Generated (Metadata/C2PA Declared)`) while treating stripped metadata neutrally (`50.0%`, capped at `<= 5%` weight).
- **Structured Container-Only Metadata Scanning:** Restricts C2PA/XMP/AI-assertion matching strictly to valid metadata containers — PNG `tEXt`/`zTXt`/`iTXt`/`caBX`/`jumb`/`c2pa` (plus embedded XMP inside `eXIf`), JPEG `APP1` XMP / `APP11` JUMBF / `COM` segments before `SOS` (`0xFFDA`), and WEBP `XMP `/`C2PA`/`JUMB` chunks. Raw compressed pixel entropy streams (`IDAT`, JPEG scan bytes, `VP8`/`VP8L`/`ALPH`) are never scanned, eliminating random binary false positives such as 4-byte `sdxl` byte collisions.
- **Progressive-Disclosure Assurance UX (`app.py`):** Presents an instant, jargon-free consumer verdict card (Likely Real / Uncertain / AI-Generated spectrum bar + 3 quick-check pills + compression note when applicable) while keeping **Technical Breakdown & Model Diagnostics**, **Visual Forensic Maps (Heatmap, 2D FFT, ELA & Metadata)**, and **Export Forensic Report (JSON)** cleanly organized inside top-level collapsible expanders alongside 1-Click Demo Mode (`utils/samples.py`) and URL/Upload ingestion (`utils/image_loader.py`).
- **Automatic Cloud Low-Memory Mode (`config.py`, `engine/classifier.py`, `engine/analyzer.py`):** Automatically activates on Streamlit Community Cloud (`/mount/src`, `STREAMLIT_SHARING_MODE`, or `CLOUD_LOW_MEMORY=1`) to stay safely within ~1 GB container RAM by loading only the single `Ateeqq/ai-vs-human-image-detector` backbone (`low_cpu_mem_usage=True`, `torch.set_num_threads(2)`), running micro-batched inference (`batch_size <= 2`), capping working (`1440px`), FFT (`768px`), noise (`1024px`), ELA (`1024px`), and output visual map (`960px`) resolutions using `float32`/`int16` arrays, and generating zero-autograd spatial patch heatmaps.
- **Batched Inference & Fast Mode:** Local execution stacks aspect-safe views into a single batched forward pass per backbone, and `analyze_frame(..., compute_heatmap=False)` disables saliency backpropagation for high-throughput robustness benchmarking and upcoming v2 video keyframe scanning.

---

## Robustness Benchmark (168 Scans — 21 Real + 21 AI x 4 Conditions)

Measured locally with `eval/benchmark.py` (`--mode dataset`, `Organika/sdxl-detector + Ateeqq/ai-vs-human-image-detector`, fast batched inference `compute_heatmap=False`) across **42 images** (21 authentic camera/stock photos and 21 AI-generated images) evaluated under 4 real-world perturbation conditions (**168 total scans**):

- **Generated (UTC):** `2026-12-18T10:27:24+00:00`

| Condition | Samples | Decisive Accuracy (%) | ROC-AUC | False Positive Rate (%) | False Negative Rate (%) | Inconclusive Rate (%) | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 42 | 100.0% | 1.0 | 0.0% | 0.0% | 26.2% | 2899.4 ms |
| Metadata Stripped | 42 | 56.5% | 0.5465 | 0.0% | 47.6% | 45.2% | 2817.9 ms |
| WhatsApp Simulation | 42 | 69.2% | 0.6122 | 4.8% | 14.3% | 69.0% | 2619.3 ms |
| Heavy Compression | 42 | N/A | 0.576 | 0.0% | 0.0% | 100.0% | 2439.2 ms |

### Perturbation Conditions

1. **Original:** Unmodified file bytes (`eval/data/real/` and `eval/data/ai/`).
2. **Metadata Stripped:** Clean PNG re-encode removing all EXIF, XMP, PNG text, and C2PA/JUMBF chunks.
3. **WhatsApp Simulation:** Aspect-preserving resize (`max side <= 1280px`), JPEG quality `72`, metadata stripped.
4. **Heavy Compression:** Aspect-preserving resize (`max side <= 640px`), JPEG quality `40`, metadata stripped.

### Key Takeaways

- **Zero False Positives on Original & Stripped Real Photos:** Both `Original` (`100.0%` decisive accuracy, `1.0` ROC-AUC) and `Metadata Stripped` achieved `0.0%` False Positive Rate, validating that structured container-only metadata scanning eliminated compressed-stream byte false alarms. On `WhatsApp Simulation`, 1 real photo triggered a false positive (`4.8%` FPR).
- **Safe Guardrail Abstention Under Heavy Compression:** Under JPEG quality `40` (`max 640px`), reliability guardrails intentionally route `100.0%` of inputs to `Inconclusive / Re-Compressed Media` (`0.0%` FPR, `0.0%` FNR, `Decisive Accuracy: N/A`) instead of emitting overconfident guesses on degraded pixels.
- **Honest Visual Generalization Gap on Stripped AI Renders:** Removing C2PA metadata from modern photorealistic AI outputs (`Metadata Stripped`) lowers decisive accuracy from `100.0%` to `56.5%` (`0.5465` ROC-AUC, `47.6%` FNR), showing that SDXL-era visual backbones alone struggle on stripped newer-generation renders — directly motivating future SigLIP/CLIP-based detector upgrades.

---

## Known Limitations & Forensic Transparency

- **Probabilistic Decision Support Only:** All outputs are forensic risk indicators (`Likely Real Photo`, `Uncertain`, or `Likely AI-Generated`), not cryptographic or courtroom proof of authenticity or synthesis.
- **Stripped Modern Diffusion Models:** Screenshots, re-saved social downloads, or stripped modern photorealistic AI images without C2PA Content Credentials can evade SDXL-era vision classifiers when generator artifacts are minimal.
- **Heavy Compression & Tiny Crops:** Aggressive JPEG quantization, heavy social-media transcoding, or sub-`256px` resolution destroys high-frequency micro-textures and intentionally triggers `Inconclusive`.
- **Local Mode vs. Cloud Low-Memory Mode:**
  - **Local Mode (`CLOUD_LOW_MEMORY=0`):** Runs the full 2-backbone ensemble (`Organika/sdxl-detector` + `Ateeqq/ai-vs-human-image-detector`), autograd input-gradient saliency overlays, and higher resolution caps (`2400px` working / `1600px` ELA / `1280px` visuals).
  - **Cloud Low-Memory Mode (Streamlit Community Cloud / `CLOUD_LOW_MEMORY=1`):** Automatically runs single-backbone CPU inference (`Ateeqq/ai-vs-human-image-detector`) with zero-autograd spatial patch heatmaps and tighter memory caps (`1440px` working / `1024px` ELA / `960px` visuals).

---

## Architecture & Project Layout

```text
ai-media-forensics/
├── app.py                              # Streamlit progressive-disclosure UI (no ML training/heavy math)
├── config.py                           # Model IDs, thresholds, fusion weights, Cloud Low-Memory detection
├── requirements.txt                    # CPU-only PyTorch + slim cloud runtime dependencies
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
│   ├── classifier.py                   # Batched aspect-safe multi-crop HF detector ensemble & attribution maps
│   ├── forensics.py                    # 2D FFT, high-pass noise residual, 90% JPEG ELA, structured C2PA/EXIF parser
│   ├── fusion.py                       # Reliability-aware signal fusion, provenance override, consumer verdict formatting
│   ├── schemas.py                      # Pydantic v2 models (`SignalResult`, `QualityAudit`, `ForensicReport`, `ModelDiagnostic`)
│   └── video.py                        # v2 video deepfake scaffold (`VideoForensicsPipeline`, timeline schemas)
├── utils/
│   ├── __init__.py
│   ├── image_loader.py                 # Safe upload/URL decoding, EXIF orientation, pixel & size guardrails
│   └── samples.py                      # 1-Click Demo Mode sample loader and synthetic scenario generators
├── eval/
│   ├── __init__.py
│   ├── README.md                       # Dataset setup & perturbation benchmark usage guide
│   ├── benchmark.py                    # Automated 4-condition perturbation evaluator & ROC-AUC reporter
│   └── results/
│       └── benchmark_summary.md        # Latest verified 168-scan benchmark metrics & top errors table
└── tests/
    └── test_engine.py                  # Fast local pytest suite with mocked HF models (20 unit tests)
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

# 3. Install CPU-only runtime dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit application
streamlit run app.py
```

### Running Unit Tests & Robustness Benchmark

`requirements.txt` is kept slim for CPU-only cloud deployment, so install `pytest` once in your local `.venv` before running tests:

```powershell
# Run the fast offline unit test suite (20 tests, mocked HF backbones)
pip install pytest
pytest -v

# Quick synthetic benchmark smoke test (no local dataset needed)
python eval\benchmark.py --synthetic-smoke

# Full 4-condition benchmark on images in eval\data\{real,ai}
python eval\benchmark.py --data-dir eval\data --output-dir eval\results --max-per-class 50
```

> **First-Run Note:** On the first local scan, `Organika/sdxl-detector` and `Ateeqq/ai-vs-human-image-detector` are downloaded automatically from Hugging Face Hub and cached locally; subsequent scans run directly from cache.

---

## Roadmap

- **v2 — Video Deepfake Timeline Analyzer (`engine/video.py`):** Plug `VideoForensicsPipeline` directly into the decoupled `analyze_frame(..., compute_heatmap=False)` entry point for OpenCV (`cv2.VideoCapture`) stride keyframe sampling, container metadata inspection, temporal inter-frame flicker cues, and interactive per-timestamp timeline scoring (`VideoTimelinePoint`, `VideoForensicReport`).
- **Next-Gen Detection Backbones:** Benchmark newer SigLIP/CLIP-based synthetic media detectors to improve pixel-level accuracy on metadata-stripped photorealistic AI renders while keeping memory footprint low.
