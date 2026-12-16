# AI Media Forensics Studio (v1)

An explainable, multi-signal AI-generated image forensics web application built with **Python**, **PyTorch**, **Hugging Face Transformers**, **NumPy/SciPy**, **Pydantic v2**, and **Streamlit** — architected cleanly so v2 video deepfake analysis can reuse the exact single-frame analyzer entry point without refactoring.

---

## Why Multi-Signal Forensics?

Single-number "AI % detectors" break easily when images are resized, cropped, or re-compressed by social platforms. **AI Media Forensics Studio** avoids black-box verdicts by evaluating **three independent verification layers** alongside a **Reliability Guardrail**:

1. **Layer 1 — Multi-Crop 2-Model Visual Ensemble & Gated Attribution (`engine/classifier.py`)**
   - Combines two complementary Vision models (`Organika/sdxl-detector` Swin + `Ateeqq/ai-vs-human-image-detector` SigLIP, with automatic fallback if either is unavailable) across the full resized frame plus up to 5 native-resolution `512×512` crops so high-resolution diffusion micro-textures are preserved.
   - Computes spatial input-gradient saliency maps (`∂(logit_AI - logit_Human) / ∂pixel`) gated by the predicted AI likelihood so near-zero scores do not produce false corner hotspots.

2. **Layer 2 — Asymmetric 2D FFT & High-Pass Noise Residual Audit (`engine/forensics.py`)**
   - Applies a 2D Hann window to compute the log-magnitude 2D FFT spectrum alongside a `3×3` median-subtracted high-pass noise residual check measuring unnatural diffusion smoothness and patch-to-patch noise inconsistency.
   - Scored asymmetrically: anomalies push the AI likelihood up, while a calm `1/f` spectrum contributes neutrally rather than falsely pulling verdicts down to "Human-Made."

3. **Layer 3 — Unified C2PA/XMP/EXIF Provenance & Error Level Analysis (`engine/forensics.py`)**
   - **Error Level Analysis (ELA):** Re-saves the frame in-memory at 90% JPEG quality, measures amplified pixel residuals, and scores localized block divergence for potential splicing or regional editing.
   - **C2PA / XMP / PNG Chunk & EXIF Audit:** Inspects raw bytes, PNG `tEXt`/`iTXt`/`zTXt`/`caBX` boxes, XMP packets, and EXIF metadata (`Pillow` + `exifread`) for `trainedAlgorithmicMedia`, `Made with Google AI`, `SynthID`, `Imagen`, `OpenAI`, `Midjourney`, `ComfyUI`, and other declarations. Triggers an explicit **Provenance Override** (`Likely AI-Generated (Metadata/C2PA Declared)`) when AI provenance is declared, and caps confidence when camera EXIF is missing (`No Strong AI Artifacts Detected (Unverified Origin)`).

4. **Multi-Signal Fusion & Reliability Guardrails (`engine/fusion.py`)**
   - Combines all three layers with reliability-adaptive weights and uncertainty shrinkage so heavily compressed or tiny thumbnails default to **`Inconclusive / Heavily Compressed`** instead of overconfident false positives.
   - Produces a calibrated `0–100%` AI probability, a 3-tier verdict, plain-English reasoning bullets, and an exportable Pydantic v2 `ForensicReport` JSON file.

---

## Project Architecture

```text
ai-media-forensics/
├── app.py                   # Streamlit UI layer & Assurance UX (no ML logic)
├── config.py                # Thresholds, model IDs, fusion weights, reliability rules
├── assets/
│   └── styles.css           # High-contrast, clean forensic studio styling
├── .streamlit/
│   └── config.toml          # Light studio theme matching custom CSS
├── engine/
│   ├── __init__.py
│   ├── schemas.py           # Pydantic v2 models (SignalResult, QualityAudit, ForensicReport)
│   ├── classifier.py        # Cached HF Swin/ViT detector + gradient saliency overlay
│   ├── forensics.py         # 2D FFT spectrum, 90% JPEG ELA, EXIF/C2PA & quality audit
│   ├── fusion.py            # Calibrated multi-signal fusion & plain-English reasoning
│   ├── analyzer.py          # Unified `analyze_frame(image, raw_bytes, progress_callback)`
│   └── video.py             # Documented v2 video deepfake scaffold & timeline aggregation
├── utils/
│   ├── __init__.py
│   ├── image_loader.py      # Safe upload & URL loading, EXIF orientation, RGB normalization
│   └── samples.py           # Built-in 1-Click Demo Mode (3 deterministic test scenarios)
├── tests/
│   └── test_engine.py       # Fast local pytest suite (mocked HF weights)
├── pytest.ini
├── requirements.txt
└── .gitignore
```

---

## Windows PowerShell Setup & Launch

```powershell
# 1. Navigate to the project directory
cd "F:\Python Projects\ai-media-forensics"

# 2. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the fast unit test suite
pytest

# 5. Launch the Forensic Studio UI
streamlit run app.py
```

> **First-Run Note:** On your first image scan inside the UI, `Organika/sdxl-detector` (~350 MB) downloads automatically from Hugging Face and caches locally under `~/.cache/huggingface/hub`. Subsequent scans run directly from cache.

---

## v2 Video Deepfake Roadmap

The core entry point `engine.analyzer.analyze_frame(image, raw_bytes=None, progress_callback=None) -> ForensicReport` is completely decoupled from Streamlit and image I/O. In **v2**, `engine/video.py` (`VideoForensicsPipeline`) plugs directly into `analyze_frame` to deliver:

1. **Keyframe Sampling:** OpenCV (`cv2.VideoCapture`) stride sampling at configurable FPS (`sample_fps`).
2. **Temporal Timeline Aggregation:** Per-timestamp `VideoTimelinePoint` tracking mean/peak AI probability and flagged-frame ratios (already prototyped in `VideoForensicsPipeline.aggregate_frame_reports()`).
3. **Cross-Frame Signals (Planned):** Face-crop tracking, inter-frame optical-flow flicker detection, and audio/lip-sync consistency checks.
