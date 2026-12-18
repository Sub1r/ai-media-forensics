"""Central configuration, model identifiers, thresholds, and reliability rules."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_TITLE = "AI Media Forensics Studio"
APP_SUBTITLE = (
    "Explainable multi-signal visual verification combining a multi-crop vision ensemble, "
    "frequency & noise-residual analysis, and C2PA/EXIF provenance."
)
APP_VERSION = "1.1.0"

# Pretrained Hugging Face Vision Detector Ensemble
DEFAULT_MODEL_ID = "s-gehring/detectra-openfake"
ONNX_MODEL_ID = DEFAULT_MODEL_ID
ONNX_MODEL_FILENAME = "model.onnx"
SECONDARY_MODEL_ID = "Ateeqq/ai-vs-human-image-detector"
ENSEMBLE_MODEL_IDS: tuple[str, ...] = (DEFAULT_MODEL_ID, SECONDARY_MODEL_ID)
CLOUD_LOW_MEMORY_MODEL_ID = DEFAULT_MODEL_ID
CLOUD_MINI_BATCH_SIZE = 2
MODEL_WEIGHTS: dict[str, float] = {
    DEFAULT_MODEL_ID: 0.75,
    SECONDARY_MODEL_ID: 0.25,
}
ENSEMBLE_BASE_WEIGHTS = MODEL_WEIGHTS
PRIMARY_HIGH_AI_THRESHOLD = 0.85
PRIMARY_OVERRIDE_WEIGHT = 0.90

# s-gehring/detectra-openfake ONNX preprocessing & Platt-scaling parameters (per model card)
ONNX_RESIZE_SHORT_SIDE = 440
ONNX_CROP_SIZE = 384
ONNX_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
ONNX_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
ONNX_PLATT_SLOPE = 0.552
ONNX_PLATT_INTERCEPT = 0.1933


def is_cloud_low_memory() -> bool:
    """Detect Streamlit Cloud or explicit CLOUD_LOW_MEMORY flag for ~1 GB RAM safety."""
    env_flag = os.getenv("CLOUD_LOW_MEMORY", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True
    if env_flag in ("0", "false", "no", "off"):
        return False
    if os.getenv("STREAMLIT_SHARING_MODE"):
        return True
    if sys.platform.startswith("linux") and Path("/mount/src").exists():
        return True
    return False


def get_active_model_ids() -> tuple[str, ...]:
    """Return the active Hugging Face detector IDs for the current runtime memory profile."""
    if is_cloud_low_memory():
        return (CLOUD_LOW_MEMORY_MODEL_ID,)
    return ENSEMBLE_MODEL_IDS


def get_model_cache_check_filename(model_id: str) -> str:
    """Return the Hugging Face filename to probe when checking local cache presence."""
    return ONNX_MODEL_FILENAME if model_id == ONNX_MODEL_ID else "config.json"

MODEL_INPUT_SIZE: tuple[int, int] = (224, 224)
MULTI_CROP_SIZE = 512
MULTI_CROP_MIN_DIMENSION = 320
INNER_CROP_BORDER_MARGIN_RATIO = 0.08
ENSEMBLE_DISAGREEMENT_THRESHOLD = 0.30
ENSEMBLE_EXTREME_DISAGREEMENT_THRESHOLD = 0.60
ENSEMBLE_OPPOSING_HIGH_THRESHOLD = 0.58
ENSEMBLE_OPPOSING_LOW_THRESHOLD = 0.40
ENSEMBLE_LOW_AI_CONSENSUS_MAX = 0.55
ENSEMBLE_AGREEMENT_MAX_DISAGREEMENT = 0.20

AI_LABEL_KEYWORDS: tuple[str, ...] = (
    "ai",
    "artificial",
    "fake",
    "synthetic",
    "generated",
    "ai_generated",
    "ai-generated",
    "deepfake",
)
HUMAN_LABEL_KEYWORDS: tuple[str, ...] = (
    "hum",
    "human",
    "real",
    "natural",
    "authentic",
    "camera",
    "real_image",
)

# Image upload & URL retrieval limits
SUPPORTED_EXTENSIONS: tuple[str, ...] = ("jpg", "jpeg", "png", "webp")
MAX_IMAGE_SIZE_MB = 20
MAX_IMAGE_SIZE_BYTES = MAX_IMAGE_SIZE_MB * 1024 * 1024
MAX_DECOMPRESSION_PIXELS = 85_000_000
URL_TIMEOUT_SECONDS = 15

# Resolution & memory caps (cloud ~1 GB RAM vs. local)
WORKING_MAX_SIDE_CLOUD = 1440
WORKING_MAX_SIDE_LOCAL = 2400
FFT_MAX_SIDE = 768
NOISE_MAX_SIDE = 1024
ELA_MAX_SIDE_CLOUD = 1024
ELA_MAX_SIDE_LOCAL = 1600
VISUAL_MAX_SIDE_CLOUD = 960
VISUAL_MAX_SIDE_LOCAL = 1280


def get_working_max_side() -> int:
    return WORKING_MAX_SIDE_CLOUD if is_cloud_low_memory() else WORKING_MAX_SIDE_LOCAL


def get_ela_max_side() -> int:
    return ELA_MAX_SIDE_CLOUD if is_cloud_low_memory() else ELA_MAX_SIDE_LOCAL


def get_visual_max_side() -> int:
    return VISUAL_MAX_SIDE_CLOUD if is_cloud_low_memory() else VISUAL_MAX_SIDE_LOCAL

# Quality & Reliability Guardrail Thresholds
MIN_RELIABLE_DIMENSION = 256
MEDIUM_RELIABLE_DIMENSION = 512
LOW_JPEG_QUALITY_THRESHOLD = 65
MEDIUM_JPEG_QUALITY_THRESHOLD = 80
LOW_BPP_THRESHOLD = 0.35
MEDIUM_BPP_THRESHOLD = 0.75
LOW_VARIANCE_STD_THRESHOLD = 8.0

# Error Level Analysis (ELA) parameters
ELA_RESAVE_QUALITY = 90
ELA_AMPLIFICATION = 18.0
ELA_GRID_SIZE = 8
ELA_UNVERIFIED_HOTSPOT_RATIO_THRESHOLD = 2.6

# 2D Fast Fourier Transform (FFT) & High-Pass Noise Residual parameters
FFT_DC_EXCLUDE_RATIO = 0.10
FFT_HIGH_FREQ_RATIO = 0.28
FFT_PEAK_ZSCORE_THRESHOLD = 3.5
NOISE_SMOOTHNESS_LOW_THRESHOLD = 0.85
NOISE_CONSISTENCY_CV_THRESHOLD = 0.55

# Explicit C2PA / XMP / PNG AI Provenance Assertions (case-insensitive)
AI_PROVENANCE_ASSERTIONS: tuple[str, ...] = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "c2pa.ai_generative_training",
    "made with google ai",
    "synthid",
    "imagen",
    "openai",
    "dall-e",
    "dall\u00b7e",
    "dalle",
    "midjourney",
    "adobe firefly",
    "firefly",
    "stable diffusion",
    "sdxl",
    "comfyui",
    "automatic1111",
    "invokeai",
    "novelai",
    "leonardo.ai",
    "ideogram",
    "bing image creator",
    "gpt-4o",
)

# Tokens that declare AI provenance when found in C2PA/JUMBF/XMP/Software without camera EXIF
CONTEXTUAL_AI_PROVENANCE_TOKENS: tuple[str, ...] = (
    "google llc",
    "google ai",
    "flux",
)

# Kept for backwards-compatible imports
AI_SOFTWARE_KEYWORDS: tuple[str, ...] = AI_PROVENANCE_ASSERTIONS + ("flux",)

C2PA_MARKER_TOKENS: tuple[bytes, ...] = (
    b"c2pa",
    b"jumb",
    b"jumbf",
    b"cabx",
    b"c2pa.claim",
    b"c2pa.assertions",
    b"content credentials",
    b"dcterms:provenance",
    b"trainedalgorithmicmedia",
)

# Multi-signal fusion weights (neural, frequency_noise, provenance_ela) by reliability tier
FUSION_WEIGHTS_BY_RELIABILITY: dict[str, dict[str, float]] = {
    "High": {"neural": 0.62, "frequency": 0.20, "provenance_ela": 0.18},
    "Medium": {"neural": 0.60, "frequency": 0.20, "provenance_ela": 0.20},
    "Low": {"neural": 0.54, "frequency": 0.22, "provenance_ela": 0.24},
}
UNVERIFIED_PROVENANCE_MAX_WEIGHT = 0.05

# Calibration shrinkage toward 0.50 uncertainty when forensic signals are degraded
RELIABILITY_SHRINKAGE: dict[str, float] = {
    "High": 1.00,
    "Medium": 0.96,
    "Low": 0.65,
}

# Reliability-Aware & Provenance-Override Verdict Thresholds (0-100%)
PROVENANCE_AI_SCORE = 0.98
PROVENANCE_OVERRIDE_MIN_PROBABILITY = 96.0
HIGH_REL_AI_THRESHOLD = 72.0
HIGH_REL_HUMAN_THRESHOLD = 35.0
DEGRADED_REL_AI_THRESHOLD = 82.0
DEGRADED_REL_HUMAN_THRESHOLD = 30.0
LOW_REL_DECISIVE_HUMAN_THRESHOLD = 18.0
VERDICT_AI_THRESHOLD = HIGH_REL_AI_THRESHOLD
VERDICT_HUMAN_THRESHOLD = HIGH_REL_HUMAN_THRESHOLD
SIGNAL_DISAGREEMENT_STD_THRESHOLD = 0.28
