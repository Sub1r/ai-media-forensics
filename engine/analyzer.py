"""Unified single-frame forensic analyzer designed for both v1 images and v2 video frames."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Callable

from PIL import Image

import config
from engine.classifier import (
    are_ensemble_models_cached,
    is_model_cached,
    predict_with_attribution,
)
from engine.forensics import (
    analyze_ela,
    analyze_fft,
    audit_provenance_and_quality,
)
from engine.fusion import fuse_forensic_signals
from engine.schemas import ForensicReport, ForensicVisuals
from utils.image_loader import normalize_image

ProgressCallback = Callable[[str, float], None]


def _emit_progress(
    callback: ProgressCallback | None,
    message: str,
    progress: float,
) -> None:
    if callback is not None:
        callback(message, max(0.0, min(1.0, progress)))


def analyze_frame(
    image: Image.Image,
    raw_bytes: bytes | None = None,
    progress_callback: ProgressCallback | None = None,
    *,
    source_label: str = "Uploaded Image",
    model_id: str = config.DEFAULT_MODEL_ID,
    include_visuals: bool = True,
    compute_heatmap: bool = True,
) -> ForensicReport:
    """Run full multi-signal forensic analysis on one image or video frame.

    Args:
        image: Input PIL image (RGB/RGBA/grayscale/palette supported).
        raw_bytes: Optional original encoded bytes for EXIF/C2PA/XMP/JPEG quality audit.
        progress_callback: Optional callback `(step_label, progress_0_to_1)` for live UI feedback.
        source_label: Human-readable label describing the image or frame origin.
        model_id: Primary Hugging Face vision model ID (defaults to 2-model ensemble).
        include_visuals: Whether to attach generated heatmap/FFT/ELA PIL images to `report.visuals`.
        compute_heatmap: Whether to compute input-gradient saliency attribution (False skips backprop for fast batch/video scans).

    Returns:
        Structured `ForensicReport` Pydantic v2 model.
    """
    started = time.perf_counter()

    normalized_img = normalize_image(image)

    # Step 1: Check/prepare pretrained vision model ensemble
    cached = (
        are_ensemble_models_cached(config.ENSEMBLE_MODEL_IDS)
        if model_id == config.DEFAULT_MODEL_ID
        else is_model_cached(model_id)
    )
    if cached:
        _emit_progress(progress_callback, "Loading cached vision detector ensemble...", 0.14)
    else:
        _emit_progress(
            progress_callback,
            "Downloading vision detector ensemble weights on first run — this may take a moment...",
            0.14,
        )

    # Step 2: Audit resolution, compression, EXIF, XMP, PNG chunks, and C2PA boxes
    _emit_progress(
        progress_callback,
        "Auditing image resolution, compression, EXIF & C2PA/XMP metadata...",
        0.32,
    )
    quality_audit = audit_provenance_and_quality(normalized_img, raw_bytes=raw_bytes)

    # Step 3: Compute independent non-ML forensic transforms (2D FFT + Noise Residual + ELA)
    _emit_progress(
        progress_callback,
        "Computing 2D FFT spectrum, high-pass noise residual & 90% JPEG ELA...",
        0.54,
    )
    fft_result = analyze_fft(
        normalized_img,
        is_heavily_compressed=quality_audit.is_heavily_compressed,
        is_low_resolution=quality_audit.is_low_resolution,
    )
    ela_result = analyze_ela(normalized_img)

    # Step 4: Run batched multi-crop vision ensemble & optional gradient attribution
    _emit_progress(
        progress_callback,
        (
            "Running batched vision ensemble & generating attribution heatmap..."
            if compute_heatmap
            else "Running batched vision ensemble (fast mode)..."
        ),
        0.78,
    )
    classifier_output = predict_with_attribution(
        normalized_img,
        model_id=model_id,
        compute_heatmap=compute_heatmap,
    )

    # Step 5: Fuse multi-signal evidence into calibrated verdict & reasoning
    _emit_progress(
        progress_callback,
        "Fusing multi-signal verdict & compiling forensic report...",
        0.94,
    )
    fusion_outcome = fuse_forensic_signals(
        classifier_output=classifier_output,
        fft_result=fft_result,
        ela_result=ela_result,
        audit=quality_audit,
    )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    visuals = (
        ForensicVisuals(
            original_image=normalized_img,
            heatmap_image=classifier_output.heatmap_image,
            fft_image=fft_result.spectrum_image,
            ela_image=ela_result.ela_image,
        )
        if include_visuals
        else None
    )

    report = ForensicReport(
        report_id=uuid.uuid4().hex[:12],
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source_label=source_label,
        model_id=classifier_output.model_id,
        verdict=fusion_outcome.verdict,
        friendly_title=fusion_outcome.friendly_title,
        plain_summary=fusion_outcome.plain_summary,
        quick_checks=fusion_outcome.quick_checks,
        ai_probability=fusion_outcome.ai_probability,
        confidence_label=fusion_outcome.confidence_label,
        reliability=quality_audit.reliability,
        quality_audit=quality_audit,
        signals=fusion_outcome.signals,
        model_diagnostics=classifier_output.model_diagnostics,
        ensemble_disagreement=classifier_output.ensemble_disagreement,
        reasoning_bullets=fusion_outcome.reasoning_bullets,
        processing_time_ms=elapsed_ms,
        visuals=visuals,
    )

    _emit_progress(progress_callback, "Forensic analysis complete.", 1.0)
    return report
