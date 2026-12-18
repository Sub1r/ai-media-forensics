"""Pydantic v2 schemas for structured forensic audit reports."""

from __future__ import annotations

from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

ReliabilityLevel = Literal["High", "Medium", "Low"]
ProvenanceState = Literal[
    "AI Provenance Declared",
    "Camera Provenance Present",
    "Unverified / Stripped Metadata",
]
VerdictLabel = Literal[
    "Likely Human-Made",
    "No Strong AI Artifacts Detected (Unverified Origin)",
    "Inconclusive / Conflicting Signals",
    "Inconclusive / Mixed Signals",
    "Inconclusive / Re-Compressed Media",
    "Inconclusive / Heavily Compressed",
    "Likely AI-Generated",
    "Likely AI-Generated (Metadata/C2PA Declared)",
]
SignalStatus = Literal["Natural", "Mixed", "Suspicious", "AI Indicators", "Degraded"]
ConfidenceLabel = Literal["High", "Medium", "Low"]


class SignalResult(BaseModel):
    """Normalized forensic output from one independent verification layer."""

    name: str = Field(..., min_length=1, description="Human-readable signal layer name.")
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized anomaly/AI likelihood score in [0.0, 1.0].",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Signal reliability/certainty given input quality in [0.0, 1.0].",
    )
    weight: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Effective fusion weight applied to this signal.",
    )
    status: SignalStatus = Field(..., description="Categorical status badge for UI cards.")
    summary: str = Field(..., min_length=1, description="Plain-English finding summary.")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Quantitative metrics and sub-signal telemetry.",
    )


class QualityAudit(BaseModel):
    """Image resolution, compression, and metadata provenance assessment."""

    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    original_width: int | None = Field(default=None, gt=0)
    original_height: int | None = Field(default=None, gt=0)
    working_width: int | None = Field(default=None, gt=0)
    working_height: int | None = Field(default=None, gt=0)
    megapixels: float = Field(..., ge=0.0)
    format: str = Field(default="UNKNOWN")
    color_mode: str = Field(default="RGB")
    file_size_bytes: int | None = Field(default=None, ge=0)
    bits_per_pixel: float | None = Field(default=None, ge=0.0)
    estimated_jpeg_quality: int | None = Field(default=None, ge=1, le=100)
    is_low_resolution: bool = False
    is_heavily_compressed: bool = False
    is_low_entropy: bool = False
    reliability: ReliabilityLevel = "High"
    warnings: list[str] = Field(default_factory=list)
    exif_metadata: dict[str, str] = Field(default_factory=dict)
    camera_make: str | None = None
    camera_model: str | None = None
    software_tag: str | None = None
    has_camera_exif: bool = False
    has_c2pa_markers: bool = False
    provenance_state: ProvenanceState = "Unverified / Stripped Metadata"
    c2pa_assertions: list[str] = Field(default_factory=list)
    ai_software_signature: str | None = None


class ModelDiagnostic(BaseModel):
    """Per-backbone inference diagnostics across full frame and inner crops."""

    model_id: str = Field(..., min_length=1)
    ai_label: str = Field(
        default="",
        description="Resolved index and label mapped to the AI class (e.g. '0:ai').",
    )
    full_frame_prob: float = Field(..., ge=0.0, le=1.0)
    crop_median_prob: float = Field(..., ge=0.0, le=1.0)
    final_prob: float = Field(..., ge=0.0, le=1.0)


class QuickCheckItem(BaseModel):
    """Plain-English status summary for one consumer-facing quick-check pill."""

    category: str = Field(..., min_length=1)
    status: Literal["good", "neutral", "warn"]
    label: str = Field(..., min_length=1)


class ForensicVisuals(BaseModel):
    """Non-serialized visual proof artifacts generated during analysis."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    original_image: Image.Image | None = None
    heatmap_image: Image.Image | None = None
    fft_image: Image.Image | None = None
    ela_image: Image.Image | None = None


class ForensicReport(BaseModel):
    """Top-level structured verdict and multi-signal explanation report."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    report_id: str = Field(..., min_length=1)
    timestamp_utc: str = Field(..., min_length=1)
    schema_version: str = Field(default="1.1")
    source_label: str = Field(default="Uploaded Image")
    model_id: str = Field(..., min_length=1)
    verdict: VerdictLabel
    friendly_title: str = Field(default="")
    plain_summary: str = Field(default="")
    quick_checks: list[QuickCheckItem] = Field(default_factory=list)
    ai_probability: float = Field(..., ge=0.0, le=100.0)
    confidence_label: ConfidenceLabel
    reliability: ReliabilityLevel
    quality_audit: QualityAudit
    signals: list[SignalResult] = Field(..., min_length=3)
    model_diagnostics: list[ModelDiagnostic] = Field(default_factory=list)
    ensemble_disagreement: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning_bullets: list[str] = Field(..., min_length=1)
    processing_time_ms: float = Field(..., ge=0.0)
    visuals: ForensicVisuals | None = Field(default=None, exclude=True)
