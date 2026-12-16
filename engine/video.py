"""v2 Video Deepfake Forensics Scaffold.

This module defines the forward-compatible interface for v2 video analysis.
Each sampled video keyframe delegates directly to `engine.analyzer.analyze_frame(...)`
without refactoring any v1 scoring, forensic transform, or fusion logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

import config
from engine.analyzer import analyze_frame
from engine.schemas import ForensicReport, VerdictLabel


class VideoTimelinePoint(BaseModel):
    """Per-frame forensic telemetry aligned to a video timestamp."""

    frame_index: int = Field(..., ge=0)
    timestamp_sec: float = Field(..., ge=0.0)
    ai_probability: float = Field(..., ge=0.0, le=100.0)
    verdict: VerdictLabel
    reliability: str
    report: ForensicReport


class VideoForensicReport(BaseModel):
    """Aggregated temporal forensic verdict across sampled video keyframes (v2)."""

    video_source: str
    sample_fps: float = Field(..., gt=0.0)
    frames_analyzed: int = Field(..., ge=1)
    mean_ai_probability: float = Field(..., ge=0.0, le=100.0)
    peak_ai_probability: float = Field(..., ge=0.0, le=100.0)
    flagged_frame_ratio: float = Field(..., ge=0.0, le=1.0)
    overall_verdict: VerdictLabel
    timeline: list[VideoTimelinePoint] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class VideoForensicsPipeline:
    """Scaffold for v2 OpenCV keyframe extraction and temporal score aggregation."""

    def __init__(
        self,
        sample_fps: float = 1.0,
        max_frames: int = 30,
        model_id: str = config.DEFAULT_MODEL_ID,
    ) -> None:
        self.sample_fps = sample_fps
        self.max_frames = max_frames
        self.model_id = model_id

    def sample_keyframes(self, video_path: str | Path) -> list[tuple[int, float, Image.Image]]:
        """Extract evenly spaced RGB keyframes using OpenCV (planned for v2).

        Intended v2 implementation:
            1. Open stream with `cv2.VideoCapture(str(video_path))`.
            2. Compute step interval from native FPS and `self.sample_fps`.
            3. Convert BGR frames to RGB `PIL.Image` up to `self.max_frames`.
            4. Optionally compute frame-to-frame optical flow / audio-lip sync cues.
        """
        raise NotImplementedError(
            "Video keyframe extraction via OpenCV (`cv2.VideoCapture`) is scheduled for v2. "
            "Use `aggregate_frame_reports()` with `engine.analyzer.analyze_frame()` for timeline prototyping."
        )

    def analyze_video(
        self,
        video_path: str | Path,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> VideoForensicReport:
        """Analyze a video file end-to-end by sampling frames into `analyze_frame` (v2)."""
        sampled = self.sample_keyframes(video_path)
        timeline_reports: list[tuple[int, float, ForensicReport]] = []
        total = max(len(sampled), 1)

        for idx, (frame_idx, ts_sec, frame_img) in enumerate(sampled, start=1):
            if progress_callback:
                progress_callback(
                    f"Analyzing keyframe {idx}/{total} ({ts_sec:.1f}s)...",
                    idx / total,
                )
            report = analyze_frame(
                frame_img,
                raw_bytes=None,
                source_label=f"{Path(video_path).name} @ {ts_sec:.1f}s",
                model_id=self.model_id,
                include_visuals=False,
                compute_heatmap=False,
            )
            timeline_reports.append((frame_idx, ts_sec, report))

        return self.aggregate_frame_reports(
            video_source=str(video_path),
            sampled_reports=timeline_reports,
        )

    def aggregate_frame_reports(
        self,
        video_source: str,
        sampled_reports: list[tuple[int, float, ForensicReport]],
    ) -> VideoForensicReport:
        """Aggregate per-frame `ForensicReport` results into a temporal video verdict."""
        if not sampled_reports:
            raise ValueError("Cannot aggregate an empty list of sampled frame reports.")

        probs = np.array([r.ai_probability for _, _, r in sampled_reports], dtype=np.float32)
        mean_ai = round(float(probs.mean()), 1)
        peak_ai = round(float(probs.max()), 1)
        flagged_ratio = round(
            float(
                sum(
                    1
                    for _, _, r in sampled_reports
                    if r.verdict in (
                        "Likely AI-Generated",
                        "Likely AI-Generated (Metadata/C2PA Declared)",
                    )
                )
                / len(sampled_reports)
            ),
            3,
        )

        # Temporal rule: sustained high mean OR localized deepfake spikes across >=20% frames
        if mean_ai >= config.VERDICT_AI_THRESHOLD or (peak_ai >= 82.0 and flagged_ratio >= 0.20):
            overall_verdict: VerdictLabel = "Likely AI-Generated"
        elif mean_ai <= config.VERDICT_HUMAN_THRESHOLD and peak_ai < 60.0:
            overall_verdict = "Likely Human-Made"
        else:
            overall_verdict = "Inconclusive / Heavily Compressed"

        timeline = [
            VideoTimelinePoint(
                frame_index=frame_idx,
                timestamp_sec=round(ts_sec, 2),
                ai_probability=report.ai_probability,
                verdict=report.verdict,
                reliability=report.reliability,
                report=report,
            )
            for frame_idx, ts_sec, report in sampled_reports
        ]

        notes = [
            f"Aggregated {len(sampled_reports)} frames (mean AI {mean_ai:.1f}%, peak {peak_ai:.1f}%).",
            "v2 Roadmap: integrate facial-region tracking, temporal flicker detection, and voice/lip-sync forensics.",
        ]

        return VideoForensicReport(
            video_source=video_source,
            sample_fps=self.sample_fps,
            frames_analyzed=len(sampled_reports),
            mean_ai_probability=mean_ai,
            peak_ai_probability=peak_ai,
            flagged_frame_ratio=flagged_ratio,
            overall_verdict=overall_verdict,
            timeline=timeline,
            notes=notes,
        )
