"""Independent non-ML forensic checks: 2D FFT, Noise Residual, ELA, and C2PA/EXIF Provenance."""

from __future__ import annotations

import io
import logging
import re
import struct
import zlib
from dataclasses import dataclass
from typing import Any

import exifread
import numpy as np
from PIL import ExifTags, Image
from scipy import fft as scipy_fft
from scipy.ndimage import median_filter

import config
from engine.schemas import (
    ProvenanceState,
    QualityAudit,
    ReliabilityLevel,
    SignalResult,
    SignalStatus,
)

# Standard IJG Annex K Luminance Quantization Table (quality = 50 baseline)
_IJG_STD_LUMA_QTABLE = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float32,
)

_PRIORITY_EXIF_KEYS = (
    "Make",
    "Model",
    "LensModel",
    "Software",
    "DateTimeOriginal",
    "DateTime",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "FocalLength",
    "ColorSpace",
    "ImageDescription",
    "Artist",
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_XMP_BLOCK_RE = re.compile(rb"<x:xmpmeta\b.*?</x:xmpmeta>", re.IGNORECASE | re.DOTALL)
_PRINTABLE_ASCII_RE = re.compile(r"[ -~]{4,}")


@dataclass(frozen=True)
class FFTAnalysisResult:
    """Outputs of 2D FFT spectral and high-pass noise-residual inspection."""

    score: float
    confidence: float
    status: SignalStatus
    summary: str
    spectrum_image: Image.Image
    details: dict[str, Any]


@dataclass(frozen=True)
class ELAAnalysisResult:
    """Outputs of 90%-JPEG Error Level Analysis (ELA)."""

    localized_tampering_score: float
    global_mean_error: float
    hotspot_ratio: float
    block_cv: float
    ela_image: Image.Image
    summary: str
    details: dict[str, Any]


def _apply_spectrum_colormap(norm_2d: np.ndarray) -> np.ndarray:
    """Colorize normalized [0, 1] FFT log-magnitude values (navy -> cyan -> gold -> white)."""
    stops = np.array([0.0, 0.25, 0.52, 0.78, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [8, 13, 36],      # deep space navy
            [16, 115, 168],   # forensic teal-blue
            [245, 158, 11],   # amber
            [239, 68, 68],    # crimson
            [255, 250, 235],  # peak white-gold
        ],
        dtype=np.float32,
    )
    flat = np.clip(norm_2d.ravel(), 0.0, 1.0)
    rgb = np.empty((flat.size, 3), dtype=np.float32)
    for ch in range(3):
        rgb[:, ch] = np.interp(flat, stops, colors[:, ch])
    return rgb.reshape((*norm_2d.shape, 3)).astype(np.uint8)


def _analyze_noise_residual(gray: np.ndarray) -> dict[str, float]:
    """Extract 3x3 median-subtracted high-pass noise residual and score spatial consistency."""
    denoised = median_filter(gray, size=3)
    residual = gray - denoised

    h, w = residual.shape
    grid_y = max(2, min(8, h // 16))
    grid_x = max(2, min(8, w // 16))
    y_edges = np.linspace(0, h, grid_y + 1, dtype=int)
    x_edges = np.linspace(0, w, grid_x + 1, dtype=int)

    patch_stds: list[float] = []
    for yi in range(grid_y):
        for xi in range(grid_x):
            patch = residual[y_edges[yi]:y_edges[yi + 1], x_edges[xi]:x_edges[xi + 1]]
            if patch.size > 0:
                patch_stds.append(float(patch.std()))

    arr = np.asarray(patch_stds, dtype=np.float32)
    mean_std = float(arr.mean())
    p25_std = float(np.percentile(arr, 25))
    p90_std = float(np.percentile(arr, 90))
    patch_cv = float(arr.std() / max(mean_std, 0.15))

    # Diffusion generators often create unnaturally smooth low-noise patches alongside sharp areas
    smoothness_anomaly = float(
        np.clip((config.NOISE_SMOOTHNESS_LOW_THRESHOLD - p25_std) / 0.65, 0.0, 1.0)
    )
    # Strong patch-to-patch noise divergence can indicate synthetic rendering or local splicing
    consistency_anomaly = float(
        np.clip((patch_cv - config.NOISE_CONSISTENCY_CV_THRESHOLD) / 0.85, 0.0, 1.0)
    )
    # Ratio between noisy and smooth regions
    contrast_anomaly = float(
        np.clip(((p90_std / max(p25_std, 0.12)) - 4.5) / 6.0, 0.0, 1.0)
    )

    noise_anomaly = float(
        np.clip(
            0.42 * smoothness_anomaly + 0.35 * consistency_anomaly + 0.23 * contrast_anomaly,
            0.0,
            1.0,
        )
    )
    return {
        "noise_anomaly": round(noise_anomaly, 4),
        "noise_mean_std": round(mean_std, 3),
        "noise_p25_std": round(p25_std, 3),
        "noise_patch_cv": round(patch_cv, 3),
    }


def _resize_gray_max_side(gray_pil: Image.Image, max_side: int) -> Image.Image:
    cur_max = max(gray_pil.size)
    if cur_max <= max_side:
        return gray_pil
    scale = max_side / float(cur_max)
    resized = (
        max(32, int(round(gray_pil.width * scale))),
        max(32, int(round(gray_pil.height * scale))),
    )
    return gray_pil.resize(resized, Image.Resampling.BILINEAR)


def analyze_fft(
    image: Image.Image,
    is_heavily_compressed: bool = False,
    is_low_resolution: bool = False,
) -> FFTAnalysisResult:
    """Compute 2D FFT spectrum (<=768px) and noise residual (<=1024px) in float32."""
    base_gray_pil = image.convert("L")

    # 1. High-pass noise residual on max 1024px float32 grayscale array
    noise_gray_pil = _resize_gray_max_side(base_gray_pil, config.NOISE_MAX_SIDE)
    gray_noise = np.asarray(noise_gray_pil, dtype=np.float32)
    noise_stats = _analyze_noise_residual(gray_noise)
    del gray_noise, noise_gray_pil

    # 2. 2D FFT on max 768px float32 grayscale array (complex64 via scipy.fft)
    fft_gray_pil = _resize_gray_max_side(base_gray_pil, config.FFT_MAX_SIDE)
    gray = np.asarray(fft_gray_pil, dtype=np.float32)
    del base_gray_pil, fft_gray_pil

    h, w = gray.shape
    gray_centered = gray - float(gray.mean())

    # 2D Hann window suppresses border wrap-around discontinuities (+ axis artifacts)
    win_y = np.hanning(h).astype(np.float32)
    win_x = np.hanning(w).astype(np.float32)
    windowed = (gray_centered * (win_y[:, None] * win_x[None, :])).astype(np.float32)

    fft_shift = scipy_fft.fftshift(scipy_fft.fft2(windowed))
    log_mag = np.log1p(np.abs(fft_shift)).astype(np.float32)
    del fft_shift, windowed, gray_centered, gray, win_y, win_x

    # Radial coordinate grid normalized so center = 0 and edge midpoint = 1
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    max_r = max(min(cy, cx), 1.0)
    r_norm = np.sqrt(((yy - cy) / max_r) ** 2 + ((xx - cx) / max_r) ** 2)

    # Radial median profile across 32 bins to detect localized harmonic spikes
    n_bins = 32
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    expected_radial = np.zeros_like(log_mag)
    for i in range(n_bins):
        mask = (r_norm >= bin_edges[i]) & (r_norm < bin_edges[i + 1])
        if mask.any():
            expected_radial[mask] = float(np.median(log_mag[mask]))

    annulus = (r_norm >= config.FFT_DC_EXCLUDE_RATIO) & (r_norm <= 0.78)
    if annulus.any():
        residuals = log_mag[annulus] - expected_radial[annulus]
        res_std = float(residuals.std()) + 1e-6
        z_scores = (residuals - float(residuals.mean())) / res_std
        peak_ratio = float((z_scores > config.FFT_PEAK_ZSCORE_THRESHOLD).mean())
        max_peak_z = float(z_scores.max())
        p999_peak_z = float(np.percentile(z_scores, 99.9))
        del residuals, z_scores
    else:
        peak_ratio = 0.0
        max_peak_z = 0.0
        p999_peak_z = 0.0

    mid_mask = (r_norm >= 0.08) & (r_norm < config.FFT_HIGH_FREQ_RATIO)
    high_mask = (r_norm >= config.FFT_HIGH_FREQ_RATIO) & (r_norm <= 0.85)
    mid_energy = float(log_mag[mid_mask].mean()) if mid_mask.any() else 1.0
    high_energy = float(log_mag[high_mask].mean()) if high_mask.any() else 0.5
    hf_ratio = high_energy / max(mid_energy, 1e-5)
    del expected_radial, annulus, mid_mask, high_mask, r_norm

    # Periodic upsampling checkerboard/grid indicator
    grid_component = float(
        0.55 * np.clip((max_peak_z - 3.2) / 3.0, 0.0, 1.0)
        + 0.25 * np.clip((p999_peak_z - 2.4) / 2.2, 0.0, 1.0)
        + 0.20 * np.clip(peak_ratio / 0.0010, 0.0, 1.0)
    )

    if hf_ratio < 0.48:
        rolloff_component = float(np.clip((0.48 - hf_ratio) / 0.22, 0.0, 1.0))
    elif hf_ratio > 1.12:
        rolloff_component = float(np.clip((hf_ratio - 1.12) / 0.25, 0.0, 1.0))
    else:
        rolloff_component = 0.0

    spectral_anomaly = float(
        np.clip(
            0.85 * max(grid_component, rolloff_component)
            + 0.15 * min(grid_component, rolloff_component),
            0.0,
            1.0,
        )
    )

    noise_anomaly = noise_stats["noise_anomaly"]

    # Combined asymmetric anomaly: baseline starts near neutral (~0.46) and rises on anomalies.
    # Absence of legacy GAN grid spikes never asserts strong proof of human capture.
    combined_anomaly = float(
        np.clip(
            0.72 * max(spectral_anomaly, noise_anomaly)
            + 0.28 * min(spectral_anomaly, noise_anomaly),
            0.0,
            1.0,
        )
    )

    confidence = 0.72
    compression_caveat = False
    if is_heavily_compressed or is_low_resolution:
        compression_caveat = True
        confidence = 0.42 if is_heavily_compressed else 0.52
        dampened = combined_anomaly * 0.50
        score = float(0.48 + 0.46 * dampened)
    else:
        score = float(0.46 + 0.52 * combined_anomaly)

    if compression_caveat and combined_anomaly >= 0.30:
        status: SignalStatus = "Degraded"
        summary = (
            "Spectral or noise-floor irregularities detected, likely distorted by heavy JPEG/resolution "
            "compression artifacts rather than reliable synthesis cues."
        )
    elif score >= 0.72:
        status = "AI Indicators"
        summary = (
            f"Detected significant frequency/noise anomalies (peak Z={max_peak_z:.1f}, "
            f"noise CV={noise_stats['noise_patch_cv']:.2f}) consistent with generative synthesis."
        )
    elif score >= 0.58:
        status = "Suspicious"
        summary = (
            f"Moderate spectral or noise-residual irregularity (HF ratio {hf_ratio:.2f}, "
            f"noise floor p25={noise_stats['noise_p25_std']:.2f}, peak Z={max_peak_z:.1f})."
        )
    else:
        status = "Natural"
        summary = (
            f"Smooth radial 1/f spectrum (HF ratio {hf_ratio:.2f}) and consistent noise residual "
            "(neutral baseline; modern diffusion models rarely produce legacy GAN grids)."
        )

    # Render clear spectrum visualization
    p_low = float(np.percentile(log_mag, 2.0))
    p_high = float(np.percentile(log_mag, 99.7))
    norm_vis = np.clip((log_mag - p_low) / max(p_high - p_low, 1e-6), 0.0, 1.0)
    spec_rgb = _apply_spectrum_colormap(norm_vis)
    spec_img = Image.fromarray(spec_rgb, mode="RGB")
    if min(spec_img.size) < 320:
        scale_up = 320.0 / min(spec_img.size)
        spec_img = spec_img.resize(
            (int(round(spec_img.width * scale_up)), int(round(spec_img.height * scale_up))),
            Image.Resampling.BICUBIC,
        )

    return FFTAnalysisResult(
        score=round(score, 4),
        confidence=round(confidence, 4),
        status=status,
        summary=summary,
        spectrum_image=spec_img,
        details={
            "high_freq_energy_ratio": round(hf_ratio, 4),
            "periodic_peak_ratio": round(peak_ratio, 5),
            "max_peak_zscore": round(max_peak_z, 2),
            "grid_component": round(grid_component, 4),
            "rolloff_component": round(rolloff_component, 4),
            "spectral_anomaly": round(spectral_anomaly, 4),
            **noise_stats,
            "compression_caveat": compression_caveat,
        },
    )


def analyze_ela(image: Image.Image) -> ELAAnalysisResult:
    """Re-save at 90% JPEG quality on a capped RGB copy using int16 diff math."""
    rgb = image.convert("RGB")
    ela_max_side = config.get_ela_max_side()
    if max(rgb.size) > ela_max_side:
        rgb.thumbnail((ela_max_side, ela_max_side), Image.Resampling.BILINEAR)

    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=config.ELA_RESAVE_QUALITY, subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as resaved_pil:
        resaved_arr = np.asarray(resaved_pil.convert("RGB"), dtype=np.int16)

    orig_arr = np.asarray(rgb, dtype=np.int16)
    diff = np.abs(orig_arr - resaved_arr)
    del orig_arr, resaved_arr, buffer, rgb

    pixel_err = diff.mean(axis=2, dtype=np.float32)
    global_mean_error = float(pixel_err.mean())

    h, w = pixel_err.shape
    grid_y = max(2, min(config.ELA_GRID_SIZE, h // 4))
    grid_x = max(2, min(config.ELA_GRID_SIZE, w // 4))

    y_edges = np.linspace(0, h, grid_y + 1, dtype=int)
    x_edges = np.linspace(0, w, grid_x + 1, dtype=int)

    block_means = []
    for yi in range(grid_y):
        for xi in range(grid_x):
            patch = pixel_err[y_edges[yi]:y_edges[yi + 1], x_edges[xi]:x_edges[xi + 1]]
            if patch.size > 0:
                block_means.append(float(patch.mean()))

    block_arr = np.asarray(block_means, dtype=np.float32)
    block_median = float(np.median(block_arr))
    block_p95 = float(np.percentile(block_arr, 95))
    block_max = float(block_arr.max())
    block_mean = float(block_arr.mean())
    block_std = float(block_arr.std())

    hotspot_ratio = block_p95 / max(block_median, 0.35)
    block_cv = block_std / max(block_mean, 0.35)

    ratio_term = float(np.clip((hotspot_ratio - 1.55) / 2.40, 0.0, 1.0))
    cv_term = float(np.clip((block_cv - 0.25) / 0.75, 0.0, 1.0))
    localized_score = float(np.clip(0.58 * ratio_term + 0.42 * cv_term, 0.0, 1.0))

    p99 = float(np.percentile(diff, 99.5))
    adaptive_scale = float(
        np.clip(200.0 / max(p99, 1.0), config.ELA_AMPLIFICATION, 32.0)
    )
    amplified = np.clip(
        diff.astype(np.float32) * adaptive_scale, 0, 255
    ).astype(np.uint8)
    del diff, pixel_err
    ela_img = Image.fromarray(amplified, mode="RGB")
    del amplified

    if localized_score >= 0.58:
        summary = (
            f"Localized ELA hotspots detected (95th/median block ratio {hotspot_ratio:.2f}x), "
            "indicating uneven re-compression or potential regional splicing/editing."
        )
    elif localized_score >= 0.32:
        summary = (
            f"Mild regional error-level variance (ratio {hotspot_ratio:.2f}x); could reflect "
            "high-contrast subject edges or light post-processing."
        )
    else:
        summary = (
            f"Uniform compression residuals across the frame (mean error {global_mean_error:.2f}, "
            f"ratio {hotspot_ratio:.2f}x) with no strong localized splicing hotspots."
        )

    return ELAAnalysisResult(
        localized_tampering_score=round(localized_score, 4),
        global_mean_error=round(global_mean_error, 3),
        hotspot_ratio=round(hotspot_ratio, 3),
        block_cv=round(block_cv, 3),
        ela_image=ela_img,
        summary=summary,
        details={
            "ela_resave_quality": config.ELA_RESAVE_QUALITY,
            "amplification_factor": round(adaptive_scale, 2),
            "global_mean_error": round(global_mean_error, 3),
            "block_median_error": round(block_median, 3),
            "block_p95_error": round(block_p95, 3),
            "block_max_error": round(block_max, 3),
            "hotspot_ratio": round(hotspot_ratio, 3),
            "block_cv": round(block_cv, 3),
        },
    )


def _estimate_jpeg_quality(image: Image.Image, raw_bytes: bytes | None) -> int | None:
    """Estimate original JPEG quality factor (1-100) from luminance quantization table."""
    qtable = getattr(image, "quantization", None)
    if not qtable and raw_bytes:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as raw_img:
                qtable = getattr(raw_img, "quantization", None)
        except Exception:
            qtable = None

    if not qtable or 0 not in qtable:
        return None

    luma_q = np.asarray(qtable[0], dtype=np.float32)
    if luma_q.size != 64:
        return None

    scale_pct = float(np.mean((luma_q * 100.0) / _IJG_STD_LUMA_QTABLE))
    if scale_pct <= 1.5:
        return 100
    if scale_pct < 100.0:
        quality = int(round((200.0 - scale_pct) / 2.0))
    else:
        quality = int(round(5000.0 / scale_pct))
    return int(np.clip(quality, 1, 100))


def _extract_png_chunks(raw_bytes: bytes) -> tuple[dict[str, str], list[str], bool]:
    """Parse PNG tEXt, zTXt, iTXt, and caBX (C2PA/JUMBF) chunks across the entire file."""
    chunks_meta: dict[str, str] = {}
    raw_texts: list[str] = []
    has_cabx_c2pa = False

    if not raw_bytes.startswith(_PNG_SIGNATURE):
        return chunks_meta, raw_texts, has_cabx_c2pa

    pos = len(_PNG_SIGNATURE)
    total = len(raw_bytes)
    while pos + 12 <= total:
        length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        chunk_type_bytes = raw_bytes[pos + 4 : pos + 8]
        chunk_type = chunk_type_bytes.decode("latin-1", errors="replace")
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > total:
            break
        data = raw_bytes[data_start:data_end]
        pos = data_end + 4

        if chunk_type == "tEXt":
            sep = data.find(b"\x00")
            if sep != -1:
                kw = data[:sep].decode("latin-1", errors="replace").strip()
                txt = data[sep + 1 :].decode("utf-8", errors="replace").strip()
                if kw and txt:
                    chunks_meta.setdefault(f"PNG:{kw}", txt[:400])
                    raw_texts.append(f"{kw}: {txt}")

        elif chunk_type == "zTXt":
            sep = data.find(b"\x00")
            if sep != -1 and sep + 2 <= len(data):
                kw = data[:sep].decode("latin-1", errors="replace").strip()
                comp_method = data[sep + 1]
                payload = data[sep + 2 :]
                if comp_method == 0:
                    try:
                        txt = zlib.decompress(payload).decode("utf-8", errors="replace").strip()
                        if kw and txt:
                            chunks_meta.setdefault(f"PNG:{kw}", txt[:400])
                            raw_texts.append(f"{kw}: {txt}")
                    except Exception:
                        pass

        elif chunk_type == "iTXt":
            sep1 = data.find(b"\x00")
            if sep1 != -1 and sep1 + 3 <= len(data):
                kw = data[:sep1].decode("utf-8", errors="replace").strip()
                comp_flag = data[sep1 + 1]
                comp_method = data[sep1 + 2]
                rest = data[sep1 + 3 :]
                # Skip language tag\0 + translated keyword\0
                sep2 = rest.find(b"\x00")
                if sep2 != -1:
                    rest2 = rest[sep2 + 1 :]
                    sep3 = rest2.find(b"\x00")
                    if sep3 != -1:
                        text_bytes = rest2[sep3 + 1 :]
                        if comp_flag == 1 and comp_method == 0:
                            try:
                                text_bytes = zlib.decompress(text_bytes)
                            except Exception:
                                text_bytes = b""
                        txt = text_bytes.decode("utf-8", errors="replace").strip()
                        if kw and txt:
                            chunks_meta.setdefault(f"PNG:{kw}", txt[:400])
                            raw_texts.append(f"{kw}: {txt}")

        elif chunk_type.lower() in ("cabx", "jumb"):
            has_cabx_c2pa = True
            decoded = data.decode("utf-8", errors="ignore")
            ascii_segments = _PRINTABLE_ASCII_RE.findall(decoded)
            if ascii_segments:
                joined = " | ".join(ascii_segments[:30])
                chunks_meta.setdefault(f"C2PA:{chunk_type}", joined[:400])
                raw_texts.extend(ascii_segments)

        elif chunk_type == "IEND":
            break

    return chunks_meta, raw_texts, has_cabx_c2pa


def _extract_xmp_metadata(raw_bytes: bytes | None) -> tuple[dict[str, str], list[str]]:
    """Extract readable fields and text from embedded XMP packets across JPEG/PNG/WEBP."""
    if not raw_bytes:
        return {}, []

    xmp_meta: dict[str, str] = {}
    xmp_texts: list[str] = []
    for match in _XMP_BLOCK_RE.finditer(raw_bytes):
        block = match.group(0).decode("utf-8", errors="ignore")
        xmp_texts.append(block)
        for tag in (
            "CreatorTool",
            "DigitalSourceType",
            "Credit",
            "Software",
            "Description",
            "creator",
        ):
            attr_match = re.search(rf"{tag}\s*=\s*['\"]([^'\"]+)['\"]", block, re.IGNORECASE)
            elem_match = re.search(rf"<[^>]*{tag}[^>]*>([^<]+)</", block, re.IGNORECASE)
            found = attr_match or elem_match
            if found:
                val = found.group(1).strip()
                if val:
                    xmp_meta.setdefault(f"XMP:{tag}", val[:300])
    return xmp_meta, xmp_texts


def _extract_exif_dict(
    image: Image.Image,
    raw_bytes: bytes | None,
) -> tuple[dict[str, str], list[str], bool]:
    """Extract EXIF, PNG chunks (tEXt/zTXt/iTXt/caBX), and XMP metadata fields."""
    extracted: dict[str, str] = {}
    extra_texts: list[str] = []

    # 1. Pillow EXIF tags
    try:
        pil_exif = image.getexif()
        if pil_exif:
            for tag_id, val in pil_exif.items():
                tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
                if tag_name == "MakerNote":
                    continue
                text = str(val).strip()
                if text and len(text) <= 240:
                    extracted[tag_name] = text

            if hasattr(ExifTags, "IFD"):
                try:
                    exif_ifd = pil_exif.get_ifd(ExifTags.IFD.Exif)
                    for sub_id, sub_val in exif_ifd.items():
                        sub_name = str(ExifTags.TAGS.get(sub_id, sub_id))
                        if sub_name == "MakerNote":
                            continue
                        text = str(sub_val).strip()
                        if text and len(text) <= 240:
                            extracted.setdefault(sub_name, text)
                except Exception:
                    pass
    except Exception:
        pass

    # 2. exifread parse when raw bytes are available (suppress noisy PNG warning)
    if raw_bytes:
        try:
            logging.getLogger("exifread").setLevel(logging.CRITICAL)
            tags = exifread.process_file(io.BytesIO(raw_bytes), details=False)
            for key, val in tags.items():
                if key in ("JPEGThumbnail", "TIFFThumbnail") or "MakerNote" in key:
                    continue
                short_key = key.split(" ", 1)[-1]
                text = str(val).strip()
                if text and len(text) <= 240:
                    extracted.setdefault(short_key, text)
        except Exception:
            pass

    # 3. PNG chunks (including zlib-compressed zTXt/iTXt and C2PA caBX boxes)
    png_meta, png_texts, has_cabx = (
        _extract_png_chunks(raw_bytes) if raw_bytes else ({}, [], False)
    )
    extracted.update(png_meta)
    extra_texts.extend(png_texts)

    # 4. XMP packets (JPEG/WEBP/PNG)
    xmp_meta, xmp_texts = _extract_xmp_metadata(raw_bytes)
    for k, v in xmp_meta.items():
        extracted.setdefault(k, v)
    extra_texts.extend(xmp_texts)

    # 5. Pillow info text fields (covers cases where raw_bytes is None)
    for key, val in (image.info or {}).items():
        if key in ("exif", "icc_profile", "transparency") or str(key).startswith("_"):
            continue
        if isinstance(val, (str, int, float)):
            text = str(val).strip()
            if text:
                extracted.setdefault(f"Meta:{key}", text[:300])
                extra_texts.append(f"{key}: {text}")

    ordered: dict[str, str] = {}
    for k in _PRIORITY_EXIF_KEYS:
        if k in extracted:
            ordered[k] = extracted[k]
    for k in sorted(extracted):
        if k not in ordered:
            ordered[k] = extracted[k]
    return ordered, extra_texts, has_cabx


def _detect_c2pa_markers(
    image: Image.Image,
    raw_bytes: bytes | None,
    has_cabx: bool = False,
) -> bool:
    """Check raw file bytes, PNG caBX boxes, or metadata chunks for C2PA / JUMBF markers."""
    if has_cabx:
        return True

    if raw_bytes:
        lower_bytes = raw_bytes.lower()
        if any(token in lower_bytes for token in config.C2PA_MARKER_TOKENS):
            return True

    for key, val in (image.info or {}).items():
        combined = f"{key} {val}".lower().encode("utf-8", errors="ignore")
        if any(token in combined for token in config.C2PA_MARKER_TOKENS):
            return True
    return False


def _detect_ai_provenance_assertions(
    exif_metadata: dict[str, str],
    extra_texts: list[str],
    raw_bytes: bytes | None,
    has_c2pa_markers: bool,
    has_camera_exif: bool,
) -> tuple[list[str], str | None]:
    """Scan all parsed chunks, XMP, C2PA/JUMBF boxes, and raw bytes for AI assertions."""
    corpus_parts: list[str] = []
    for k, v in exif_metadata.items():
        corpus_parts.append(f"{k}: {v}")
    corpus_parts.extend(extra_texts)

    raw_text_utf8 = ""
    raw_text_utf16 = ""
    if raw_bytes:
        raw_text_utf8 = raw_bytes.decode("latin-1", errors="ignore").lower()
        # JUMBF/EXIF occasionally store UTF-16LE strings
        if b"\x00g\x00o\x00o\x00g\x00l\x00e" in raw_bytes.lower() or b"c\x002\x00p\x00a" in raw_bytes.lower():
            raw_text_utf16 = raw_bytes.decode("utf-16-le", errors="ignore").lower()

    parsed_lower = "\n".join(corpus_parts).lower()
    full_lower = f"{parsed_lower}\n{raw_text_utf8}\n{raw_text_utf16}"

    matched: list[str] = []
    seen_lower: set[str] = set()

    def _add_match(label: str) -> None:
        key = label.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            matched.append(label)

    # 1. Explicit AI provenance / generator assertions anywhere in metadata or binary containers
    for token in config.AI_PROVENANCE_ASSERTIONS:
        if token in full_lower:
            _add_match(token)

    # 2. Diffusion parameter prompt markers in PNG/metadata text (e.g., Automatic1111/ComfyUI)
    for k, v in exif_metadata.items():
        kl = k.lower()
        vl = v.lower()
        if kl in ("png:parameters", "meta:parameters", "png:prompt", "png:workflow"):
            if any(marker in vl for marker in ("steps:", "sampler:", "cfg scale:", "class_type")):
                _add_match(f"Diffusion parameters in `{k}`")

    # 3. Contextual tokens (e.g., "Google LLC" inside C2PA/JUMBF without physical camera EXIF)
    if has_c2pa_markers or not has_camera_exif:
        for ctx_token in config.CONTEXTUAL_AI_PROVENANCE_TOKENS:
            if ctx_token in full_lower:
                context_note = f"{ctx_token} (C2PA/metadata)" if has_c2pa_markers else ctx_token
                _add_match(context_note)

    if not matched:
        return [], None

    primary = ", ".join(matched[:4])
    if len(matched) > 4:
        primary += f" (+{len(matched) - 4} more)"
    return matched, primary


def audit_provenance_and_quality(
    image: Image.Image,
    raw_bytes: bytes | None = None,
    original_size: tuple[int, int] | None = None,
) -> QualityAudit:
    """Audit original resolution, compression quality, EXIF provenance, and C2PA/XMP."""
    work_width, work_height = image.size
    if original_size is not None:
        width, height = int(original_size[0]), int(original_size[1])
    elif isinstance((image.info or {}).get("_original_size"), (tuple, list)):
        raw_sz = image.info["_original_size"]
        width, height = int(raw_sz[0]), int(raw_sz[1])
    else:
        width, height = work_width, work_height

    min_dim = min(width, height)
    megapixels = round((width * height) / 1_000_000.0, 2)

    fmt = (image.format or "UNKNOWN").upper()
    if fmt == "UNKNOWN" and raw_bytes:
        if raw_bytes.startswith(b"\xff\xd8\xff"):
            fmt = "JPEG"
        elif raw_bytes.startswith(_PNG_SIGNATURE):
            fmt = "PNG"
        elif raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
            fmt = "WEBP"

    file_size_bytes = len(raw_bytes) if raw_bytes is not None else None
    bits_per_pixel = (
        round((file_size_bytes * 8.0) / float(width * height), 3)
        if file_size_bytes is not None and width > 0 and height > 0
        else None
    )
    est_jpeg_quality = (
        _estimate_jpeg_quality(image, raw_bytes) if fmt in ("JPEG", "JPG") else None
    )

    # Estimate tonal variance on a tiny thumbnail to avoid allocating huge arrays
    entropy_thumb = image.convert("L")
    entropy_thumb.thumbnail((256, 256), Image.Resampling.BILINEAR)
    gray_std = float(np.asarray(entropy_thumb, dtype=np.float32).std())
    del entropy_thumb
    is_low_entropy = gray_std < config.LOW_VARIANCE_STD_THRESHOLD
    is_low_resolution = min_dim < config.MIN_RELIABLE_DIMENSION

    is_heavily_compressed = bool(
        (est_jpeg_quality is not None and est_jpeg_quality < config.LOW_JPEG_QUALITY_THRESHOLD)
        or (
            fmt in ("JPEG", "JPG", "WEBP")
            and bits_per_pixel is not None
            and bits_per_pixel < config.LOW_BPP_THRESHOLD
        )
    )

    exif_metadata, extra_texts, has_cabx = _extract_exif_dict(image, raw_bytes)
    camera_make = exif_metadata.get("Make")
    camera_model = exif_metadata.get("Model")
    software_tag = (
        exif_metadata.get("Software")
        or exif_metadata.get("PNG:Software")
        or exif_metadata.get("Meta:Software")
        or exif_metadata.get("XMP:CreatorTool")
    )

    photographic_tags = (
        "ExposureTime",
        "FNumber",
        "ISOSpeedRatings",
        "FocalLength",
        "DateTimeOriginal",
        "LensModel",
    )
    has_photo_settings = any(k in exif_metadata for k in photographic_tags)
    has_camera_exif = bool(
        (camera_make or camera_model)
        and (has_photo_settings or len(exif_metadata) >= 3)
    )

    has_c2pa_markers = _detect_c2pa_markers(image, raw_bytes, has_cabx=has_cabx)
    c2pa_assertions, ai_software_signature = _detect_ai_provenance_assertions(
        exif_metadata=exif_metadata,
        extra_texts=extra_texts,
        raw_bytes=raw_bytes,
        has_c2pa_markers=has_c2pa_markers,
        has_camera_exif=has_camera_exif,
    )

    # Clear camera flag if AI provenance explicitly overrides metadata
    if c2pa_assertions:
        provenance_state: ProvenanceState = "AI Provenance Declared"
    elif has_camera_exif:
        provenance_state = "Camera Provenance Present"
    else:
        provenance_state = "Unverified / Stripped Metadata"

    warnings: list[str] = []
    if is_low_resolution:
        warnings.append(
            f"Low image resolution ({width}x{height}px; min side < {config.MIN_RELIABLE_DIMENSION}px). "
            "Fine texture and frequency cues are degraded."
        )
    elif min_dim < config.MEDIUM_RELIABLE_DIMENSION:
        warnings.append(
            f"Moderate image resolution ({width}x{height}px; < {config.MEDIUM_RELIABLE_DIMENSION}px). "
            "Subtle pixel-level forensic signals have reduced sensitivity."
        )

    if est_jpeg_quality is not None and est_jpeg_quality < config.LOW_JPEG_QUALITY_THRESHOLD:
        warnings.append(
            f"Heavy JPEG compression detected (estimated quality ~{est_jpeg_quality}/100). "
            "Quantization artifacts can mask natural sensor noise or mimic synthetic grids."
        )
    elif est_jpeg_quality is not None and est_jpeg_quality < config.MEDIUM_JPEG_QUALITY_THRESHOLD:
        warnings.append(
            f"Noticeable JPEG re-compression detected (estimated quality ~{est_jpeg_quality}/100)."
        )

    if (
        fmt in ("JPEG", "JPG", "WEBP")
        and bits_per_pixel is not None
        and bits_per_pixel < config.LOW_BPP_THRESHOLD
    ):
        warnings.append(
            f"Very low bit density ({bits_per_pixel:.2f} bits/pixel), typical of aggressive social-media re-encoding."
        )

    if is_low_entropy:
        warnings.append(
            "Image has extremely low tonal variance (near-flat or blank regions); neural and FFT cues may be unreliable."
        )

    if is_low_resolution or is_heavily_compressed or is_low_entropy:
        reliability: ReliabilityLevel = "Low"
    elif (
        min_dim < config.MEDIUM_RELIABLE_DIMENSION
        or (est_jpeg_quality is not None and est_jpeg_quality < config.MEDIUM_JPEG_QUALITY_THRESHOLD)
        or (
            fmt in ("JPEG", "JPG", "WEBP")
            and bits_per_pixel is not None
            and bits_per_pixel < config.MEDIUM_BPP_THRESHOLD
        )
    ):
        reliability = "Medium"
    else:
        reliability = "High"

    return QualityAudit(
        width=width,
        height=height,
        original_width=width,
        original_height=height,
        working_width=work_width,
        working_height=work_height,
        megapixels=megapixels,
        format=fmt,
        color_mode=image.mode,
        file_size_bytes=file_size_bytes,
        bits_per_pixel=bits_per_pixel,
        estimated_jpeg_quality=est_jpeg_quality,
        is_low_resolution=is_low_resolution,
        is_heavily_compressed=is_heavily_compressed,
        is_low_entropy=is_low_entropy,
        reliability=reliability,
        warnings=warnings,
        exif_metadata=exif_metadata,
        camera_make=camera_make,
        camera_model=camera_model,
        software_tag=software_tag,
        has_camera_exif=has_camera_exif,
        has_c2pa_markers=has_c2pa_markers,
        provenance_state=provenance_state,
        c2pa_assertions=c2pa_assertions,
        ai_software_signature=ai_software_signature,
    )


def build_provenance_ela_signal(
    audit: QualityAudit,
    ela_result: ELAAnalysisResult,
    weight: float,
) -> SignalResult:
    """Synthesize unified C2PA/EXIF Provenance state + ELA into a single SignalResult."""
    if audit.provenance_state == "AI Provenance Declared":
        score = max(config.PROVENANCE_AI_SCORE, 0.96)
        confidence = 0.98
        status: SignalStatus = "AI Indicators"
        assertions_str = ", ".join(audit.c2pa_assertions[:4]) or (
            audit.ai_software_signature or "AI generation metadata"
        )
        c2pa_prefix = "C2PA/JUMBF and " if audit.has_c2pa_markers else ""
        summary = (
            f"AI Provenance Declared ({c2pa_prefix}metadata assertions matched: {assertions_str}). "
            f"{ela_result.summary}"
        )
    elif audit.provenance_state == "Camera Provenance Present":
        if ela_result.hotspot_ratio <= config.ELA_UNVERIFIED_HOTSPOT_RATIO_THRESHOLD:
            score = 0.18
            status = "Natural"
            summary_tail = (
                f"uniform 90%-JPEG ELA residuals (hotspot ratio {ela_result.hotspot_ratio:.2f}x)."
            )
        else:
            score = float(np.clip(0.20 + 0.45 * ela_result.localized_tampering_score, 0.20, 0.78))
            status = "Suspicious"
            summary_tail = ela_result.summary
        confidence = 0.78 if audit.reliability != "Low" else 0.50
        cam_label = " ".join(x for x in (audit.camera_make, audit.camera_model) if x)
        c2pa_note = " C2PA/JUMBF markers also present." if audit.has_c2pa_markers else ""
        summary = (
            f"Camera Provenance Present ({cam_label}) with {summary_tail}{c2pa_note}"
            if status == "Natural"
            else f"Camera EXIF ({cam_label}) present, but {summary_tail}"
        )
    else:
        # Unverified / Stripped Metadata -> strictly 50.0% neutral unless strict ELA splicing (ratio > 2.6x)
        has_strict_ela_splice = (
            ela_result.hotspot_ratio > config.ELA_UNVERIFIED_HOTSPOT_RATIO_THRESHOLD
        )
        if has_strict_ela_splice:
            score = float(np.clip(0.50 + 0.35 * ela_result.localized_tampering_score, 0.50, 0.90))
            status = "Suspicious"
            c2pa_note = (
                "C2PA/JUMBF container markers present without explicit AI/camera declaration; "
                if audit.has_c2pa_markers
                else "Unverified / Stripped Metadata; "
            )
            summary = f"{c2pa_note}{ela_result.summary}"
        else:
            score = 0.50
            if audit.reliability == "Low":
                status = "Degraded"
                summary = (
                    "Unverified / Stripped Metadata (typical of social/stock downloads) with low image quality "
                    f"and no strong ELA splicing (hotspot ratio {ela_result.hotspot_ratio:.2f}x; neutral 50% baseline)."
                )
            elif audit.has_c2pa_markers:
                status = "Mixed"
                summary = (
                    "C2PA/JUMBF markers detected without explicit AI or camera declaration; "
                    f"no localized ELA splicing (hotspot ratio {ela_result.hotspot_ratio:.2f}x; neutral 50% baseline)."
                )
            else:
                status = "Mixed"
                summary = (
                    "Unverified / Stripped Metadata (typical for WhatsApp, stock, or social downloads) "
                    f"with no localized ELA splicing (hotspot ratio {ela_result.hotspot_ratio:.2f}x; neutral 50% baseline)."
                )
        confidence = 0.52 if audit.reliability != "Low" else 0.40

    return SignalResult(
        name="Provenance & ELA",
        score=round(score, 4),
        confidence=round(confidence, 4),
        weight=round(weight, 4),
        status=status,
        summary=summary,
        details={
            "provenance_state": audit.provenance_state,
            "has_camera_exif": audit.has_camera_exif,
            "camera": " ".join(x for x in (audit.camera_make, audit.camera_model) if x) or None,
            "has_c2pa_markers": audit.has_c2pa_markers,
            "c2pa_assertions": audit.c2pa_assertions,
            "ai_software_signature": audit.ai_software_signature,
            **ela_result.details,
        },
    )
