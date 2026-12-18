"""Comprehensive fast unit tests for the AI Media Forensics Studio engine."""

from __future__ import annotations

import ast
import io
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

import config
from engine import classifier, forensics
from engine.analyzer import analyze_frame
from engine.fusion import fuse_forensic_signals
from engine.schemas import ForensicReport, ModelDiagnostic, QualityAudit
from engine.video import VideoForensicReport, VideoForensicsPipeline
from utils.image_loader import (
    ImageLoadError,
    load_image_from_bytes,
    load_image_from_url,
    normalize_image,
)
from utils.samples import DEMO_SAMPLE_SPECS, get_demo_sample


class _DummyVisionModel(nn.Module):
    """Tiny differentiable PyTorch module mimicking Hugging Face image classifier output."""

    def __init__(
        self,
        ai_logit: float = 2.0,
        human_logit: float = -1.0,
        id2label: dict[int, str] | None = None,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(id2label=id2label or {0: "artificial", 1: "human"})
        self.conv = nn.Conv2d(3, 2, kernel_size=3, padding=1)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, 1, 1] = 0.05
            self.conv.weight[1, 2, 1, 1] = 0.05
            self.conv.bias.copy_(torch.tensor([ai_logit, human_logit], dtype=torch.float32))

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        pooled = self.conv(pixel_values).mean(dim=(2, 3))
        return SimpleNamespace(logits=pooled)


class _DummyProcessor:
    def __call__(
        self,
        images: Image.Image | list[Image.Image],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        img_list = images if isinstance(images, list) else [images]
        tensors = []
        for img in img_list:
            arr = np.asarray(img.resize((64, 64)), dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        return {"pixel_values": torch.stack(tensors, dim=0)}


def _make_dummy_bundle(
    ai_logit: float = 2.0,
    human_logit: float = -1.0,
    model_id: str = "mock/sdxl-detector",
    id2label: dict[int, str] | None = None,
) -> classifier.DetectorBundle:
    model = _DummyVisionModel(
        ai_logit=ai_logit, human_logit=human_logit, id2label=id2label
    )
    model.eval()
    return classifier.DetectorBundle(
        model_id=model_id,
        processor=_DummyProcessor(),
        model=model,
        device="cpu",
    )


def _make_natural_test_image(width: int = 512, height: int = 512) -> Image.Image:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = 110.0 + 40.0 * np.sin(xx / 45.0) + 35.0 * np.cos(yy / 55.0)
    noise = rng.normal(0.0, 5.0, size=(height, width, 3)).astype(np.float32)
    rgb = np.clip(base[..., None] + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _build_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _inject_png_chunks(png_bytes: bytes, extra_chunks: list[tuple[bytes, bytes]]) -> bytes:
    iend_marker = b"\x00\x00\x00\x00IEND\xaeB`\x82"
    assert png_bytes.endswith(iend_marker)
    body = png_bytes[: -len(iend_marker)]
    injected = b"".join(_build_png_chunk(ctype, cdata) for ctype, cdata in extra_chunks)
    return body + injected + iend_marker


def test_normalize_image_handles_rgb_rgba_grayscale_palette_and_exif_orientation() -> None:
    # Transparent RGBA/LA/P pixels must composite over neutral gray (128, 128, 128)
    rgba = Image.new("RGBA", (64, 64), (200, 50, 50, 0))
    norm_rgba = normalize_image(rgba)
    assert norm_rgba.mode == "RGB"
    assert norm_rgba.getpixel((10, 10)) == (128, 128, 128)

    la = Image.new("LA", (32, 32), (240, 0))
    norm_la = normalize_image(la)
    assert norm_la.mode == "RGB"
    assert norm_la.getpixel((5, 5)) == (128, 128, 128)

    gray = Image.new("L", (64, 64), 120)
    norm_gray = normalize_image(gray)
    assert norm_gray.mode == "RGB"
    assert norm_gray.getpixel((0, 0)) == (120, 120, 120)

    pal = Image.new("P", (32, 32), 0)
    pal.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
    pal.info["transparency"] = 0
    norm_pal = normalize_image(pal)
    assert norm_pal.mode == "RGB"
    assert norm_pal.getpixel((5, 5)) == (128, 128, 128)

    cmyk = Image.new("CMYK", (32, 32), (0, 255, 255, 0))
    norm_cmyk = normalize_image(cmyk)
    assert norm_cmyk.mode == "RGB"
    r, g, b = norm_cmyk.getpixel((5, 5))
    assert r > 200 and g < 30 and b < 30

    # Animated GIF upload selects frame 0 cleanly
    f0 = Image.new("RGB", (32, 32), (210, 20, 20))
    f1 = Image.new("RGB", (32, 32), (20, 210, 20))
    gif_buf = io.BytesIO()
    f0.save(gif_buf, format="GIF", save_all=True, append_images=[f1], duration=100, loop=0)
    loaded_gif = load_image_from_bytes(gif_buf.getvalue(), source_label="anim.gif")
    assert loaded_gif.image.mode == "RGB"
    assert loaded_gif.detected_format == "GIF"
    gr, gg, gb = loaded_gif.image.getpixel((8, 8))
    assert gr > 180 and gg < 50

    # EXIF Orientation=6 transposes 80x40 JPEG upright (40x80), preserves raw_bytes EXIF, and stays upright
    rect = Image.new("RGB", (80, 40), (10, 120, 200))
    exif = Image.Exif()
    exif[0x010F] = "Apple"
    exif[0x0112] = 6
    buf = io.BytesIO()
    rect.save(buf, format="JPEG", exif=exif.tobytes())
    loaded = load_image_from_bytes(buf.getvalue(), source_label="rotated.jpg")
    assert loaded.image.size == (40, 80)
    assert loaded.original_size == (40, 80)
    assert loaded.detected_format == "JPEG"
    assert normalize_image(loaded.image).size == (40, 80)
    assert b"Apple" in loaded.raw_bytes


def test_image_loader_rejects_corrupt_bytes_and_unsafe_urls() -> None:
    with pytest.raises(ImageLoadError):
        load_image_from_bytes(b"")

    with pytest.raises(ImageLoadError):
        load_image_from_bytes(b"not-an-image-at-all")

    with pytest.raises(ImageLoadError):
        load_image_from_url("file:///etc/passwd")

    with pytest.raises(ImageLoadError):
        load_image_from_url("ftp://example.com/photo.jpg")

    with pytest.raises(ImageLoadError):
        load_image_from_url("   ")


def test_fft_and_noise_residual_detect_periodic_grid_and_diffusion_smoothness() -> None:
    natural = _make_natural_test_image(512, 512)
    natural_fft = forensics.analyze_fft(natural)
    assert natural_fft.spectrum_image.mode == "RGB"
    assert min(natural_fft.spectrum_image.size) >= 320
    assert 0.40 <= natural_fft.score <= 0.55

    arr = np.asarray(natural, dtype=np.float32)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    grid = 22.0 * np.cos(2.0 * np.pi * xx / 8.0) * np.cos(2.0 * np.pi * yy / 8.0)
    synthetic = Image.fromarray(np.clip(arr + grid[..., None], 0, 255).astype(np.uint8))

    grid_fft = forensics.analyze_fft(synthetic)
    assert grid_fft.details["max_peak_zscore"] > natural_fft.details["max_peak_zscore"]
    assert grid_fft.score > natural_fft.score

    smooth_grad = np.tile(np.linspace(40, 210, 512, dtype=np.float32), (512, 1))
    smooth_rgb = np.stack([smooth_grad, smooth_grad * 0.8, 220.0 - smooth_grad * 0.4], axis=-1)
    smooth_img = Image.fromarray(np.clip(smooth_rgb, 0, 255).astype(np.uint8), mode="RGB")
    smooth_fft = forensics.analyze_fft(smooth_img)
    assert smooth_fft.details["noise_anomaly"] > natural_fft.details["noise_anomaly"]


def test_ela_detects_localized_splice_vs_uniform_image() -> None:
    base = _make_natural_test_image(512, 512)
    buf = io.BytesIO()
    base.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    uniform_img = Image.open(buf).convert("RGB")
    uniform_ela = forensics.analyze_ela(uniform_img)
    assert uniform_ela.ela_image.size == (512, 512)
    assert uniform_ela.ela_image.mode == "RGB"

    flat = Image.new("RGB", (512, 512), (120, 125, 130))
    flat_buf = io.BytesIO()
    flat.save(flat_buf, format="JPEG", quality=75)
    flat_buf.seek(0)
    spliced = Image.open(flat_buf).convert("RGB")

    rng = np.random.default_rng(99)
    patch = Image.fromarray(rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8))
    spliced.paste(patch, (180, 180))

    spliced_ela = forensics.analyze_ela(spliced)
    assert spliced_ela.localized_tampering_score > uniform_ela.localized_tampering_score
    assert spliced_ela.hotspot_ratio > 1.5


def test_gemini_c2pa_jumbf_png_triggers_provenance_override_without_contradiction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2PA AI-declared PNG triggers hard Provenance Override even when models score low."""
    monkeypatch.setattr(
        classifier,
        "get_detector_bundle",
        lambda model_id=config.DEFAULT_MODEL_ID: _make_dummy_bundle(
            ai_logit=-3.0, human_logit=3.0, model_id=model_id
        ),
    )
    monkeypatch.setattr("engine.analyzer.are_ensemble_models_cached", lambda ids: True)

    high_res_png = _make_natural_test_image(1024, 768)
    raw_buf = io.BytesIO()
    high_res_png.save(raw_buf, format="PNG")
    base_png_bytes = raw_buf.getvalue()

    cabx_payload = (
        b"jumb\x00\x00\x00\x10c2pa.claim\x00"
        b"c2pa.ai_generative_training\x00Google LLC\x00"
        b"Made with Google AI\x00trainedAlgorithmicMedia\x00SynthID"
    )
    xmp_xml = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description Iptc4xmpExt:DigitalSourceType='
        b'"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia" '
        b'xmp:CreatorTool="Gemini / Imagen"/>'
        b"</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    ztxt_payload = b"XML:com.adobe.xmp\x00\x00" + zlib.compress(xmp_xml)
    gemini_png_bytes = _inject_png_chunks(
        base_png_bytes, [(b"caBX", cabx_payload), (b"zTXt", ztxt_payload)]
    )

    loaded = load_image_from_bytes(gemini_png_bytes, source_label="gemini_render.png")
    report = analyze_frame(
        loaded.image,
        raw_bytes=loaded.raw_bytes,
        source_label=loaded.source_label,
    )

    assert report.quality_audit.provenance_state == "AI Provenance Declared"
    assert report.quality_audit.has_c2pa_markers is True
    lowered_assertions = [a.lower() for a in report.quality_audit.c2pa_assertions]
    assert any("trainedalgorithmicmedia" in a for a in lowered_assertions)
    assert any("made with google ai" in a for a in lowered_assertions)

    assert report.verdict == "Likely AI-Generated (Metadata/C2PA Declared)"
    assert report.ai_probability >= 96.0
    assert report.confidence_label == "High"

    prov_signal = next(s for s in report.signals if s.name == "Provenance & ELA")
    assert prov_signal.score == pytest.approx(0.98, abs=0.01)
    assert "No camera EXIF or C2PA provenance found" not in prov_signal.summary
    joined_bullets = " ".join(report.reasoning_bullets)
    assert "No camera EXIF or C2PA provenance found" not in joined_bullets
    assert "Provenance Override" in joined_bullets


def test_trimmed_crop_aggregation_watermark_margin_and_disagreement_safeguard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test aspect-safe inner margins, balanced 50/50 blend, and >30% disagreement."""
    large_img = _make_natural_test_image(1024, 768)
    views, aspect_ratio, tiled = classifier._prepare_aspect_safe_views(large_img)
    assert tiled is True  # 1024/768 = 1.333 > 1.25
    assert aspect_ratio == pytest.approx(1.333, abs=0.01)

    global_views = [v for v in views if v.role == "global"]
    detail_views = [v for v in views if v.role == "detail"]
    assert len(global_views) == 3
    assert len(detail_views) == 5

    # Every inner detail crop must avoid the outer 5% watermark margin and be strictly square
    for v in detail_views:
        x0, y0, x1, y1 = v.box
        assert x1 - x0 == y1 - y0
        assert x0 >= int(1024 * 0.05), f"{v.name} touches left watermark strip"
        assert x1 <= int(1024 * 0.95), f"{v.name} touches right watermark strip"
        assert y0 >= int(768 * 0.05), f"{v.name} touches top watermark strip"
        assert y1 <= int(768 * 0.95), f"{v.name} touches bottom watermark strip"

    # A single outlier crop (0.95) with low global tiles (0.05) and low median crops must stay low
    agg_outlier, global_med, detail_med = classifier._aggregate_view_scores(
        [0.05, 0.06, 0.05], [0.06, 0.04, 0.95, 0.05, 0.07]
    )
    assert global_med == pytest.approx(0.05, abs=0.005)
    assert detail_med == pytest.approx(0.06, abs=0.005)
    assert agg_outlier < 0.10


    # Primary low (0.15) vs Secondary high (0.90) with High Reliability -> Inconclusive / Conflicting Signals
    bundle_a = _make_dummy_bundle(
        ai_logit=-0.85, human_logit=0.85, model_id=config.DEFAULT_MODEL_ID
    )
    bundle_b = _make_dummy_bundle(
        ai_logit=1.1, human_logit=-1.1, model_id=config.SECONDARY_MODEL_ID
    )

    def mock_disagreeing_bundles(
        model_id: str = config.DEFAULT_MODEL_ID,
    ) -> classifier.DetectorBundle:
        return bundle_b if model_id == config.SECONDARY_MODEL_ID else bundle_a

    monkeypatch.setattr(classifier, "get_detector_bundle", mock_disagreeing_bundles)
    out = classifier.predict_with_attribution(large_img)

    assert len(out.model_diagnostics) == 2
    assert out.model_diagnostics[0].ai_label == "0:artificial"
    assert out.ensemble_disagreement > 0.30
    assert 0.30 <= out.ai_probability <= 0.70
    assert out.ai_probability == pytest.approx(
        0.75 * out.model_diagnostics[0].final_prob + 0.25 * out.model_diagnostics[1].final_prob,
        abs=1e-3,
    )

    audit_clean = QualityAudit(
        width=1024,
        height=768,
        megapixels=0.79,
        format="JPEG",
        reliability="High",
        has_camera_exif=False,
        provenance_state="Unverified / Stripped Metadata",
    )
    fft_neutral = forensics.FFTAnalysisResult(
        score=0.46,
        confidence=0.72,
        status="Natural",
        summary="Smooth 1/f curve.",
        spectrum_image=large_img,
        details={},
    )
    ela_normal = forensics.ELAAnalysisResult(
        localized_tampering_score=0.18,
        global_mean_error=2.0,
        hotspot_ratio=1.6,
        block_cv=0.25,
        ela_image=large_img,
        summary="No strong splicing hotspots.",
        details={},
    )

    fused = fuse_forensic_signals(out, fft_neutral, ela_normal, audit_clean)
    visual_sig = next(s for s in fused.signals if s.name == "Visual AI Model")
    assert visual_sig.confidence <= 0.45
    assert "Ensemble models disagree" in visual_sig.summary
    assert fused.verdict == "Inconclusive / Conflicting Signals"
    assert "Re-Compressed" not in fused.verdict
    assert fused.confidence_label == "Low"


def test_strict_class_label_resolution_and_inverted_index_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicitly verify label index resolution across standard & inverted id2label maps."""
    # 1. {0: "ai", 1: "hum"} (Ateeqq/ai-vs-human-image-detector)
    ai_idx, hum_idx, _ = classifier.resolve_class_indices({0: "ai", 1: "hum"}, 2)
    assert ai_idx == 0 and hum_idx == 1

    # 2. {0: "artificial", 1: "human"} (Organika/sdxl-detector)
    ai_idx, hum_idx, _ = classifier.resolve_class_indices({0: "artificial", 1: "human"}, 2)
    assert ai_idx == 0 and hum_idx == 1

    # 3. {0: "real", 1: "fake"} (inverted class order)
    ai_idx, hum_idx, _ = classifier.resolve_class_indices({0: "real", 1: "fake"}, 2)
    assert ai_idx == 1 and hum_idx == 0

    # 4. Loose substring traps ("portrait" contains "ai") and unmapped labels must raise ValueError
    with pytest.raises(ValueError):
        classifier.resolve_class_indices({0: "portrait", 1: "human"}, 2)
    with pytest.raises(ValueError):
        classifier.resolve_class_indices({0: "LABEL_0", 1: "LABEL_1"}, 2)
    with pytest.raises(ValueError):
        classifier.resolve_class_indices({}, 2)

    # End-to-end inference respects {0: "real", 1: "fake"} where fake is index 1
    # Note: _DummyVisionModel puts ai_logit at index 0 and human_logit at index 1;
    # so setting index 0 ("real") logit = -2.5 and index 1 ("fake") logit = +2.5 must score high AI!
    inverted_bundle = _make_dummy_bundle(
        ai_logit=-2.5,
        human_logit=2.5,
        model_id="mock/real-fake-detector",
        id2label={0: "real", 1: "fake"},
    )
    monkeypatch.setattr(classifier, "get_detector_bundle", lambda model_id=config.DEFAULT_MODEL_ID: inverted_bundle)
    out = classifier.predict_with_attribution(_make_natural_test_image(256, 256))
    assert out.ai_probability > 0.90
    assert out.model_diagnostics[0].ai_label == "1:fake"


def test_aspect_safe_square_tiling_portrait_landscape_and_35pct_heatmap_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 721x1600 portrait and 1920x800 landscape feed strictly square views without squashing."""
    # 1. Tall smartphone portrait (721x1600)
    portrait = _make_natural_test_image(721, 1600)
    p_views, p_ratio, p_tiled = classifier._prepare_aspect_safe_views(portrait)
    assert p_tiled is True
    assert p_ratio == pytest.approx(1600 / 721, abs=0.01)
    p_globals = [v for v in p_views if v.role == "global"]
    p_details = [v for v in p_views if v.role == "detail"]
    assert len(p_globals) == 3
    assert len(p_details) == 5
    # Global tiles are strictly 721x721 shifted along vertical y axis
    assert [v.box[1] for v in p_globals] == sorted(v.box[1] for v in p_globals)
    assert len({v.box[1] for v in p_globals}) == 3
    for v in p_views:
        assert v.image.width == v.image.height, f"Portrait view {v.name} is non-square: {v.image.size}"
    for v in p_globals:
        assert v.image.size == (721, 721)

    # 2. Wide landscape (1920x800)
    landscape = _make_natural_test_image(1920, 800)
    l_views, l_ratio, l_tiled = classifier._prepare_aspect_safe_views(landscape)
    assert l_tiled is True
    assert l_ratio == pytest.approx(1920 / 800, abs=0.01)
    l_globals = [v for v in l_views if v.role == "global"]
    l_details = [v for v in l_views if v.role == "detail"]
    assert len(l_globals) == 3
    assert len(l_details) == 5
    # Global tiles are strictly 800x800 shifted along horizontal x axis
    assert [v.box[0] for v in l_globals] == sorted(v.box[0] for v in l_globals)
    assert len({v.box[0] for v in l_globals}) == 3
    for v in l_views:
        assert v.image.width == v.image.height, f"Landscape view {v.name} is non-square: {v.image.size}"
    for v in l_globals:
        assert v.image.size == (800, 800)

    # 3. Near-square (600x520, ratio 1.15 <= 1.25) -> 1 centered square global tile
    near_sq = _make_natural_test_image(600, 520)
    ns_views, ns_ratio, ns_tiled = classifier._prepare_aspect_safe_views(near_sq)
    assert ns_tiled is False
    assert ns_ratio <= 1.25
    assert [v for v in ns_views if v.role == "global"][0].image.size == (520, 520)

    # 4. Verify processor receives strictly square images and <35% ensemble score suppresses heatmap
    observed_sizes: list[tuple[int, int]] = []

    class _CheckingProcessor(_DummyProcessor):
        def __call__(self, images, return_tensors: str = "pt"):
            img_list = images if isinstance(images, list) else [images]
            for im in img_list:
                observed_sizes.append(im.size)
                assert im.width == im.height
            return super().__call__(images, return_tensors=return_tensors)

    # Set logits so AI probability ~ 25% (< 35%)
    low_model = _DummyVisionModel(ai_logit=-0.55, human_logit=0.55)
    low_model.eval()
    checking_bundle = classifier.DetectorBundle(
        model_id="mock/checking-detector",
        processor=_CheckingProcessor(),
        model=low_model,
        device="cpu",
    )
    monkeypatch.setattr(classifier, "get_detector_bundle", lambda model_id=config.DEFAULT_MODEL_ID: checking_bundle)
    out = classifier.predict_with_attribution(portrait)
    assert observed_sizes and all(w == h for w, h in observed_sizes)
    assert out.aspect_tiling_applied is True
    assert out.ai_probability < 0.35
    assert out.hotspot_coverage == 0.0
    assert out.peak_region == "No significant AI trigger regions"


def test_stripped_metadata_neutral_and_minimal_weight() -> None:
    """Stripped metadata + normal ELA (<2.6x) scores 50% at <=5% weight, never pushing AI."""
    dummy_img = _make_natural_test_image(768, 768)
    audit_stripped = QualityAudit(
        width=768,
        height=768,
        megapixels=0.59,
        format="JPEG",
        reliability="High",
        has_camera_exif=False,
        provenance_state="Unverified / Stripped Metadata",
    )
    fft_neutral = forensics.FFTAnalysisResult(
        score=0.46,
        confidence=0.72,
        status="Natural",
        summary="Smooth 1/f curve.",
        spectrum_image=dummy_img,
        details={},
    )
    ela_normal = forensics.ELAAnalysisResult(
        localized_tampering_score=0.24,
        global_mean_error=2.4,
        hotspot_ratio=1.9,
        block_cv=0.31,
        ela_image=dummy_img,
        summary="Normal variation across stock watermark edges.",
        details={},
    )
    clf_borderline = classifier.ClassifierOutput(
        ai_probability=0.68,
        human_probability=0.32,
        predicted_label="artificial",
        raw_scores={"artificial": 0.68, "human": 0.32},
        heatmap_image=dummy_img,
        hotspot_coverage=0.20,
        peak_region="Central focal subject",
        model_id="mock-ensemble",
        ensemble_disagreement=0.10,
    )

    fused = fuse_forensic_signals(clf_borderline, fft_neutral, ela_normal, audit_stripped)
    prov_sig = next(s for s in fused.signals if s.name == "Provenance & ELA")
    assert prov_sig.score == pytest.approx(0.50, abs=0.001)
    assert prov_sig.weight <= 0.05
    assert fused.verdict == "Inconclusive / Mixed Signals"


def test_medium_reliability_jpeg_q71_and_high_reliability_bands() -> None:
    """Medium reliability (JPEG ~Q71) with 67-76% visual score returns Inconclusive / Re-Compressed Media."""
    dummy_img = _make_natural_test_image(800, 600)
    fft_neutral = forensics.FFTAnalysisResult(
        score=0.46,
        confidence=0.72,
        status="Natural",
        summary="Smooth 1/f curve.",
        spectrum_image=dummy_img,
        details={},
    )
    ela_normal = forensics.ELAAnalysisResult(
        localized_tampering_score=0.15,
        global_mean_error=2.2,
        hotspot_ratio=1.7,
        block_cv=0.22,
        ela_image=dummy_img,
        summary="Uniform compression.",
        details={},
    )

    # Real WhatsApp-compressed JPEG (~Q71) -> Medium Reliability
    q71_buf = io.BytesIO()
    dummy_img.save(q71_buf, format="JPEG", quality=71)
    q71_bytes = q71_buf.getvalue()
    loaded_q71 = load_image_from_bytes(q71_bytes, "whatsapp_selfie.jpg")
    audit_q71 = forensics.audit_provenance_and_quality(loaded_q71.image, q71_bytes)
    assert audit_q71.reliability == "Medium"
    assert audit_q71.provenance_state == "Unverified / Stripped Metadata"

    # 71% visual score on Q71 JPEG -> Inconclusive / Re-Compressed Media (NOT Likely AI-Generated)
    clf_71 = classifier.ClassifierOutput(
        ai_probability=0.71,
        human_probability=0.29,
        predicted_label="artificial",
        raw_scores={"artificial": 0.71, "human": 0.29},
        heatmap_image=dummy_img,
        hotspot_coverage=0.25,
        peak_region="Central focal subject",
        model_id="mock-ensemble",
        ensemble_disagreement=0.08,
    )
    out_q71 = fuse_forensic_signals(clf_71, fft_neutral, ela_normal, audit_q71)
    assert 30.0 <= out_q71.ai_probability < 82.0
    assert out_q71.verdict == "Inconclusive / Re-Compressed Media"
    assert out_q71.confidence_label == "Low"

    # Strong agreed AI (>= 82% and disagreement <= 20%) under Medium reliability -> Likely AI-Generated
    clf_92 = classifier.ClassifierOutput(
        ai_probability=0.92,
        human_probability=0.08,
        predicted_label="artificial",
        raw_scores={"artificial": 0.92, "human": 0.08},
        heatmap_image=dummy_img,
        hotspot_coverage=0.40,
        peak_region="Central focal subject",
        model_id="mock-ensemble",
        ensemble_disagreement=0.06,
    )
    out_q71_ai = fuse_forensic_signals(clf_92, fft_neutral, ela_normal, audit_q71)
    assert out_q71_ai.ai_probability >= 82.0
    assert out_q71_ai.verdict == "Likely AI-Generated"

    # High reliability with unverified origin & low visual score -> No Strong AI Artifacts Detected
    audit_high_unverified = QualityAudit(
        width=1024,
        height=768,
        megapixels=0.79,
        format="PNG",
        reliability="High",
        has_camera_exif=False,
        provenance_state="Unverified / Stripped Metadata",
    )
    clf_low = classifier.ClassifierOutput(
        ai_probability=0.06,
        human_probability=0.94,
        predicted_label="human",
        raw_scores={"artificial": 0.06, "human": 0.94},
        heatmap_image=dummy_img,
        hotspot_coverage=0.0,
        peak_region="No significant AI trigger regions",
        model_id="mock-ensemble",
        ensemble_disagreement=0.03,
    )
    out_unverified = fuse_forensic_signals(clf_low, fft_neutral, ela_normal, audit_high_unverified)
    assert out_unverified.verdict == "No Strong AI Artifacts Detected (Unverified Origin)"
    assert out_unverified.confidence_label != "High"


def test_analyze_frame_end_to_end_schema_diagnostics_and_json_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_a = _make_dummy_bundle(
        ai_logit=2.5, human_logit=-1.5, model_id=config.DEFAULT_MODEL_ID
    )
    bundle_b = _make_dummy_bundle(
        ai_logit=2.2, human_logit=-1.4, model_id=config.SECONDARY_MODEL_ID
    )
    monkeypatch.setattr(
        classifier,
        "get_detector_bundle",
        lambda model_id=config.DEFAULT_MODEL_ID: (
            bundle_b if model_id == config.SECONDARY_MODEL_ID else bundle_a
        ),
    )
    monkeypatch.setattr("engine.analyzer.are_ensemble_models_cached", lambda ids: True)

    sample = get_demo_sample("ai_artifact_sample")
    progress_events: list[tuple[str, float]] = []

    report = analyze_frame(
        sample.image,
        raw_bytes=sample.raw_bytes,
        progress_callback=lambda msg, frac: progress_events.append((msg, frac)),
        source_label=sample.source_label,
    )

    assert isinstance(report, ForensicReport)
    assert len(report.model_diagnostics) == 2
    assert all(isinstance(m, ModelDiagnostic) for m in report.model_diagnostics)
    assert report.visuals is not None
    assert report.visuals.heatmap_image is not None
    assert report.visuals.fft_image is not None
    assert report.visuals.ela_image is not None

    assert progress_events
    assert progress_events[-1][1] == 1.0
    fractions = [f for _, f in progress_events]
    assert fractions == sorted(fractions)

    json_str = report.model_dump_json(indent=2)
    assert "heatmap_image" not in json_str
    parsed = ForensicReport.model_validate_json(json_str)
    assert parsed.report_id == report.report_id
    assert parsed.verdict == report.verdict
    assert len(parsed.model_diagnostics) == 2


def test_demo_samples_and_v2_video_scaffold(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(DEMO_SAMPLE_SPECS) >= 3
    for spec in DEMO_SAMPLE_SPECS:
        loaded = get_demo_sample(spec.key)
        assert loaded.image.mode == "RGB"
        assert len(loaded.raw_bytes) > 0

    pipeline = VideoForensicsPipeline(sample_fps=1.0, max_frames=10)
    with pytest.raises(NotImplementedError):
        pipeline.sample_keyframes("nonexistent.mp4")

    monkeypatch.setattr(
        classifier,
        "get_detector_bundle",
        lambda model_id=config.DEFAULT_MODEL_ID: _make_dummy_bundle(
            ai_logit=2.5, human_logit=-1.5, model_id=model_id
        ),
    )
    monkeypatch.setattr("engine.analyzer.are_ensemble_models_cached", lambda ids: True)

    sample = get_demo_sample("ai_artifact_sample")
    r1 = analyze_frame(sample.image, raw_bytes=sample.raw_bytes, include_visuals=False)
    r2 = analyze_frame(sample.image, raw_bytes=sample.raw_bytes, include_visuals=False)

    v_report = pipeline.aggregate_frame_reports(
        video_source="clip.mp4",
        sampled_reports=[(0, 0.0, r1), (30, 1.0, r2)],
    )
    assert isinstance(v_report, VideoForensicReport)
    assert v_report.frames_analyzed == 2
    assert len(v_report.timeline) == 2


def test_low_ai_consensus_vs_opposing_conflict_and_29pct_bullet_accuracy() -> None:
    """Verify [0.489, 0.006] resolves as low-AI consensus, [0.85, 0.10] locks conflict, and <30% never prints 30-82%."""
    dummy_img = _make_natural_test_image(512, 512)
    fft_neutral = forensics.FFTAnalysisResult(
        score=0.46,
        confidence=0.72,
        status="Natural",
        summary="Smooth 1/f curve.",
        spectrum_image=dummy_img,
        details={},
    )
    ela_normal = forensics.ELAAnalysisResult(
        localized_tampering_score=0.14,
        global_mean_error=2.0,
        hotspot_ratio=1.5,
        block_cv=0.20,
        ela_image=dummy_img,
        summary="Uniform compression.",
        details={},
    )
    audit_unverified = QualityAudit(
        width=1024,
        height=768,
        megapixels=0.79,
        format="JPEG",
        reliability="High",
        has_camera_exif=False,
        provenance_state="Unverified / Stripped Metadata",
    )

    # 1. [0.489, 0.006] is below opposing-conflict threshold; [0.32, 0.006] under 75/25 stays human-leaning
    assert classifier.is_opposing_model_conflict([0.489, 0.006]) is False
    clf_low_consensus = classifier.ClassifierOutput(
        ai_probability=0.2415,
        human_probability=0.7585,
        predicted_label="human",
        raw_scores={"artificial": 0.2415, "human": 0.7585},
        heatmap_image=dummy_img,
        hotspot_coverage=0.0,
        peak_region="No significant AI trigger regions",
        model_id="mock-ensemble",
        ensemble_disagreement=0.314,
        model_diagnostics=[
            ModelDiagnostic(
                model_id=config.DEFAULT_MODEL_ID,
                ai_label="onnx:1:ai (Platt)",
                full_frame_prob=0.32,
                crop_median_prob=0.32,
                final_prob=0.32,
            ),
            ModelDiagnostic(
                model_id=config.SECONDARY_MODEL_ID,
                ai_label="0:ai",
                full_frame_prob=0.006,
                crop_median_prob=0.006,
                final_prob=0.006,
            ),
        ],
    )
    res_low = fuse_forensic_signals(clf_low_consensus, fft_neutral, ela_normal, audit_unverified)
    assert res_low.verdict == "No Strong AI Artifacts Detected (Unverified Origin)"
    assert res_low.friendly_title == "Likely Real Photo (Unverified Source)"
    assert "WhatsApp" in res_low.plain_summary
    assert len(res_low.quick_checks) == 3

    # 2. Secondary false alarm [0.10, 0.85] OR moderate primary conflict [0.72, 0.10] -> Conflicting Signals
    assert classifier.is_opposing_model_conflict([0.10, 0.85]) is True
    clf_conflict = classifier.ClassifierOutput(
        ai_probability=0.2875,
        human_probability=0.7125,
        predicted_label="human",
        raw_scores={"artificial": 0.2875, "human": 0.7125},
        heatmap_image=dummy_img,
        hotspot_coverage=0.10,
        peak_region="Central focal subject",
        model_id="mock-ensemble",
        ensemble_disagreement=0.75,
        model_diagnostics=[
            ModelDiagnostic(
                model_id=config.DEFAULT_MODEL_ID,
                ai_label="onnx:1:ai (Platt)",
                full_frame_prob=0.10,
                crop_median_prob=0.10,
                final_prob=0.10,
            ),
            ModelDiagnostic(
                model_id=config.SECONDARY_MODEL_ID,
                ai_label="0:ai",
                full_frame_prob=0.85,
                crop_median_prob=0.85,
                final_prob=0.85,
            ),
        ],
    )
    res_conflict = fuse_forensic_signals(clf_conflict, fft_neutral, ela_normal, audit_unverified)
    assert res_conflict.verdict == "Inconclusive / Conflicting Signals"
    assert res_conflict.friendly_title == "Uncertain — Hard to Tell"
    assert res_conflict.confidence_label == "Low"

    # 3. Low reliability with final score ~29.3% (< 30%) must NEVER print "(30%-82%)" or "30%–82%"
    audit_low = QualityAudit(
        width=200,
        height=160,
        megapixels=0.03,
        format="JPEG",
        reliability="Low",
        is_low_resolution=True,
        is_heavily_compressed=True,
        has_camera_exif=False,
        provenance_state="Unverified / Stripped Metadata",
        warnings=["Low resolution", "Heavy compression"],
    )
    clf_sub30 = classifier.ClassifierOutput(
        ai_probability=0.12,
        human_probability=0.88,
        predicted_label="human",
        raw_scores={"artificial": 0.12, "human": 0.88},
        heatmap_image=dummy_img,
        hotspot_coverage=0.0,
        peak_region="No significant AI trigger regions",
        model_id="mock-ensemble",
        ensemble_disagreement=0.04,
    )
    res_sub30 = fuse_forensic_signals(clf_sub30, fft_neutral, ela_normal, audit_low)
    assert res_sub30.ai_probability < 30.0
    assert res_sub30.verdict == "Inconclusive / Re-Compressed Media"
    joined = " ".join(res_sub30.reasoning_bullets)
    assert "30%–82%" not in joined
    assert "30%-82%" not in joined


def test_app_has_zero_nested_streamlit_expanders() -> None:
    """AST check confirming no st.expander call is nested inside another st.expander."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))

    # Map every top-level helper function name to whether it calls st.expander
    func_defs = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }

    def _is_st_expander(call: ast.Call) -> bool:
        return (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "expander"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "st"
        )

    def _contains_expander(node: ast.AST, visited: set[str] | None = None) -> bool:
        seen = set() if visited is None else set(visited)
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if _is_st_expander(child):
                    return True
                if isinstance(child.func, ast.Name) and child.func.id in func_defs:
                    fn_name = child.func.id
                    if fn_name not in seen:
                        seen.add(fn_name)
                        if _contains_expander(func_defs[fn_name], seen):
                            return True
        return False

    for fn in func_defs.values():
        for node in ast.walk(fn):
            if isinstance(node, ast.With):
                if any(
                    isinstance(item.context_expr, ast.Call)
                    and _is_st_expander(item.context_expr)
                    for item in node.items
                ):
                    for body_stmt in node.body:
                        assert not _contains_expander(body_stmt), (
                            f"Nested st.expander detected inside {fn.name}"
                        )


def test_batched_inference_parity_with_per_crop_scoring() -> None:
    """Batched forward pass matches sequential per-crop inference within fp tolerance."""
    img = _make_natural_test_image(721, 1280)
    views, _, _ = classifier._prepare_aspect_safe_views(img)
    view_images = [v.image for v in views]

    bundle = _make_dummy_bundle(ai_logit=1.4, human_logit=-0.6, model_id="mock/batch-test")
    # Give conv non-zero spatial weights so each view produces a distinct score
    with torch.no_grad():
        bundle.model.conv.weight.normal_(0.0, 0.25)

    # Batched forward pass (production path)
    batch_tensor = classifier._preprocess_batch(bundle.processor, view_images).to(bundle.device)
    with torch.inference_mode():
        batched_probs = torch.softmax(bundle.model(pixel_values=batch_tensor).logits, dim=-1)[:, 0]

    # Sequential per-view forward pass
    seq_probs = []
    for v_img in view_images:
        single_tensor = classifier._preprocess_batch(bundle.processor, [v_img]).to(bundle.device)
        with torch.inference_mode():
            p = torch.softmax(bundle.model(pixel_values=single_tensor).logits, dim=-1)[0, 0]
            seq_probs.append(float(p))

    np.testing.assert_allclose(batched_probs.cpu().numpy(), np.array(seq_probs), atol=1e-5)


def test_analyze_frame_fast_mode_skips_saliency_heatmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """analyze_frame(..., compute_heatmap=False) skips gradient backprop and returns valid ForensicReport."""
    monkeypatch.setattr(
        classifier,
        "get_detector_bundle",
        lambda model_id=config.DEFAULT_MODEL_ID: _make_dummy_bundle(
            ai_logit=2.5, human_logit=-1.5, model_id=model_id
        ),
    )
    monkeypatch.setattr("engine.analyzer.are_ensemble_models_cached", lambda ids: True)

    saliency_calls = 0

    def _fail_if_called(*args, **kwargs):
        nonlocal saliency_calls
        saliency_calls += 1
        raise AssertionError("_compute_view_saliency should not run when compute_heatmap=False")

    monkeypatch.setattr(classifier, "_compute_view_saliency", _fail_if_called)

    sample = get_demo_sample("ai_artifact_sample")
    report = analyze_frame(
        sample.image,
        raw_bytes=sample.raw_bytes,
        source_label=sample.source_label,
        include_visuals=True,
        compute_heatmap=False,
    )

    assert saliency_calls == 0
    assert isinstance(report, ForensicReport)
    assert report.visuals is not None
    assert report.visuals.heatmap_image is None
    assert report.visuals.fft_image is not None
    assert report.visuals.ela_image is not None


def test_benchmark_perturbations_strip_metadata_and_resize() -> None:
    """Verify perturbation helpers strip EXIF/C2PA bytes and enforce max resize/compression."""
    from eval.benchmark import apply_perturbation, compute_condition_metrics

    # Build a large 1600x1000 JPEG with EXIF and a real APP11 (0xFFEB) JUMBF/C2PA segment before SOS
    large = _make_natural_test_image(1600, 1000)
    exif = Image.Exif()
    exif[0x010F] = "Sony"
    exif[0x0110] = "A7 IV"
    exif[0x829A] = (1, 250)
    buf = io.BytesIO()
    large.save(buf, format="JPEG", quality=94, exif=exif.tobytes())
    raw_jpeg = buf.getvalue()
    app11_payload = b"JP\x00\x01\x00\x00\x00\x01jumb\x00\x00\x00\x10c2pa.claim\x00trainedAlgorithmicMedia\x00"
    app11_segment = b"\xff\xeb" + struct.pack(">H", len(app11_payload) + 2) + app11_payload
    raw_with_meta = raw_jpeg[:2] + app11_segment + raw_jpeg[2:]

    # 1. Original preserves metadata
    orig = apply_perturbation(raw_with_meta, "original", "sony.jpg")
    orig_audit = forensics.audit_provenance_and_quality(orig.image, orig.raw_bytes)
    assert orig_audit.has_camera_exif is True
    assert orig_audit.has_c2pa_markers is True

    # 2. Metadata Stripped creates clean PNG with zero EXIF/C2PA
    stripped = apply_perturbation(raw_with_meta, "metadata_stripped", "sony.jpg")
    stripped_audit = forensics.audit_provenance_and_quality(stripped.image, stripped.raw_bytes)
    assert stripped.detected_format == "PNG"
    assert stripped.image.size == (1600, 1000)
    assert stripped_audit.has_camera_exif is False
    assert stripped_audit.has_c2pa_markers is False
    assert not stripped_audit.c2pa_assertions

    # 3. WhatsApp Simulation resizes max side <= 1280, Q=72 JPEG, zero metadata
    wa = apply_perturbation(raw_with_meta, "whatsapp_simulation", "sony.jpg")
    wa_audit = forensics.audit_provenance_and_quality(wa.image, wa.raw_bytes)
    assert wa.detected_format == "JPEG"
    assert max(wa.image.size) == 1280
    assert wa.image.size == (1280, 800)
    assert wa_audit.has_camera_exif is False
    assert wa_audit.estimated_jpeg_quality is not None
    assert 65 <= wa_audit.estimated_jpeg_quality <= 78

    # 4. Heavy Compression resizes max side <= 640, Q=40 JPEG, zero metadata
    heavy = apply_perturbation(raw_with_meta, "heavy_compression", "sony.jpg")
    heavy_audit = forensics.audit_provenance_and_quality(heavy.image, heavy.raw_bytes)
    assert heavy.detected_format == "JPEG"
    assert max(heavy.image.size) == 640
    assert heavy.image.size == (640, 400)
    assert heavy_audit.has_camera_exif is False
    assert heavy_audit.estimated_jpeg_quality is not None
    assert heavy_audit.estimated_jpeg_quality <= 48

    # 5. Metrics computation handles single-class gracefully without crashing
    single_cls_metrics = compute_condition_metrics(
        [
            {
                "true_label": "real",
                "verdict": "Likely Human-Made",
                "ai_probability": 15.0,
                "latency_ms": 400.0,
            }
        ]
    )
    assert single_cls_metrics["roc_auc"] is None
    assert single_cls_metrics["decisive_accuracy_pct"] == 100.0


def test_cloud_low_memory_mode_single_backbone_minibatch_and_zero_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLOUD_LOW_MEMORY=1 loads only detectra-openfake ONNX, mini-batches crops, skips PyTorch/autograd, and builds heatmap."""
    monkeypatch.setenv("CLOUD_LOW_MEMORY", "1")
    assert config.is_cloud_low_memory() is True
    assert config.get_active_model_ids() == (config.ONNX_MODEL_ID,)

    requested_models: list[str] = []
    batch_sizes_seen: list[int] = []

    class _DummyOnnxSession:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values", shape=["batch", 3, 384, 384])]

        def get_outputs(self):
            return [SimpleNamespace(name="logits")]

        def run(self, output_names, feed_dict):
            arr = feed_dict["pixel_values"]
            assert arr.dtype == np.float32
            assert arr.shape[1:] == (3, 384, 384)
            batch_sizes_seen.append(int(arr.shape[0]))
            return [np.full((arr.shape[0], 1), 3.0, dtype=np.float32)]

    single_bundle = classifier.DetectorBundle(
        model_id=config.ONNX_MODEL_ID,
        processor=None,
        model=_DummyOnnxSession(),
        device="cpu",
        backend="onnx",
    )

    def _mock_get_bundle(model_id: str = config.DEFAULT_MODEL_ID):
        requested_models.append(model_id)
        if model_id != config.ONNX_MODEL_ID:
            raise AssertionError(f"Unexpected model loaded in Cloud Low-Memory Mode: {model_id}")
        return single_bundle

    def _fail_torch(*args, **kwargs):
        raise AssertionError("PyTorch scoring/autograd must not run in Cloud Low-Memory ONNX Mode")

    monkeypatch.setattr(classifier, "get_detector_bundle", _mock_get_bundle)
    monkeypatch.setattr(classifier, "_compute_view_saliency", _fail_torch)
    monkeypatch.setattr(classifier, "_score_torch_bundle", _fail_torch)
    monkeypatch.setattr("engine.analyzer.are_ensemble_models_cached", lambda ids: True)

    sample = get_demo_sample("ai_artifact_sample")
    report = analyze_frame(
        sample.image,
        raw_bytes=sample.raw_bytes,
        source_label=sample.source_label,
        include_visuals=True,
        compute_heatmap=True,
    )

    assert requested_models == [config.ONNX_MODEL_ID]
    assert batch_sizes_seen and max(batch_sizes_seen) <= config.CLOUD_MINI_BATCH_SIZE
    assert len(report.model_diagnostics) == 1
    assert report.model_diagnostics[0].model_id == config.ONNX_MODEL_ID
    assert report.ensemble_disagreement == 0.0
    assert report.visuals is not None
    assert report.visuals.heatmap_image is not None
    assert report.visuals.heatmap_image.size == sample.image.size

    visual_sig = next(s for s in report.signals if s.name == "Visual AI Model")
    assert visual_sig.details.get("low_memory_mode") is True

    # Reset and confirm CLOUD_LOW_MEMORY=0 restores 2-model ensemble
    monkeypatch.setenv("CLOUD_LOW_MEMORY", "0")
    assert config.is_cloud_low_memory() is False
    assert config.get_active_model_ids() == config.ENSEMBLE_MODEL_IDS


def test_cloud_low_memory_caps_4000x3000_working_and_visual_resolutions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large 4000x3000 input under CLOUD_LOW_MEMORY=1 preserves original dims while capping working & visual maps."""
    monkeypatch.setenv("CLOUD_LOW_MEMORY", "1")
    monkeypatch.setattr("engine.analyzer.are_ensemble_models_cached", lambda ids: True)

    seen_input_sizes: list[tuple[int, int]] = []
    orig_prepare = classifier._prepare_aspect_safe_views

    def _spy_prepare(img: Image.Image, crop_size: int = config.MULTI_CROP_SIZE):
        seen_input_sizes.append(img.size)
        return orig_prepare(img, crop_size=crop_size)

    class _DummyFixedBatchOnnx:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values", shape=[1, 3, 384, 384])]

        def get_outputs(self):
            return [SimpleNamespace(name="logits")]

        def run(self, output_names, feed_dict):
            arr = feed_dict["pixel_values"]
            assert arr.shape == (1, 3, 384, 384)
            return [np.array([[2.5]], dtype=np.float32)]

    single_bundle = classifier.DetectorBundle(
        model_id=config.ONNX_MODEL_ID,
        processor=None,
        model=_DummyFixedBatchOnnx(),
        device="cpu",
        backend="onnx",
    )
    monkeypatch.setattr(
        classifier,
        "get_detector_bundle",
        lambda model_id=config.DEFAULT_MODEL_ID: single_bundle,
    )
    monkeypatch.setattr(classifier, "_prepare_aspect_safe_views", _spy_prepare)

    # Create a large synthetic 4000x3000 RGB image
    huge_img = Image.new("RGB", (4000, 3000), (95, 130, 175))
    report = analyze_frame(
        huge_img,
        raw_bytes=None,
        source_label="huge_4000x3000.png",
        include_visuals=True,
        compute_heatmap=True,
    )

    assert isinstance(report, ForensicReport)
    # 1. Original dimensions are faithfully preserved in QualityAudit
    assert report.quality_audit.width == 4000
    assert report.quality_audit.height == 3000
    assert report.quality_audit.original_width == 4000
    assert report.quality_audit.original_height == 3000
    assert report.quality_audit.megapixels == 12.0

    # 2. Working image passed into classifier & forensic checks was capped to <= 1440px (1440x1080)
    assert report.quality_audit.working_width == 1440
    assert report.quality_audit.working_height == 1080
    assert seen_input_sizes and max(seen_input_sizes[0]) == 1440

    # 3. All returned visual proof maps are capped to <= 960px on longest side
    assert report.visuals is not None
    for vis_name in ("original_image", "heatmap_image", "fft_image", "ela_image"):
        vis_img = getattr(report.visuals, vis_name)
        assert vis_img is not None, f"{vis_name} should not be None"
        assert max(vis_img.size) <= 960, f"{vis_name} exceeded 960px cap: {vis_img.size}"

    # 4. Also verify >20MB upload guardrail rejects oversized byte payload immediately
    oversized = b"0" * (config.MAX_IMAGE_SIZE_BYTES + 1)
    with pytest.raises(ImageLoadError, match="20 MB"):
        load_image_from_bytes(oversized, "too_big.png")


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def test_stripped_png_compressed_idat_pixel_bytes_ignore_c2pa_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compressed PNG IDAT and JPEG SOS scan pixel streams matching AI/C2PA bytes never trigger Metadata/C2PA Declared."""
    # 1. Craft a 100% valid stripped PNG whose compressed IDAT bytes literally contain
    #    sdxl / c2pa / jumb / flux / trainedAlgorithmicMedia / Made with Google AI,
    #    with ZERO metadata chunks (no tEXt, iTXt, zTXt, eXIf, or caBX).
    width, height = 96, 64
    token_row_seed = (
        b"sdxl\x00c2pa\x00jumb\x00flux\x00trainedAlgorithmicMedia\x00Made with Google AI\x00"
    )
    row_len = width * 3
    row_pixels = (token_row_seed * ((row_len // len(token_row_seed)) + 1))[:row_len]
    raw_scanlines = (b"\x00" + row_pixels) * height
    idat_payload = zlib.compress(raw_scanlines, level=0)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    stripped_png = (
        b"\x89PNG\r\n\x1a\n"
        + _make_png_chunk(b"IHDR", ihdr)
        + _make_png_chunk(b"IDAT", idat_payload)
        + _make_png_chunk(b"IEND", b"")
    )

    # Sanity check: the raw PNG file truly contains those raw byte substrings inside IDAT
    assert b"sdxl" in stripped_png
    assert b"trainedAlgorithmicMedia" in stripped_png

    loaded_png = load_image_from_bytes(stripped_png, "stripped_idat_collision.png")
    png_audit = forensics.audit_provenance_and_quality(loaded_png.image, stripped_png)

    assert png_audit.has_c2pa_markers is False
    assert png_audit.c2pa_assertions == []
    assert png_audit.ai_software_signature is None
    assert png_audit.provenance_state == "Unverified / Stripped Metadata"

    # End-to-end analyze_frame with a low-AI mock classifier must NOT trigger Provenance Override
    monkeypatch.setenv("CLOUD_LOW_MEMORY", "0")
    low_model = _DummyVisionModel(ai_logit=-2.5, human_logit=2.5, id2label={0: "ai", 1: "hum"})
    low_model.eval()
    monkeypatch.setattr(
        classifier,
        "get_detector_bundle",
        lambda model_id=config.DEFAULT_MODEL_ID: classifier.DetectorBundle(
            model_id=model_id,
            processor=_DummyProcessor(),
            model=low_model,
            device="cpu",
        ),
    )
    monkeypatch.setattr("engine.analyzer.are_ensemble_models_cached", lambda ids: True)

    report = analyze_frame(
        loaded_png.image,
        raw_bytes=stripped_png,
        source_label="stripped_idat_collision.png",
        include_visuals=False,
        compute_heatmap=False,
    )
    assert report.verdict != "Likely AI-Generated (Metadata/C2PA Declared)"
    assert report.quality_audit.provenance_state == "Unverified / Stripped Metadata"
    assert not report.quality_audit.c2pa_assertions

    # 2. Also verify bytes injected inside JPEG entropy scan (after SOS 0xFFDA, before EOI 0xFFD9)
    #    are ignored, while genuine JPEG APP11 (0xFFEB) metadata IS detected.
    natural = _make_natural_test_image(256, 256)
    jbuf = io.BytesIO()
    natural.save(jbuf, format="JPEG", quality=88)
    jpeg_clean = jbuf.getvalue()
    sos_idx = jpeg_clean.find(b"\xff\xda")
    eoi_idx = jpeg_clean.rfind(b"\xff\xd9")
    assert 0 < sos_idx < eoi_idx

    jpeg_with_scan_tokens = (
        jpeg_clean[:eoi_idx] + b"\x00sdxl\x00c2pa.claim\x00trainedAlgorithmicMedia" + jpeg_clean[eoi_idx:]
    )
    scan_audit = forensics.audit_provenance_and_quality(natural, jpeg_with_scan_tokens)
    assert scan_audit.has_c2pa_markers is False
    assert scan_audit.c2pa_assertions == []
    assert scan_audit.provenance_state == "Unverified / Stripped Metadata"


def test_onnx_preprocessing_platt_calibration_and_dynamic_vs_fixed_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ONNX 440->384 ImageNet preprocessing, Platt calibration math, dynamic/fixed batching, and zero-torch cloud import."""
    import subprocess
    import sys

    # 1. Exact preprocessing shape & ImageNet normalization math
    solid_img = Image.new("RGB", (600, 500), (128, 64, 192))
    batch = classifier.preprocess_onnx_batch([solid_img, solid_img])
    assert batch.dtype == np.float32
    assert batch.shape == (2, 3, config.ONNX_CROP_SIZE, config.ONNX_CROP_SIZE)

    expected_r = (128.0 / 255.0 - config.ONNX_IMAGENET_MEAN[0]) / config.ONNX_IMAGENET_STD[0]
    expected_g = (64.0 / 255.0 - config.ONNX_IMAGENET_MEAN[1]) / config.ONNX_IMAGENET_STD[1]
    expected_b = (192.0 / 255.0 - config.ONNX_IMAGENET_MEAN[2]) / config.ONNX_IMAGENET_STD[2]
    assert batch[0, 0, 10, 10] == pytest.approx(expected_r, abs=1e-4)
    assert batch[0, 1, 10, 10] == pytest.approx(expected_g, abs=1e-4)
    assert batch[0, 2, 10, 10] == pytest.approx(expected_b, abs=1e-4)

    # 2. Verify Platt scaling matches model card formula sigmoid(0.552 * logit + 0.1933)
    logits = np.array([-4.0, 0.0, 3.0, -200.0, 200.0], dtype=np.float32)
    probs = classifier.platt_scale_onnx_logits(logits)
    assert probs.dtype == np.float32
    assert probs[0] == pytest.approx(1.0 / (1.0 + np.exp(-(-4.0 * 0.552 + 0.1933))), abs=1e-5)
    assert probs[1] == pytest.approx(1.0 / (1.0 + np.exp(-0.1933)), abs=1e-5)
    assert probs[2] == pytest.approx(1.0 / (1.0 + np.exp(-(3.0 * 0.552 + 0.1933))), abs=1e-5)
    assert np.all(np.isfinite(probs))

    # 3. Inspect input batch shape dynamically: fixed=1 loops one by one, dynamic batches together
    fixed_calls: list[int] = []

    class _FixedOneSess:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values", shape=[1, 3, 384, 384])]

        def get_outputs(self):
            return [SimpleNamespace(name="logits")]

        def run(self, output_names, feed_dict):
            n = int(feed_dict["pixel_values"].shape[0])
            fixed_calls.append(n)
            return [np.full((n, 1), 1.5, dtype=np.float32)]

    dynamic_calls: list[int] = []

    class _DynamicSess:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values", shape=["batch", 3, 384, 384])]

        def get_outputs(self):
            return [SimpleNamespace(name="logits")]

        def run(self, output_names, feed_dict):
            n = int(feed_dict["pixel_values"].shape[0])
            dynamic_calls.append(n)
            return [np.full((n, 1), 1.5, dtype=np.float32)]

    sample_views = [Image.new("RGB", (512, 512), (80, 90, 100)) for _ in range(5)]
    p_fixed, lbl_fixed = classifier._score_onnx_bundle(
        classifier.DetectorBundle(config.ONNX_MODEL_ID, None, _FixedOneSess(), "cpu", backend="onnx"),
        sample_views,
        low_mem=False,
    )
    p_dyn, lbl_dyn = classifier._score_onnx_bundle(
        classifier.DetectorBundle(config.ONNX_MODEL_ID, None, _DynamicSess(), "cpu", backend="onnx"),
        sample_views,
        low_mem=False,
    )
    assert fixed_calls == [1, 1, 1, 1, 1]
    assert dynamic_calls == [5]
    assert lbl_fixed == lbl_dyn == "onnx:1:ai (Platt)"
    assert p_fixed == pytest.approx(p_dyn, abs=1e-6)

    # 4. Fresh-process check: Cloud Low-Memory ONNX path never imports torch or transformers into RAM
    import textwrap

    probe_code = textwrap.dedent(
        """
        import os
        import sys
        os.environ['CLOUD_LOW_MEMORY'] = '1'
        from types import SimpleNamespace
        import numpy as np
        from PIL import Image
        import app
        from engine import analyzer, classifier
        class _S:
            def get_inputs(self):
                return [SimpleNamespace(name='pixel_values', shape=['batch', 3, 384, 384])]
            def get_outputs(self):
                return [SimpleNamespace(name='logits')]
            def run(self, o, f):
                return [np.full((f['pixel_values'].shape[0], 1), 2.0, dtype=np.float32)]
        classifier.get_detector_bundle = lambda model_id='': classifier.DetectorBundle(
            model_id, None, _S(), 'cpu', backend='onnx'
        )
        analyzer.are_ensemble_models_cached = lambda ids: True
        r = analyzer.analyze_frame(Image.new('RGB', (512, 512), (100, 110, 120)), compute_heatmap=True)
        assert 'torch' not in sys.modules, 'torch unexpectedly imported!'
        assert 'transformers' not in sys.modules, 'transformers unexpectedly imported!'
        assert r.visuals is not None and r.visuals.heatmap_image is not None
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Cloud zero-torch subprocess failed:\n{proc.stderr}\n{proc.stdout}"


def test_75_25_ensemble_weighting_and_primary_openfake_safeguard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MODEL_WEIGHTS 75/25 blending in classifier + fusion and primary >=85% OpenFake safeguard."""
    monkeypatch.setenv("CLOUD_LOW_MEMORY", "0")
    assert config.MODEL_WEIGHTS[config.DEFAULT_MODEL_ID] == pytest.approx(0.75)
    assert config.MODEL_WEIGHTS[config.SECONDARY_MODEL_ID] == pytest.approx(0.25)

    # 1. Verify classifier weights 75/25 properly across moderate scores:
    #    detectra-openfake = sigmoid(0.552 * 0 + 0.1933) ~ 0.5482; Ateeqq = sigmoid(-4.0) ~ 0.0180
    class _SessMod:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values", shape=["batch", 3, 384, 384])]

        def get_outputs(self):
            return [SimpleNamespace(name="logits")]

        def run(self, output_names, feed_dict):
            n = int(feed_dict["pixel_values"].shape[0])
            return [np.zeros((n, 1), dtype=np.float32)]

    onnx_bundle = classifier.DetectorBundle(
        model_id=config.DEFAULT_MODEL_ID,
        processor=None,
        model=_SessMod(),
        device="cpu",
        backend="onnx",
    )
    sec_bundle = _make_dummy_bundle(
        ai_logit=-2.0,
        human_logit=2.0,
        model_id=config.SECONDARY_MODEL_ID,
        id2label={0: "ai", 1: "hum"},
    )
    monkeypatch.setattr(
        classifier,
        "get_detector_bundle",
        lambda model_id=config.DEFAULT_MODEL_ID: (
            sec_bundle if model_id == config.SECONDARY_MODEL_ID else onnx_bundle
        ),
    )

    out = classifier.predict_with_attribution(_make_natural_test_image(512, 512), compute_heatmap=False)
    p_onnx = out.model_diagnostics[0].final_prob
    p_sec = out.model_diagnostics[1].final_prob
    assert out.ai_probability == pytest.approx(0.75 * p_onnx + 0.25 * p_sec, abs=1e-3)

    # 2. Verify fusion consumes MODEL_WEIGHTS (75/25): [0.60, 0.20] -> 0.75*0.60 + 0.25*0.20 = 0.50
    dummy_img = _make_natural_test_image(512, 512)
    fft_neutral = forensics.FFTAnalysisResult(
        score=0.46, confidence=0.72, status="Natural", summary="Smooth 1/f curve.", spectrum_image=dummy_img, details={}
    )
    ela_normal = forensics.ELAAnalysisResult(
        localized_tampering_score=0.14, global_mean_error=2.0, hotspot_ratio=1.5, block_cv=0.20, ela_image=dummy_img, summary="Uniform.", details={}
    )
    audit_unverified = QualityAudit(
        width=1024, height=768, megapixels=0.79, format="PNG", reliability="High", has_camera_exif=False, provenance_state="Unverified / Stripped Metadata"
    )
    clf_75_check = classifier.ClassifierOutput(
        ai_probability=0.40,  # deliberately stale 50/50 placeholder; fusion must use MODEL_WEIGHTS (0.50)
        human_probability=0.60,
        predicted_label="human",
        raw_scores={},
        heatmap_image=None,
        hotspot_coverage=0.0,
        peak_region="Skipped",
        model_id="ensemble",
        ensemble_disagreement=0.40,
        model_diagnostics=[
            ModelDiagnostic(model_id=config.DEFAULT_MODEL_ID, ai_label="onnx:1:ai (Platt)", full_frame_prob=0.60, crop_median_prob=0.60, final_prob=0.60),
            ModelDiagnostic(model_id=config.SECONDARY_MODEL_ID, ai_label="0:ai", full_frame_prob=0.20, crop_median_prob=0.20, final_prob=0.20),
        ],
    )
    fused_75 = fuse_forensic_signals(clf_75_check, fft_neutral, ela_normal, audit_unverified)
    vis_sig = next(s for s in fused_75.signals if s.name == "Visual AI Model")
    assert vis_sig.score == pytest.approx(0.50, abs=1e-3)

    # 3. Verify primary >= 85% OpenFake strong-AI safeguard is NOT suppressed into FN or Conflicting Signals
    clf_primary_strong = classifier.ClassifierOutput(
        ai_probability=0.6925,
        human_probability=0.3075,
        predicted_label="artificial",
        raw_scores={},
        heatmap_image=None,
        hotspot_coverage=0.0,
        peak_region="Skipped",
        model_id="ensemble",
        ensemble_disagreement=0.90,
        model_diagnostics=[
            ModelDiagnostic(model_id=config.DEFAULT_MODEL_ID, ai_label="onnx:1:ai (Platt)", full_frame_prob=0.92, crop_median_prob=0.92, final_prob=0.92),
            ModelDiagnostic(model_id=config.SECONDARY_MODEL_ID, ai_label="0:ai", full_frame_prob=0.02, crop_median_prob=0.02, final_prob=0.02),
        ],
    )
    fused_strong = fuse_forensic_signals(clf_primary_strong, fft_neutral, ela_normal, audit_unverified)
    assert fused_strong.verdict == "Likely AI-Generated"
    assert fused_strong.ai_probability >= config.HIGH_REL_AI_THRESHOLD
    assert any("Primary OpenFake Safeguard" in b for b in fused_strong.reasoning_bullets)
