"""Streamlit UI layer for AI Media Forensics Studio (v1) with progressive disclosure."""

from __future__ import annotations

import gc
import html
from pathlib import Path

import pandas as pd
import streamlit as st
from huggingface_hub import try_to_load_from_cache

import config
from engine.schemas import ForensicReport
from utils.image_loader import (
    ImageLoadError,
    LoadedImage,
    load_image_from_bytes,
    load_image_from_url,
)
from utils.samples import DEMO_SAMPLE_SPECS, get_demo_sample

ASSETS_CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"


def _inject_custom_css() -> None:
    if ASSETS_CSS_PATH.exists():
        css = ASSETS_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _status_css_class(status: str) -> str:
    mapping = {
        "Natural": "status-natural",
        "Mixed": "status-mixed",
        "Suspicious": "status-suspicious",
        "AI Indicators": "status-ai",
        "Degraded": "status-degraded",
    }
    return mapping.get(status, "status-mixed")


def _verdict_card_class(verdict: str) -> str:
    if verdict in (
        "Likely Human-Made",
        "No Strong AI Artifacts Detected (Unverified Origin)",
    ):
        return "verdict-human"
    if verdict in (
        "Likely AI-Generated",
        "Likely AI-Generated (Metadata/C2PA Declared)",
    ):
        return "verdict-ai"
    return "verdict-inconclusive"


def _quick_pill_meta(status: str) -> tuple[str, str]:
    if status == "good":
        return "pill-good", "✓"
    if status == "warn":
        return "pill-warn", "!"
    return "pill-neutral", "•"


def _are_models_cached_fast(model_ids: tuple[str, ...]) -> bool:
    """Check local Hugging Face cache without importing torch/transformers/onnxruntime at startup."""
    for mid in model_ids:
        try:
            check_filename = config.get_model_cache_check_filename(mid)
            if not isinstance(
                try_to_load_from_cache(repo_id=mid, filename=check_filename), str
            ):
                return False
        except Exception:
            return False
    return True


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### Verification Pipeline")
        st.markdown(
            "Every image passes through **3 independent verification layers**:\n"
            "1. **Visual AI Ensemble** (Aspect-safe ONNX ViT-S/16 + SigLIP inference & attribution)\n"
            "2. **Frequency & Noise Residual** (2D FFT spectrum + high-pass noise consistency)\n"
            "3. **Provenance & ELA** (C2PA/JUMBF, XMP & PNG chunk assertions, EXIF camera tags, 90% JPEG ELA)"
        )
        st.divider()

        st.markdown("### Model Ensemble Status")
        active_ids = config.get_active_model_ids()
        for mid in active_ids:
            st.caption(f"• `{mid}`")
        if config.is_cloud_low_memory():
            st.caption("Runtime Profile: Cloud Low-Memory Mode (ONNX Single Backbone: detectra-openfake)")
        if _are_models_cached_fast(active_ids):
            st.success("Model weights cached locally.")
        else:
            st.info(
                "First scan downloads any uncached Hugging Face detector weights and caches them locally."
            )

        st.divider()
        st.markdown("### v2 Video Roadmap")
        st.caption(
            "Architected around unified `analyze_frame(image, raw_bytes, progress_callback)`. "
            "v2 (`engine/video.py`) adds OpenCV keyframe sampling, facial tracking, and temporal timeline aggregation."
        )


@st.cache_resource(show_spinner=False)
def _cache_detector_resource(model_id: str):
    """Hold loaded Hugging Face detector bundle in Streamlit's resource cache on scan."""
    from engine.classifier import get_detector_bundle

    return get_detector_bundle(model_id)


def _run_forensic_pipeline(loaded: LoadedImage) -> None:
    # Free previous report bitmaps before running a new scan
    if "forensic_report" in st.session_state:
        st.session_state.pop("forensic_report", None)
    gc.collect()

    active_ids = config.get_active_model_ids()
    ensemble_cached = _are_models_cached_fast(active_ids)

    with st.status(
        "Running Multi-Signal Forensic Analysis...", expanded=True
    ) as status_box:
        if not ensemble_cached:
            st.info(
                "Downloading uncached detector weights from Hugging Face on first run. "
                "Subsequent scans will run directly from local cache."
            )

        progress_bar = st.progress(0.0, text="Initializing forensic workspace...")
        step_log = st.empty()
        logged_steps: list[str] = []

        def on_progress(message: str, fraction: float) -> None:
            progress_bar.progress(fraction, text=message)
            if not logged_steps or logged_steps[-1] != message:
                logged_steps.append(message)
                step_log.markdown(
                    "\n".join(f"- {html.escape(step)}" for step in logged_steps)
                )

        from engine.analyzer import analyze_frame

        # Ensure active model(s) stay pinned in Streamlit's @st.cache_resource only when scanning
        for mid in active_ids:
            try:
                _cache_detector_resource(mid)
            except Exception:
                pass

        report = analyze_frame(
            loaded.image,
            raw_bytes=loaded.raw_bytes,
            progress_callback=on_progress,
            source_label=loaded.source_label,
            model_id=config.DEFAULT_MODEL_ID,
            include_visuals=True,
        )
        headline = report.friendly_title or report.verdict
        status_box.update(
            label=f"Scan complete — {headline}",
            state="complete",
            expanded=False,
        )

    st.session_state["forensic_report"] = report


def _render_consumer_verdict_card(report: ForensicReport) -> None:
    """Tier 1: Jargon-free verdict card with Human vs. AI bar and 3 plain quick checks."""
    verdict_cls = _verdict_card_class(report.verdict)
    title = html.escape(report.friendly_title or report.verdict)
    summary = html.escape(report.plain_summary or "")
    source = html.escape(report.source_label)

    ai_pct = max(0.0, min(100.0, float(report.ai_probability)))
    real_pct = round(100.0 - ai_pct, 1)
    marker_pct = max(2.0, min(98.0, ai_pct))

    pills_html = ""
    for item in report.quick_checks:
        pill_cls, icon = _quick_pill_meta(item.status)
        pills_html += (
            f'<div class="quick-pill {pill_cls}">'
            f'<span class="quick-pill-cat">{icon} {html.escape(item.category)}</span>'
            f'<span class="quick-pill-val">{html.escape(item.label)}</span>'
            f"</div>"
        )

    compression_note_html = ""
    if report.reliability in ("Medium", "Low"):
        compression_note_html = (
            '<div class="calm-inline-note">'
            "<strong>Note:</strong> This image was re-compressed (similar to WhatsApp/social media) "
            "or has reduced detail, which softens fine visual clues."
            "</div>"
        )

    st.markdown(
        f"""
        <div class="verdict-card {verdict_cls}">
          <div class="verdict-header-row">
            <div>
              <div class="verdict-kicker">Scan Result • {source}</div>
              <div class="verdict-badge">{title}</div>
            </div>
            <div class="verdict-meta-pills">
              <span class="meta-pill">Confidence: {html.escape(report.confidence_label)}</span>
              <span class="meta-pill">Scan Time: {report.processing_time_ms:.0f} ms</span>
            </div>
          </div>
          <div class="plain-summary">{summary}</div>
          <div class="prob-bar-wrapper">
            <div class="prob-bar-labels">
              <span>Likely Real ({real_pct:.1f}%)</span>
              <span>AI Likelihood ({ai_pct:.1f}%)</span>
            </div>
            <div class="prob-track">
              <div class="prob-marker" style="left: {marker_pct:.1f}%;"></div>
            </div>
          </div>
          <div class="quick-check-strip">{pills_html}</div>
          {compression_note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_technical_breakdown_section(report: ForensicReport) -> None:
    """Technical cards, model diagnostics table, and forensic trace (no nested expanders)."""
    st.markdown("#### Independent Verification Layers")
    cols = st.columns(len(report.signals))
    for col, signal in zip(cols, report.signals):
        badge_cls = _status_css_class(signal.status)
        score_pct = signal.score * 100.0
        weight_pct = signal.weight * 100.0
        conf_pct = signal.confidence * 100.0

        diag_html = ""
        if signal.name == "Visual AI Model" and report.model_diagnostics:
            parts = [
                f"{html.escape(m.model_id.split('/')[-1])}: {m.final_prob * 100:.1f}%"
                for m in report.model_diagnostics
            ]
            dis_pct = report.ensemble_disagreement * 100.0
            diag_html = (
                f'<div style="margin-top:0.55rem; padding-top:0.45rem; border-top:1px solid #e2e8f0; '
                f'font-size:0.78rem; color:#475569;">'
                f'<strong>Backbones:</strong> {" • ".join(parts)} '
                f"(Spread: {dis_pct:.1f}%)"
                f"</div>"
            )

        with col:
            st.markdown(
                f"""
                <div class="signal-card">
                  <div>
                    <div class="signal-card-top">
                      <div class="signal-name">{html.escape(signal.name)}</div>
                      <span class="signal-status-pill {badge_cls}">{html.escape(signal.status)}</span>
                    </div>
                    <div class="signal-score-row">
                      <span class="signal-score-val">{score_pct:.1f}%</span>
                      <span class="signal-weight-tag">Weight {weight_pct:.0f}% • Conf {conf_pct:.0f}%</span>
                    </div>
                    <div class="signal-summary">{html.escape(signal.summary)}</div>
                    {diag_html}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if report.model_diagnostics:
        st.write("")
        st.markdown("#### Model Diagnostics (Per-Backbone & Multi-Crop Breakdown)")
        visual_sig = next(
            (s for s in report.signals if s.name == "Visual AI Model"), None
        )
        v_details = (visual_sig.details or {}) if visual_sig else {}
        aspect_ratio = v_details.get("aspect_ratio")
        aspect_tiled = bool(v_details.get("aspect_tiling_applied", False))
        opposing_conflict = bool(v_details.get("opposing_conflict", False))
        low_mem_active = bool(v_details.get("low_memory_mode", config.is_cloud_low_memory()))
        dis_pct = report.ensemble_disagreement * 100.0

        if low_mem_active:
            st.info("Runtime Profile: Cloud Low-Memory Mode (ONNX Single Backbone: detectra-openfake)")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Internal Verdict", report.verdict)
        d2.metric("Reliability Tier", report.reliability)
        d3.metric("Ensemble Spread", f"{dis_pct:.1f}%")
        d4.metric(
            "Conflict Guardrail",
            "Active (Opposing)" if opposing_conflict else "Consensus / No Conflict",
        )

        if aspect_ratio is not None:
            if aspect_tiled:
                st.info(
                    f"Aspect-safe square tiles applied (ratio {float(aspect_ratio):.2f}:1) — "
                    "non-square image covered via proportional square tiles without aspect distortion."
                )
            else:
                st.caption(
                    f"Near-square aspect ratio ({float(aspect_ratio):.2f}:1) — centered square global view."
                )

        diag_rows = [
            {
                "Model ID": m.model_id,
                "Resolved AI Label": m.ai_label or "N/A",
                "Global View AI (%)": round(m.full_frame_prob * 100.0, 1),
                "Inner Crop Median (%)": round(m.crop_median_prob * 100.0, 1),
                "Combined Score (%)": round(m.final_prob * 100.0, 1),
            }
            for m in report.model_diagnostics
        ]
        st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)

        patch_scores = v_details.get("patch_scores", {})
        if patch_scores:
            st.caption("Averaged Aspect-Safe Tile & Inner Crop Scores:")
            patch_rows = [
                {"Crop View": k, "AI Likelihood (%)": round(float(v) * 100.0, 1)}
                for k, v in patch_scores.items()
            ]
            st.dataframe(pd.DataFrame(patch_rows), width="stretch", hide_index=True)

    st.write("")
    st.markdown("#### Technical Decision Trace")
    for bullet in report.reasoning_bullets:
        st.markdown(f"- {bullet}")


def _render_visual_proof_explorer(report: ForensicReport) -> None:
    visuals = report.visuals
    audit = report.quality_audit

    tab_heat, tab_fft, tab_ela, tab_meta = st.tabs(
        [
            "Attribution Heatmap",
            "Frequency Spectrum (2D FFT)",
            "Error Level Analysis (ELA)",
            "Metadata & Provenance Table",
        ]
    )

    with tab_heat:
        c1, c2 = st.columns(2)
        with c1:
            if visuals and visuals.original_image is not None:
                st.image(
                    visuals.original_image,
                    caption="Normalized Input Image",
                    width="stretch",
                )
        with c2:
            if visuals and visuals.heatmap_image is not None:
                st.image(
                    visuals.heatmap_image,
                    caption="AI-Trigger Attribution Overlay (Gated >= 35%)",
                    width="stretch",
                )
        st.markdown(
            """
            <div class="guide-callout">
              <strong>How to read the Attribution Heatmap:</strong>
              Warm amber/crimson highlights indicate spatial regions whose pixel gradients most strongly pushed
              the top-scoring vision detector toward an <em>Artificial / AI-Generated</em> prediction. When the ensemble AI score
              is below 35%, highlights are suppressed to avoid false triggers on normal clothing or backgrounds.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_fft:
        c1, c2 = st.columns(2)
        with c1:
            if visuals and visuals.original_image is not None:
                st.image(
                    visuals.original_image,
                    caption="Input Spatial Domain",
                    width="stretch",
                )
        with c2:
            if visuals and visuals.fft_image is not None:
                st.image(
                    visuals.fft_image,
                    caption="2D Log-Magnitude Frequency Spectrum (DC Centered)",
                    width="stretch",
                )
        fft_sig = next(
            (s for s in report.signals if "Frequency" in s.name),
            None,
        )
        if fft_sig and fft_sig.details:
            d = fft_sig.details
            n1, n2, n3, n4 = st.columns(4)
            n1.metric("Peak Z-Score", f"{d.get('max_peak_zscore', 0.0)}")
            n2.metric("HF Energy Ratio", f"{d.get('high_freq_energy_ratio', 0.0)}")
            n3.metric("Noise Floor (p25)", f"{d.get('noise_p25_std', 0.0)}")
            n4.metric("Noise Patch CV", f"{d.get('noise_patch_cv', 0.0)}")

        st.markdown(
            """
            <div class="guide-callout">
              <strong>What to look for in Frequency &amp; Noise Analysis:</strong>
              Bright symmetric dots or cross-hatch peaks indicate periodic upsampling grids, while unusually low noise floors
              or inconsistent patch-to-patch noise residuals indicate diffusion smoothing or compositing. A smooth 1/f curve
              acts as a neutral baseline and does not assume human origin on its own.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_ela:
        c1, c2 = st.columns(2)
        with c1:
            if visuals and visuals.original_image is not None:
                st.image(
                    visuals.original_image,
                    caption="Input Image",
                    width="stretch",
                )
        with c2:
            if visuals and visuals.ela_image is not None:
                st.image(
                    visuals.ela_image,
                    caption="Amplified 90%-JPEG Residual Map",
                    width="stretch",
                )
        st.markdown(
            """
            <div class="guide-callout">
              <strong>How to read Error Level Analysis (ELA):</strong>
              The image is re-saved in memory at 90% JPEG quality and subtracted from the input.
              Consistent texture brightness indicates uniform compression history, while sharply brighter rectangular or masked patches
              can signal localized splicing, inpainting, or composite edits.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_meta:
        orig_w = audit.original_width or audit.width
        orig_h = audit.original_height or audit.height
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Dimensions", f"{orig_w} × {orig_h}")
        m2.metric("Format", audit.format)
        m3.metric(
            "Est. JPEG Quality",
            f"{audit.estimated_jpeg_quality}/100"
            if audit.estimated_jpeg_quality is not None
            else "N/A (Lossless/Non-JPEG)",
        )
        m4.metric(
            "Bit Density",
            f"{audit.bits_per_pixel:.2f} bpp"
            if audit.bits_per_pixel is not None
            else "N/A",
        )
        if (
            audit.working_width
            and audit.working_height
            and (audit.working_width != orig_w or audit.working_height != orig_h)
        ):
            st.caption(
                f"Working analysis resolution capped at {audit.working_width} × {audit.working_height} "
                f"to conserve memory (original upload: {orig_w} × {orig_h})."
            )

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Provenance State", audit.provenance_state)
        p2.metric(
            "Camera Device",
            " ".join(x for x in (audit.camera_make, audit.camera_model) if x)
            or "Not Present",
        )
        p3.metric(
            "C2PA / JUMBF Markers",
            "Detected" if audit.has_c2pa_markers else "None Detected",
        )
        p4.metric(
            "AI Assertions Found",
            str(len(audit.c2pa_assertions)) if audit.c2pa_assertions else "0",
        )

        if audit.c2pa_assertions:
            st.error(
                "**Detected C2PA / XMP / Metadata AI Assertions:** "
                + ", ".join(f"`{item}`" for item in audit.c2pa_assertions)
            )

        if audit.exif_metadata:
            df = pd.DataFrame(
                [{"Tag": k, "Value": v} for k, v in audit.exif_metadata.items()]
            )
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.info(
                "No EXIF, PNG text chunks, or XMP metadata tags were found in this image "
                "(common on screenshots and social-media downloads)."
            )


def _render_export_section(report: ForensicReport) -> None:
    col_btn, col_info = st.columns([1, 2])
    json_payload = report.model_dump_json(indent=2)
    with col_btn:
        st.download_button(
            label="Download Forensic Report (JSON)",
            data=json_payload,
            file_name=f"forensic_report_{report.report_id}.json",
            mime="application/json",
            type="primary",
            width="stretch",
        )
    with col_info:
        st.caption(
            f"Report ID `{report.report_id}` • Schema v{report.schema_version} • "
            f"Generated {report.timestamp_utc}"
        )

    st.code(json_payload, language="json")


def main() -> None:
    st.set_page_config(
        page_title=config.APP_TITLE,
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _render_sidebar()

    st.markdown(
        f"""
        <div class="studio-hero">
          <div class="studio-hero-top">
            <div>
              <h1 class="studio-title">{html.escape(config.APP_TITLE)}</h1>
              <p class="studio-subtitle">{html.escape(config.APP_SUBTITLE)}</p>
            </div>
            <span class="version-pill">v{html.escape(config.APP_VERSION)} • Image Forensics (v2 Video Ready)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_upload, tab_url, tab_demo = st.tabs(
        ["Upload Image", "Direct Image URL", "1-Click Demo Mode"]
    )

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Drag and drop an image to inspect (JPG, PNG, WEBP)",
            type=list(config.SUPPORTED_EXTENSIONS),
            help=f"Maximum supported file size: {config.MAX_IMAGE_SIZE_MB} MB.",
        )
        if uploaded_file is not None:
            if uploaded_file.size > config.MAX_IMAGE_SIZE_BYTES:
                st.error(
                    f"Uploaded file is {uploaded_file.size / (1024 * 1024):.1f} MB, which exceeds "
                    f"the {config.MAX_IMAGE_SIZE_MB} MB safety limit. Please upload a smaller file."
                )
            else:
                col_prev, col_act = st.columns([1, 2])
                raw_bytes = uploaded_file.getvalue()
                try:
                    loaded_upload = load_image_from_bytes(
                        raw_bytes, source_label=uploaded_file.name
                    )
                    disp_w, disp_h = (
                        loaded_upload.original_size or loaded_upload.image.size
                    )
                    with col_prev:
                        st.image(
                            loaded_upload.image,
                            caption=f"{uploaded_file.name} ({disp_w}×{disp_h})",
                            width="stretch",
                        )
                    with col_act:
                        st.markdown(
                            f"**Ready to inspect:** `{uploaded_file.name}` "
                            f"({loaded_upload.detected_format}, {len(raw_bytes) / 1024:.1f} KB)"
                        )
                        if st.button(
                            "Run Multi-Signal Forensic Scan",
                            key="analyze_upload_btn",
                            type="primary",
                        ):
                            _run_forensic_pipeline(loaded_upload)
                except ImageLoadError as exc:
                    st.error(str(exc))

    with tab_url:
        url_input = st.text_input(
            "Direct Image URL (http:// or https://)",
            placeholder="https://example.com/sample-image.jpg",
        )
        if st.button("Fetch & Analyze URL", key="analyze_url_btn", type="primary"):
            try:
                with st.spinner("Fetching remote image safely..."):
                    loaded_url = load_image_from_url(url_input)
                _run_forensic_pipeline(loaded_url)
            except ImageLoadError as exc:
                st.error(str(exc))

    with tab_demo:
        st.caption(
            "Test the entire forensic pipeline offline with one click — no file upload required."
        )
        demo_cols = st.columns(len(DEMO_SAMPLE_SPECS))
        for col, spec in zip(demo_cols, DEMO_SAMPLE_SPECS):
            sample_loaded = get_demo_sample(spec.key)
            with col:
                st.markdown(
                    f"""
                    <div class="demo-card">
                      <span class="demo-badge">{html.escape(spec.badge)}</span>
                      <div style="font-weight:700; font-size:1rem; margin-bottom:0.3rem; color:#0f172a;">
                        {html.escape(spec.title)}
                      </div>
                      <div style="font-size:0.84rem; color:#334155; margin-bottom:0.45rem;">
                        {html.escape(spec.description)}
                      </div>
                      <div style="font-size:0.79rem; color:#475569;">
                        <strong>Focus:</strong> {html.escape(spec.expected_focus)}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.image(
                    sample_loaded.image,
                    caption=f"{sample_loaded.image.width}×{sample_loaded.image.height} {sample_loaded.detected_format}",
                    width="stretch",
                )
                if st.button(
                    f"Analyze {spec.title}",
                    key=f"demo_btn_{spec.key}",
                    type="primary",
                    width="stretch",
                ):
                    _run_forensic_pipeline(sample_loaded)

    report: ForensicReport | None = st.session_state.get("forensic_report")
    if report is not None:
        st.divider()
        # Tier 1: Consumer-Friendly Verdict Card (always visible)
        _render_consumer_verdict_card(report)

        # Tier 2: Separate top-level expanders (collapsed by default, never nested)
        with st.expander("Technical Breakdown & Model Diagnostics", expanded=False):
            _render_technical_breakdown_section(report)

        with st.expander(
            "Visual Forensic Maps (Heatmap, 2D FFT, ELA & Metadata)",
            expanded=False,
        ):
            _render_visual_proof_explorer(report)

        with st.expander("Export Forensic Report (JSON)", expanded=False):
            _render_export_section(report)


if __name__ == "__main__":
    main()
