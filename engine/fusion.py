"""Weighted reliability-aware multi-signal fusion engine with plain-English verdict mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config
from engine.classifier import ClassifierOutput, is_opposing_model_conflict
from engine.forensics import (
    ELAAnalysisResult,
    FFTAnalysisResult,
    build_provenance_ela_signal,
)
from engine.schemas import (
    ConfidenceLabel,
    QualityAudit,
    QuickCheckItem,
    SignalResult,
    SignalStatus,
    VerdictLabel,
)


@dataclass(frozen=True)
class FusionOutcome:
    """Calibrated probability, internal + consumer verdicts, signal cards, and reasoning."""

    verdict: VerdictLabel
    friendly_title: str
    plain_summary: str
    quick_checks: list[QuickCheckItem]
    ai_probability: float
    confidence_label: ConfidenceLabel
    signals: list[SignalResult]
    reasoning_bullets: list[str]


def _has_opposing_conflict(clf_output: ClassifierOutput) -> bool:
    """Check whether ensemble backbones cross opposing AI vs. Human sides."""
    if len(clf_output.model_diagnostics) >= 2:
        return is_opposing_model_conflict(
            [m.final_prob for m in clf_output.model_diagnostics]
        )
    # Fallback when unit tests construct ClassifierOutput directly without model_diagnostics
    return (
        clf_output.ensemble_disagreement > config.ENSEMBLE_DISAGREEMENT_THRESHOLD
        and clf_output.ai_probability >= 0.45
    )


def _resolve_ensemble_neural_state(
    clf_output: ClassifierOutput,
) -> tuple[float, bool, bool, float | None]:
    """Apply MODEL_WEIGHTS (75/25) and primary-AI disagreement safeguard.

    Returns `(effective_neural_score, models_conflict, primary_high_ai_override, primary_prob)`.
    """
    diags = clf_output.model_diagnostics
    if len(diags) < 2:
        score = float(np.clip(clf_output.ai_probability, 0.0, 1.0))
        return score, _has_opposing_conflict(clf_output), False, None

    # Recompute weighted mean using config.MODEL_WEIGHTS (75% primary / 25% secondary)
    weights = [
        config.MODEL_WEIGHTS.get(m.model_id, config.ENSEMBLE_BASE_WEIGHTS.get(m.model_id, 0.50))
        for m in diags
    ]
    total_w = max(sum(weights), 1e-8)
    weighted_score = float(
        np.clip(sum(m.final_prob * w for m, w in zip(diags, weights)) / total_w, 0.0, 1.0)
    )

    primary_diag = next((m for m in diags if m.model_id == config.ONNX_MODEL_ID), None)
    secondary_diags = [m for m in diags if m.model_id != config.ONNX_MODEL_ID]

    # When primary OpenFake detector (detectra-openfake) is strongly confident on AI (>=85%)
    # while an older secondary detector misses it, prioritize primary signal (90/10) instead
    # of locking into Inconclusive / Conflicting Signals or suppressing confidence.
    if (
        primary_diag is not None
        and secondary_diags
        and primary_diag.final_prob >= config.PRIMARY_HIGH_AI_THRESHOLD
        and min(m.final_prob for m in secondary_diags) <= config.ENSEMBLE_OPPOSING_LOW_THRESHOLD
    ):
        sec_mean = float(np.mean([m.final_prob for m in secondary_diags]))
        pw = config.PRIMARY_OVERRIDE_WEIGHT
        effective_score = float(
            np.clip(pw * primary_diag.final_prob + (1.0 - pw) * sec_mean, 0.0, 1.0)
        )
        return effective_score, False, True, float(primary_diag.final_prob)

    return weighted_score, _has_opposing_conflict(clf_output), False, (
        float(primary_diag.final_prob) if primary_diag is not None else None
    )


def _neural_signal_from_output(
    clf_output: ClassifierOutput,
    audit: QualityAudit,
    weight: float,
    models_conflict: bool,
    *,
    effective_score: float | None = None,
    primary_high_ai_override: bool = False,
    primary_prob: float | None = None,
) -> SignalResult:
    score = float(
        np.clip(
            effective_score if effective_score is not None else clf_output.ai_probability,
            0.0,
            1.0,
        )
    )
    disagreement = float(clf_output.ensemble_disagreement)

    if audit.reliability == "Low":
        confidence = 0.45
    elif audit.reliability == "Medium":
        confidence = 0.70
    else:
        confidence = 0.90

    decisiveness = abs(score - 0.5) * 2.0
    confidence = float(np.clip(confidence * (0.78 + 0.22 * decisiveness), 0.25, 0.98))

    if models_conflict:
        confidence = min(confidence, 0.45)

    pct = score * 100.0
    if audit.reliability == "Low" and 20.0 <= pct <= 80.0:
        status: SignalStatus = "Degraded"
    elif models_conflict:
        status = "Mixed"
    elif pct >= 70.0:
        status = "AI Indicators"
    elif pct >= 38.0:
        status = "Mixed"
    else:
        status = "Natural"

    coverage_pct = clf_output.hotspot_coverage * 100.0
    if clf_output.heatmap_image is None:
        attribution_note = "Attribution heatmap skipped (fast mode)."
    elif score < 0.35:
        attribution_note = "No significant spatial AI trigger regions detected."
    else:
        attribution_note = (
            f"Primary attribution focus: {clf_output.peak_region.lower()} "
            f"({coverage_pct:.0f}% frame salience)."
        )

    detector_label = (
        "Single-backbone multi-crop detector"
        if (clf_output.low_memory_mode or len(clf_output.model_diagnostics) == 1)
        else "Aspect-safe 75/25 multi-crop ensemble"
    )
    summary = (
        f"{detector_label} estimates {pct:.1f}% synthetic likelihood. "
        f"{attribution_note}"
    )
    if models_conflict:
        summary += (
            f" Ensemble models disagree ({disagreement * 100:.0f}% spread across opposing sides), "
            "capping visual confidence."
        )
    elif primary_high_ai_override and primary_prob is not None:
        summary += (
            f" Primary OpenFake detector is strongly confident ({primary_prob * 100:.1f}% AI) "
            "while legacy secondary detector missed synthetic cues."
        )
    elif disagreement > config.ENSEMBLE_DISAGREEMENT_THRESHOLD:
        summary += (
            f" Both detectors stay below the AI threshold ({disagreement * 100:.0f}% spread; low-AI consensus)."
        )
    if audit.reliability == "Low":
        summary += " Note: low input quality reduces classifier precision."

    return SignalResult(
        name="Visual AI Model",
        score=round(score, 4),
        confidence=round(confidence, 4),
        weight=round(weight, 4),
        status=status,
        summary=summary,
        details={
            "model_id": clf_output.model_id,
            "predicted_label": clf_output.predicted_label,
            "raw_scores": clf_output.raw_scores,
            "aspect_ratio": clf_output.aspect_ratio,
            "aspect_tiling_applied": clf_output.aspect_tiling_applied,
            "low_memory_mode": clf_output.low_memory_mode,
            "ensemble_disagreement": round(disagreement, 4),
            "opposing_conflict": models_conflict,
            "model_breakdown": clf_output.model_breakdown,
            "patch_scores": clf_output.patch_scores,
            "hotspot_coverage_pct": round(coverage_pct, 1),
            "peak_region": clf_output.peak_region,
        },
    )


def _build_friendly_verdict_and_checks(
    verdict: VerdictLabel,
    audit: QualityAudit,
    neural_score: float,
    fft_result: FFTAnalysisResult,
    ela_result: ELAAnalysisResult,
    models_conflict: bool,
    inconclusive_reason: str | None,
) -> tuple[str, str, list[QuickCheckItem]]:
    """Map technical verdict and sub-signals to plain-English consumer labels (zero jargon)."""
    if verdict == "Likely AI-Generated (Metadata/C2PA Declared)":
        friendly_title = "AI-Generated (Verified in File Data)"
        plain_summary = (
            "Embedded file information explicitly states that this image was created using an AI tool."
        )
    elif verdict == "Likely AI-Generated":
        friendly_title = "Likely AI-Generated"
        plain_summary = (
            "Our visual detectors found strong digital patterns consistent with AI-generated imagery."
        )
    elif verdict == "Likely Human-Made":
        friendly_title = "Likely Real Photo"
        plain_summary = (
            "No strong signs of AI generation were found, and the file includes authentic camera details."
        )
    elif verdict == "No Strong AI Artifacts Detected (Unverified Origin)":
        friendly_title = "Likely Real Photo (Unverified Source)"
        plain_summary = (
            "No strong signs of AI generation were found. Original camera details are missing, "
            "which is normal for images shared on WhatsApp or social media."
        )
    else:
        friendly_title = "Uncertain — Hard to Tell"
        if inconclusive_reason in ("recompression_band", "low_quality_unverified", "disagree_on_compressed"):
            plain_summary = (
                "Heavy image compression or reduced detail makes it hard to be sure whether this image is real or AI-generated."
            )
        elif inconclusive_reason == "model_conflict" or models_conflict:
            plain_summary = (
                "Our detectors saw mixed visual cues and did not agree, so a reliable answer isn't possible from this file alone."
            )
        else:
            plain_summary = (
                "Visual cues sit right in the middle between real photography and AI generation, so this result is uncertain."
            )

    # 3-Pill Quick Check Strip (zero raw percentages or technical terms)
    if models_conflict or (0.38 <= neural_score < 0.68):
        visual_check = QuickCheckItem(
            category="Visual Check", status="neutral", label="Mixed visual cues"
        )
    elif neural_score >= 0.68:
        visual_check = QuickCheckItem(
            category="Visual Check", status="warn", label="AI patterns detected"
        )
    else:
        visual_check = QuickCheckItem(
            category="Visual Check", status="good", label="Looks natural"
        )

    if fft_result.score >= 0.58 or ela_result.hotspot_ratio > config.ELA_UNVERIFIED_HOTSPOT_RATIO_THRESHOLD:
        texture_check = QuickCheckItem(
            category="Texture & Noise",
            status="warn",
            label="Unusual smoothing detected",
        )
    elif audit.reliability == "Low":
        texture_check = QuickCheckItem(
            category="Texture & Noise",
            status="neutral",
            label="Limited detail (compressed)",
        )
    else:
        texture_check = QuickCheckItem(
            category="Texture & Noise",
            status="good",
            label="Natural photo texture",
        )

    if audit.provenance_state == "AI Provenance Declared":
        origin_check = QuickCheckItem(
            category="File Origin", status="warn", label="AI tool tag detected"
        )
    elif audit.provenance_state == "Camera Provenance Present":
        origin_check = QuickCheckItem(
            category="File Origin", status="good", label="Camera info verified"
        )
    else:
        origin_check = QuickCheckItem(
            category="File Origin",
            status="neutral",
            label="Camera info missing (normal after sharing)",
        )

    return friendly_title, plain_summary, [visual_check, texture_check, origin_check]


def fuse_forensic_signals(
    classifier_output: ClassifierOutput,
    fft_result: FFTAnalysisResult,
    ela_result: ELAAnalysisResult,
    audit: QualityAudit,
) -> FusionOutcome:
    """Combine neural ensemble, asymmetric FFT/noise, and C2PA/EXIF provenance + ELA."""
    base_weights = dict(config.FUSION_WEIGHTS_BY_RELIABILITY[audit.reliability])

    unverified_neutral = (
        audit.provenance_state == "Unverified / Stripped Metadata"
        and ela_result.hotspot_ratio <= config.ELA_UNVERIFIED_HOTSPOT_RATIO_THRESHOLD
    )
    if unverified_neutral:
        target_prov_w = min(base_weights["provenance_ela"], config.UNVERIFIED_PROVENANCE_MAX_WEIGHT)
        freed_prov = max(0.0, base_weights["provenance_ela"] - target_prov_w)
        base_weights["provenance_ela"] = target_prov_w
        base_weights["neural"] += freed_prov * 0.75
        base_weights["frequency"] += freed_prov * 0.25

    effective_fft_score = max(0.50, float(fft_result.score))
    if fft_result.score <= 0.54:
        shift = base_weights["frequency"] * 0.65
        base_weights["frequency"] -= shift
        base_weights["neural"] += shift

    w_sum = sum(base_weights.values())
    for k in base_weights:
        base_weights[k] /= max(w_sum, 1e-8)

    effective_neural, models_conflict, primary_high_ai_override, primary_prob = (
        _resolve_ensemble_neural_state(classifier_output)
    )
    neural_signal = _neural_signal_from_output(
        classifier_output,
        audit,
        weight=base_weights["neural"],
        models_conflict=models_conflict,
        effective_score=effective_neural,
        primary_high_ai_override=primary_high_ai_override,
        primary_prob=primary_prob,
    )
    fft_signal = SignalResult(
        name="Frequency & Noise Residual",
        score=fft_result.score,
        confidence=fft_result.confidence,
        weight=round(base_weights["frequency"], 4),
        status=fft_result.status,
        summary=fft_result.summary,
        details=fft_result.details,
    )
    prov_ela_signal = build_provenance_ela_signal(
        audit=audit,
        ela_result=ela_result,
        weight=base_weights["provenance_ela"],
    )

    signals = [neural_signal, fft_signal, prov_ela_signal]

    effective_weights = np.array(
        [s.weight * (0.5 + 0.5 * s.confidence) for s in signals], dtype=np.float32
    )
    effective_weights /= max(float(effective_weights.sum()), 1e-8)

    fusion_scores = np.array(
        [neural_signal.score, effective_fft_score, prov_ela_signal.score],
        dtype=np.float32,
    )
    raw_fused = float(np.dot(effective_weights, fusion_scores))

    shrinkage = config.RELIABILITY_SHRINKAGE[audit.reliability]
    calibrated_score = 0.5 + (raw_fused - 0.5) * shrinkage
    ai_probability = round(float(np.clip(calibrated_score * 100.0, 0.0, 100.0)), 1)
    signal_disagreement = float(np.std(fusion_scores))

    disagreement = float(classifier_output.ensemble_disagreement)
    inconclusive_reason: str | None = None

    # 1. Hard AI Provenance Override (C2PA / XMP / PNG AI declarations)
    if audit.provenance_state == "AI Provenance Declared":
        ai_probability = max(ai_probability, config.PROVENANCE_OVERRIDE_MIN_PROBABILITY)
        ai_probability = round(min(ai_probability, 99.5), 1)
        verdict: VerdictLabel = "Likely AI-Generated (Metadata/C2PA Declared)"
        confidence_label: ConfidenceLabel = "High"
    # 2. High Reliability
    elif audit.reliability == "High":
        if models_conflict:
            verdict = "Inconclusive / Conflicting Signals"
            confidence_label = "Low"
            inconclusive_reason = "model_conflict"
        elif ai_probability >= config.HIGH_REL_AI_THRESHOLD:
            verdict = "Likely AI-Generated"
            confidence_label = (
                "High"
                if (
                    ai_probability >= 78.0
                    and signal_disagreement < config.SIGNAL_DISAGREEMENT_STD_THRESHOLD
                )
                else "Medium"
            )
        elif ai_probability < config.HIGH_REL_HUMAN_THRESHOLD:
            if audit.has_camera_exif:
                verdict = "Likely Human-Made"
                confidence_label = (
                    "High"
                    if (
                        ai_probability <= 26.0
                        and signal_disagreement < config.SIGNAL_DISAGREEMENT_STD_THRESHOLD
                    )
                    else "Medium"
                )
            else:
                verdict = "No Strong AI Artifacts Detected (Unverified Origin)"
                confidence_label = "Medium"
        else:
            verdict = "Inconclusive / Mixed Signals"
            confidence_label = "Low"
            inconclusive_reason = "mixed_band"
    # 3. Medium/Low Reliability (re-compressed / degraded media)
    else:
        strong_agreement = (
            disagreement <= config.ENSEMBLE_AGREEMENT_MAX_DISAGREEMENT
            or (audit.reliability == "Medium" and primary_high_ai_override)
        )
        if ai_probability >= config.DEGRADED_REL_AI_THRESHOLD and strong_agreement and not models_conflict:
            verdict = "Likely AI-Generated"
            confidence_label = "Medium" if audit.reliability == "Medium" else "Low"
        elif ai_probability < config.DEGRADED_REL_HUMAN_THRESHOLD and not models_conflict:
            if audit.reliability == "Low" and not audit.has_camera_exif:
                verdict = "Inconclusive / Re-Compressed Media"
                confidence_label = "Low"
                inconclusive_reason = "low_quality_unverified"
            elif audit.has_camera_exif:
                verdict = "Likely Human-Made"
                confidence_label = "Medium" if audit.reliability == "Medium" else "Low"
            else:
                verdict = "No Strong AI Artifacts Detected (Unverified Origin)"
                confidence_label = "Low"
        elif models_conflict or (ai_probability >= config.DEGRADED_REL_AI_THRESHOLD and not strong_agreement):
            verdict = "Inconclusive / Re-Compressed Media"
            confidence_label = "Low"
            inconclusive_reason = "disagree_on_compressed"
        else:
            verdict = "Inconclusive / Re-Compressed Media"
            confidence_label = "Low"
            inconclusive_reason = "recompression_band"

    friendly_title, plain_summary, quick_checks = _build_friendly_verdict_and_checks(
        verdict=verdict,
        audit=audit,
        neural_score=neural_signal.score,
        fft_result=fft_result,
        ela_result=ela_result,
        models_conflict=models_conflict,
        inconclusive_reason=inconclusive_reason,
    )

    bullets: list[str] = []

    if audit.provenance_state == "AI Provenance Declared":
        assertions_str = ", ".join(f"`{a}`" for a in audit.c2pa_assertions[:5])
        bullets.append(
            f"**Provenance Override Active:** Embedded C2PA/XMP/metadata explicitly declares AI generation "
            f"({assertions_str}). Metadata provenance overrides visual scores."
        )

    bullets.append(
        f"**Visual AI Ensemble ({neural_signal.score * 100:.1f}% AI likelihood):** "
        f"{neural_signal.summary}"
    )
    bullets.append(f"**Frequency & Noise Residual:** {fft_result.summary}")
    bullets.append(f"**Provenance & ELA ({audit.provenance_state}):** {prov_ela_signal.summary}")

    if models_conflict:
        bullets.append(
            f"**Opposing Model Conflict ({disagreement * 100:.1f}% spread):** "
            "Backbone detectors landed on opposing sides, capping visual confidence and "
            "preventing an overconfident false positive."
        )
    elif primary_high_ai_override and primary_prob is not None:
        bullets.append(
            f"**Primary OpenFake Safeguard ({primary_prob * 100:.1f}% AI):** "
            "Primary OpenFake detector strongly detected synthetic artifacts while the legacy "
            "secondary backbone missed them; ensemble fusion prioritized the primary signal (90/10)."
        )

    if verdict == "No Strong AI Artifacts Detected (Unverified Origin)":
        bullets.append(
            "**Origin Verification Guardrail:** Visual models found low synthetic artifact levels, "
            "but no verified camera EXIF provenance is present (common for PNGs or social uploads). "
            "Confidence is capped below High."
        )
    elif inconclusive_reason == "model_conflict":
        bullets.append(
            "**Conflicting Backbone Safeguard:** Image quality is High, but the neural detectors "
            f"disagree across opposing sides ({disagreement * 100:.1f}% spread), preventing a definitive verdict."
        )
    elif inconclusive_reason == "low_quality_unverified":
        bullets.append(
            "**Low-Quality Reliability Safeguard:** Severe compression or low resolution "
            f"(Reliability: {audit.reliability}) and missing camera EXIF reduce forensic certainty "
            f"even though the fused score is {ai_probability:.1f}% (<30%)."
        )
    elif inconclusive_reason == "disagree_on_compressed":
        bullets.append(
            "**Compressed Disagreement Safeguard:** Model divergence on re-compressed media "
            f"(spread {disagreement * 100:.1f}%) prevents a definitive AI or human claim."
        )
    elif inconclusive_reason == "recompression_band":
        bullets.append(
            "**Re-Compression Uncertainty Band:** Fused score "
            f"({ai_probability:.1f}%) falls inside the widened 30%–82% inconclusive band for "
            f"{audit.reliability}-reliability compressed media."
        )
    elif inconclusive_reason == "mixed_band":
        bullets.append(
            "**Ambiguous Signal Band:** Input reliability is High, but fused evidence falls in the "
            "middle 35%–72% zone without decisive AI or camera indicators."
        )

    if audit.warnings:
        bullets.append(
            f"**Reliability Guardrail ({audit.reliability}):** " + " ".join(audit.warnings)
        )
    elif (
        audit.provenance_state != "AI Provenance Declared"
        and not models_conflict
        and signal_disagreement >= config.SIGNAL_DISAGREEMENT_STD_THRESHOLD
    ):
        bullets.append(
            "**Cross-Signal Divergence:** Individual verification layers disagree appreciably, "
            "lowering overall verdict certainty."
        )

    return FusionOutcome(
        verdict=verdict,
        friendly_title=friendly_title,
        plain_summary=plain_summary,
        quick_checks=quick_checks,
        ai_probability=ai_probability,
        confidence_label=confidence_label,
        signals=signals,
        reasoning_bullets=bullets,
    )
