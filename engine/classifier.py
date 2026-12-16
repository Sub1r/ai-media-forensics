"""Multi-crop, disagreement-aware 2-model Hugging Face vision detector with attribution."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Lock
from typing import Any

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from scipy.ndimage import gaussian_filter
from transformers import AutoImageProcessor, AutoModelForImageClassification

import config
from engine.schemas import ModelDiagnostic

logger = logging.getLogger(__name__)
_MODEL_LOAD_LOCK = Lock()


@dataclass(frozen=True)
class DetectorBundle:
    """Loaded Hugging Face image processor, classification model, and device."""

    model_id: str
    processor: Any
    model: Any
    device: str


@dataclass(frozen=True)
class AspectView:
    """One aspect-preserving square view cropped from the source image."""

    name: str
    role: str  # "global" or "detail"
    box: tuple[int, int, int, int]
    image: Image.Image


@dataclass(frozen=True)
class ClassifierOutput:
    """Structured ensemble inference result, per-model diagnostics, and attribution map."""

    ai_probability: float
    human_probability: float
    predicted_label: str
    raw_scores: dict[str, float]
    heatmap_image: Image.Image | None
    hotspot_coverage: float
    peak_region: str
    model_id: str
    aspect_ratio: float = 1.0
    aspect_tiling_applied: bool = False
    ensemble_disagreement: float = 0.0
    model_diagnostics: list[ModelDiagnostic] = field(default_factory=list)
    model_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    patch_scores: dict[str, float] = field(default_factory=dict)


def is_model_cached(model_id: str = config.DEFAULT_MODEL_ID) -> bool:
    """Return True if the model config is already present in the local Hugging Face cache."""
    try:
        cached_path = try_to_load_from_cache(repo_id=model_id, filename="config.json")
        return isinstance(cached_path, str)
    except Exception:
        return False


def are_ensemble_models_cached(
    model_ids: tuple[str, ...] = config.ENSEMBLE_MODEL_IDS,
) -> bool:
    """Return True if all configured ensemble models exist in the local Hugging Face cache."""
    return all(is_model_cached(mid) for mid in model_ids)


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=4)
def _load_cached_bundle(model_id: str) -> DetectorBundle:
    with _MODEL_LOAD_LOCK:
        device = _select_device()
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForImageClassification.from_pretrained(model_id)
        model.eval()
        model.to(device)
        for param in model.parameters():
            param.requires_grad_(False)
        return DetectorBundle(
            model_id=model_id,
            processor=processor,
            model=model,
            device=device,
        )


def get_detector_bundle(model_id: str = config.DEFAULT_MODEL_ID) -> DetectorBundle:
    """Public accessor for one cached detector bundle (easy to monkeypatch in tests)."""
    return _load_cached_bundle(model_id)


def _resolve_ensemble_bundles(
    primary_model_id: str = config.DEFAULT_MODEL_ID,
) -> list[DetectorBundle]:
    """Load the 2-model ensemble with graceful fallback if a secondary model cannot load."""
    if primary_model_id == config.DEFAULT_MODEL_ID:
        candidate_ids = config.ENSEMBLE_MODEL_IDS
    else:
        candidate_ids = (primary_model_id,)

    bundles: list[DetectorBundle] = []
    seen_model_objects: set[int] = set()
    errors: list[str] = []

    for mid in candidate_ids:
        try:
            bundle = get_detector_bundle(mid)
            obj_id = id(bundle.model)
            if obj_id not in seen_model_objects:
                seen_model_objects.add(obj_id)
                bundles.append(bundle)
        except Exception as exc:
            logger.warning("Failed to load detector '%s': %s", mid, exc)
            errors.append(f"{mid}: {exc}")

    if not bundles:
        raise RuntimeError(
            "Unable to load any vision AI detector model: " + "; ".join(errors)
        )
    return bundles


_AI_CLASS_TOKENS = frozenset(k.lower() for k in config.AI_LABEL_KEYWORDS)
_HUMAN_CLASS_TOKENS = frozenset(k.lower() for k in config.HUMAN_LABEL_KEYWORDS)


def _matches_label_tokens(lower_label: str, tokens: frozenset[str]) -> bool:
    """Match exact label or separator/word-bounded token (never loose substrings)."""
    if lower_label in tokens:
        return True
    parts = {part for part in re.split(r"[^a-z0-9]+", lower_label) if part}
    if parts & tokens:
        return True
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", lower_label) is not None
        for tok in tokens
    )


def resolve_class_indices(
    id2label: dict[Any, str],
    num_classes: int,
) -> tuple[int, int, dict[int, str]]:
    """Strictly resolve AI and Human class indices from model.config.id2label.

    Raises ValueError rather than silently guessing when labels are missing or ambiguous.
    """
    if not id2label:
        raise ValueError(
            "Model config.id2label is empty; cannot unambiguously resolve AI vs. Human class indices."
        )

    normalized_labels: dict[int, str] = {}
    ai_matches: list[int] = []
    human_matches: list[int] = []

    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        label_str = str(raw_label).strip()
        normalized_labels[idx] = label_str
        lower = label_str.lower()

        is_ai = _matches_label_tokens(lower, _AI_CLASS_TOKENS)
        is_human = _matches_label_tokens(lower, _HUMAN_CLASS_TOKENS)

        if is_ai and is_human:
            raise ValueError(
                f"Ambiguous label '{label_str}' at index {idx} matches both AI and Human tokens "
                f"in id2label={id2label}."
            )
        if is_ai:
            ai_matches.append(idx)
        elif is_human:
            human_matches.append(idx)

    if len(ai_matches) != 1 or len(human_matches) != 1:
        raise ValueError(
            f"Cannot unambiguously map id2label={id2label} (num_classes={num_classes}) "
            f"to unique AI and Human indices (ai_matches={ai_matches}, human_matches={human_matches})."
        )

    ai_idx = ai_matches[0]
    human_idx = human_matches[0]
    if ai_idx == human_idx or not (0 <= ai_idx < num_classes) or not (0 <= human_idx < num_classes):
        raise ValueError(
            f"Resolved class indices (ai_idx={ai_idx}, human_idx={human_idx}) are invalid "
            f"for num_classes={num_classes}."
        )

    return ai_idx, human_idx, normalized_labels


# Backwards-compatible internal alias
_resolve_class_indices = resolve_class_indices


def _prepare_aspect_safe_views(
    image: Image.Image,
    crop_size: int = config.MULTI_CROP_SIZE,
) -> tuple[list[AspectView], float, bool]:
    """Build aspect-preserving square global tiles and 5 inner square detail crops."""
    w, h = image.size
    short_side = max(1, min(w, h))
    long_side = max(w, h)
    aspect_ratio = round(long_side / short_side, 3)
    aspect_tiling_applied = aspect_ratio > 1.25

    views: list[AspectView] = []
    seen_global: set[tuple[int, int, int, int]] = set()

    if not aspect_tiling_applied:
        x0 = (w - short_side) // 2
        y0 = (h - short_side) // 2
        box = (x0, y0, x0 + short_side, y0 + short_side)
        views.append(
            AspectView(
                name="Global Square",
                role="global",
                box=box,
                image=image.crop(box),
            )
        )
    elif h > w:
        # Tall portrait: centered square + upper/lower shifted square cover tiles
        max_y = max(0, h - short_side)
        shift_y = int(round(max_y * 0.10))
        y_candidates = [
            ("Global Upper Tile", shift_y),
            ("Global Center Tile", max_y // 2),
            ("Global Lower Tile", max_y - shift_y),
        ]
        for label, y0 in y_candidates:
            y0 = max(0, min(max_y, y0))
            box = (0, y0, short_side, y0 + short_side)
            if box not in seen_global:
                seen_global.add(box)
                views.append(
                    AspectView(name=label, role="global", box=box, image=image.crop(box))
                )
    else:
        # Wide landscape: centered square + left/right shifted square cover tiles
        max_x = max(0, w - short_side)
        shift_x = int(round(max_x * 0.10))
        x_candidates = [
            ("Global Left Tile", shift_x),
            ("Global Center Tile", max_x // 2),
            ("Global Right Tile", max_x - shift_x),
        ]
        for label, x0 in x_candidates:
            x0 = max(0, min(max_x, x0))
            box = (x0, 0, x0 + short_side, short_side)
            if box not in seen_global:
                seen_global.add(box)
                views.append(
                    AspectView(name=label, role="global", box=box, image=image.crop(box))
                )

    if short_side <= config.MULTI_CROP_MIN_DIMENSION:
        return views, aspect_ratio, aspect_tiling_applied

    # Inset >=8% from outer edges so watermarks/stock borders (>5% border) are excluded
    mx = max(1, int(round(w * config.INNER_CROP_BORDER_MARGIN_RATIO)))
    my = max(1, int(round(h * config.INNER_CROP_BORDER_MARGIN_RATIO)))
    safe_w = max(1, w - 2 * mx)
    safe_h = max(1, h - 2 * my)
    ps = min(crop_size, safe_w, safe_h, max(224, int(short_side * 0.72)))

    cx, cy = w // 2, h // 2
    min_x, max_x = mx, max(mx, w - mx - ps)
    min_y, max_y = my, max(my, h - my - ps)

    candidate_boxes = [
        ("Center Crop", (cx - ps // 2, cy - ps // 2)),
        ("Inner Top-Left", (min_x, min_y)),
        ("Inner Top-Right", (max_x, min_y)),
        ("Inner Bottom-Left", (min_x, max_y)),
        ("Inner Bottom-Right", (max_x, max_y)),
    ]

    seen_detail: set[tuple[int, int, int, int]] = set()
    for name, (x0, y0) in candidate_boxes:
        x0 = max(min_x, min(max_x, x0))
        y0 = max(min_y, min(max_y, y0))
        box = (x0, y0, x0 + ps, y0 + ps)
        if box not in seen_detail:
            seen_detail.add(box)
            views.append(
                AspectView(name=name, role="detail", box=box, image=image.crop(box))
            )

    return views, aspect_ratio, aspect_tiling_applied


def extract_multi_crops(
    image: Image.Image,
    crop_size: int = config.MULTI_CROP_SIZE,
) -> list[tuple[str, tuple[int, int, int, int], Image.Image]]:
    """Return aspect-safe square global tiles and inner detail crops."""
    views, _, _ = _prepare_aspect_safe_views(image, crop_size=crop_size)
    return [(v.name, v.box, v.image) for v in views]


def _preprocess_batch(processor: Any, images: list[Image.Image]) -> torch.Tensor:
    """Preprocess square PIL images without aspect-ratio distortion into one tensor batch."""
    square_images: list[Image.Image] = []
    for im in images:
        if im.width != im.height:
            s = min(im.size)
            x0 = (im.width - s) // 2
            y0 = (im.height - s) // 2
            square_images.append(im.crop((x0, y0, x0 + s, y0 + s)))
        else:
            square_images.append(im)

    try:
        inputs = processor(images=square_images, return_tensors="pt")
        return inputs["pixel_values"]
    except Exception:
        tensors = [
            processor(images=im, return_tensors="pt")["pixel_values"]
            for im in square_images
        ]
        return torch.cat(tensors, dim=0)


def _aggregate_view_scores(
    global_probs: list[float],
    detail_probs: list[float],
) -> tuple[float, float, float]:
    """Balanced 50/50 blend of median global tile score and median detail crop score."""
    global_view_prob = float(np.median(global_probs))
    detail_crop_prob = float(np.median(detail_probs)) if detail_probs else global_view_prob
    final_prob = float(np.clip(0.50 * global_view_prob + 0.50 * detail_crop_prob, 0.0, 1.0))
    return final_prob, round(global_view_prob, 4), round(detail_crop_prob, 4)


def _apply_forensic_colormap(saliency_2d: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] saliency values to an RGB heat palette (indigo->cyan->amber->red)."""
    stops = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [18, 24, 58],     # deep slate-indigo
            [14, 165, 233],   # cyan-blue
            [250, 204, 21],   # amber-gold
            [249, 115, 22],   # vivid orange
            [220, 38, 38],    # crimson highlight
        ],
        dtype=np.float32,
    )
    flat = np.clip(saliency_2d.ravel(), 0.0, 1.0)
    rgb = np.empty((flat.size, 3), dtype=np.float32)
    for ch in range(3):
        rgb[:, ch] = np.interp(flat, stops, colors[:, ch])
    return rgb.reshape((*saliency_2d.shape, 3))


def _describe_peak_region(saliency_norm: np.ndarray) -> str:
    if float(saliency_norm.max()) < 0.18:
        return "No significant AI trigger regions"

    h, w = saliency_norm.shape
    y0, y1 = int(h * 0.25), int(h * 0.75)
    x0, x1 = int(w * 0.25), int(w * 0.75)

    center_mean = float(saliency_norm[y0:y1, x0:x1].mean())
    mask = np.ones((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = False
    border_mean = float(saliency_norm[mask].mean()) if mask.any() else center_mean

    if center_mean > border_mean * 1.25:
        return "Central focal subject"
    if border_mean > center_mean * 1.25:
        return "Background & peripheral textures"
    return "Distributed across frame"


def _compute_view_saliency(bundle: DetectorBundle, view_img: Image.Image) -> np.ndarray | None:
    """Backpropagate AI margin logit on a single view to extract spatial pixel gradients."""
    inputs = _preprocess_batch(bundle.processor, [view_img])
    pixel_values = inputs.to(bundle.device).clone().detach()
    pixel_values.requires_grad_(True)

    bundle.model.zero_grad(set_to_none=True)
    outputs = bundle.model(pixel_values=pixel_values)
    logits = outputs.logits

    num_classes = int(logits.shape[-1])
    id2label = getattr(getattr(bundle.model, "config", None), "id2label", {}) or {}
    ai_idx, human_idx, _ = resolve_class_indices(id2label, num_classes)

    target = logits[0, ai_idx] - logits[0, human_idx]

    if target.requires_grad:
        target.backward()
        if pixel_values.grad is not None:
            grad_tensor = pixel_values.grad[0].detach().abs().max(dim=0).values
            return grad_tensor.cpu().numpy()
    return None


def _build_heatmap_overlay(
    original_image: Image.Image,
    raw_saliency: np.ndarray | None,
    ai_score: float,
    patch_box: tuple[int, int, int, int] | None = None,
) -> tuple[Image.Image, float, str]:
    """Generate saliency heatmap gated by actual AI score to prevent false corner hotspots."""
    rgb_img = original_image.convert("RGB")
    orig_arr = np.asarray(rgb_img, dtype=np.float32)

    # Only highlight trigger regions when ensemble AI score >= 35%
    if (
        ai_score < 0.35
        or raw_saliency is None
        or float(np.max(raw_saliency)) <= 1e-12
    ):
        return rgb_img.copy(), 0.0, "No significant AI trigger regions"

    signal_strength = float(np.clip((ai_score - 0.35) / 0.35, 0.25, 1.0))

    smoothed = gaussian_filter(raw_saliency.astype(np.float32), sigma=4.5)
    low_ref = float(np.percentile(smoothed, 40))
    high_ref = float(np.percentile(smoothed, 99.5))
    if high_ref - low_ref <= 1e-7:
        norm_small = np.full_like(smoothed, 0.75 * signal_strength, dtype=np.float32)
    else:
        norm_small = (
            np.clip((smoothed - low_ref) / (high_ref - low_ref), 0.0, 1.0)
            * signal_strength
        )

    full_saliency = np.zeros((rgb_img.height, rgb_img.width), dtype=np.float32)
    if patch_box is not None and patch_box != (0, 0, rgb_img.width, rgb_img.height):
        x0, y0, x1, y1 = patch_box
        pw = max(1, x1 - x0)
        ph = max(1, y1 - y0)
        patch_pil = Image.fromarray((norm_small * 255.0).astype(np.uint8), mode="L").resize(
            (pw, ph), Image.Resampling.BICUBIC
        )
        full_saliency[y0:y1, x0:x1] = np.asarray(patch_pil, dtype=np.float32) / 255.0
    else:
        sal_pil = Image.fromarray((norm_small * 255.0).astype(np.uint8), mode="L").resize(
            rgb_img.size, Image.Resampling.BICUBIC
        )
        full_saliency = np.asarray(sal_pil, dtype=np.float32) / 255.0

    hotspot_coverage = float((full_saliency >= 0.40).mean())
    peak_region = _describe_peak_region(full_saliency)

    heat_rgb = _apply_forensic_colormap(full_saliency)
    alpha = (0.04 + 0.66 * np.power(full_saliency, 1.15))[..., None] * signal_strength
    dimmed_orig = orig_arr * (1.0 - 0.12 * signal_strength)
    blended = np.clip((1.0 - alpha) * dimmed_orig + alpha * heat_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB"), hotspot_coverage, peak_region


def is_opposing_model_conflict(model_scores: list[float]) -> bool:
    """Return True only when ensemble models cross opposing sides or diverge >60%.

    When all models score below 55%, treat the result as low-AI consensus rather than
    forcing an inconclusive conflict lock.
    """
    if len(model_scores) < 2:
        return False
    max_s = max(model_scores)
    min_s = min(model_scores)
    spread = max_s - min_s
    if max_s < config.ENSEMBLE_LOW_AI_CONSENSUS_MAX:
        return False
    return (
        spread > config.ENSEMBLE_DISAGREEMENT_THRESHOLD
        and max_s >= config.ENSEMBLE_OPPOSING_HIGH_THRESHOLD
        and min_s <= config.ENSEMBLE_OPPOSING_LOW_THRESHOLD
    ) or (spread > config.ENSEMBLE_EXTREME_DISAGREEMENT_THRESHOLD)


def predict_with_attribution(
    image: Image.Image,
    model_id: str = config.DEFAULT_MODEL_ID,
    *,
    compute_heatmap: bool = True,
) -> ClassifierOutput:
    """Run batched multi-crop 2-model ensemble inference with optional saliency heatmap."""
    rgb_image = image.convert("RGB")
    bundles = _resolve_ensemble_bundles(primary_model_id=model_id)

    views, aspect_ratio, aspect_tiling_applied = _prepare_aspect_safe_views(rgb_image)
    view_names = [v.name for v in views]
    view_boxes = [v.box for v in views]
    view_images = [v.image for v in views]
    global_indices = [i for i, v in enumerate(views) if v.role == "global"]
    detail_indices = [i for i, v in enumerate(views) if v.role == "detail"]

    model_scores: list[tuple[DetectorBundle, float, float]] = []
    model_diagnostics: list[ModelDiagnostic] = []
    model_breakdown: dict[str, dict[str, Any]] = {}
    patch_scores_out: dict[str, list[float]] = {name: [] for name in view_names}

    best_bundle = bundles[0]
    best_model_score = -1.0
    best_view_idx = 0
    best_view_score = -1.0

    for bundle in bundles:
        batch_tensor = _preprocess_batch(bundle.processor, view_images).to(bundle.device)
        with torch.inference_mode():
            outputs = bundle.model(pixel_values=batch_tensor)
            logits = outputs.logits

        num_classes = int(logits.shape[-1])
        id2label = getattr(getattr(bundle.model, "config", None), "id2label", {}) or {}
        ai_idx, _, label_map = resolve_class_indices(id2label, num_classes)
        ai_label_str = f"{ai_idx}:{label_map[ai_idx]}"

        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        view_ai_probs = [float(probs[i, ai_idx]) for i in range(len(views))]
        global_probs = [view_ai_probs[i] for i in global_indices]
        detail_probs = [view_ai_probs[i] for i in detail_indices]

        final_prob, global_prob, detail_prob = _aggregate_view_scores(
            global_probs, detail_probs
        )

        weight = config.ENSEMBLE_BASE_WEIGHTS.get(bundle.model_id, 0.50)
        model_scores.append((bundle, final_prob, weight))
        model_diagnostics.append(
            ModelDiagnostic(
                model_id=bundle.model_id,
                ai_label=ai_label_str,
                full_frame_prob=round(global_prob, 4),
                crop_median_prob=round(detail_prob, 4),
                final_prob=round(final_prob, 4),
            )
        )
        model_breakdown[bundle.model_id] = {
            "ai_label": ai_label_str,
            "global_view_prob": round(global_prob, 4),
            "crop_median_prob": round(detail_prob, 4),
            "final_prob": round(final_prob, 4),
        }

        if final_prob > best_model_score:
            best_model_score = final_prob
            best_bundle = bundle

        for idx, (v_name, v_score) in enumerate(zip(view_names, view_ai_probs)):
            patch_scores_out[v_name].append(v_score)
            if v_score > best_view_score:
                best_view_score = v_score
                best_view_idx = idx

    # Ensemble average (NEVER max(model_a, model_b)) + explicit disagreement tracking
    total_w = sum(w for _, _, w in model_scores)
    ensemble_ai = float(
        sum(score * w for _, score, w in model_scores) / max(total_w, 1e-8)
    )
    ensemble_ai = float(np.clip(ensemble_ai, 0.0, 1.0))
    ensemble_human = float(np.clip(1.0 - ensemble_ai, 0.0, 1.0))

    ai_values = [score for _, score, _ in model_scores]
    ensemble_disagreement = (
        float(max(ai_values) - min(ai_values)) if len(ai_values) >= 2 else 0.0
    )
    predicted_label = "artificial" if ensemble_ai >= 0.50 else "human"

    # Compute saliency attribution only when requested and ensemble AI >= 35%
    if not compute_heatmap:
        heatmap_image: Image.Image | None = None
        hotspot_coverage = 0.0
        peak_region = "Skipped (fast mode)"
    elif ensemble_ai < 0.35:
        heatmap_image = rgb_image.copy()
        hotspot_coverage = 0.0
        peak_region = "No significant AI trigger regions"
    else:
        center_global_idx = global_indices[len(global_indices) // 2] if global_indices else 0
        models_conflict = is_opposing_model_conflict(ai_values)
        saliency_view_idx = (
            center_global_idx if models_conflict else best_view_idx
        )
        saliency_map = _compute_view_saliency(best_bundle, view_images[saliency_view_idx])
        heatmap_image, hotspot_coverage, peak_region = _build_heatmap_overlay(
            rgb_image,
            saliency_map,
            ai_score=ensemble_ai,
            patch_box=view_boxes[saliency_view_idx],
        )

    averaged_patches = {
        name: round(float(np.mean(vals)), 4)
        for name, vals in patch_scores_out.items()
        if vals
    }
    ensemble_label = " + ".join(b.model_id for b in bundles)

    return ClassifierOutput(
        ai_probability=round(ensemble_ai, 4),
        human_probability=round(ensemble_human, 4),
        predicted_label=predicted_label,
        raw_scores={
            "artificial": round(ensemble_ai, 4),
            "human": round(ensemble_human, 4),
        },
        heatmap_image=heatmap_image,
        hotspot_coverage=round(hotspot_coverage, 4),
        peak_region=peak_region,
        model_id=ensemble_label,
        aspect_ratio=aspect_ratio,
        aspect_tiling_applied=aspect_tiling_applied,
        ensemble_disagreement=round(ensemble_disagreement, 4),
        model_diagnostics=model_diagnostics,
        model_breakdown=model_breakdown,
        patch_scores=averaged_patches,
    )
