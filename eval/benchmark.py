"""Automated perturbation robustness benchmark for AI Media Forensics Studio."""

from __future__ import annotations

import argparse
import io
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.stats import rankdata

# Ensure project root is importable when invoked as `python eval/benchmark.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from engine.analyzer import analyze_frame
from utils.image_loader import LoadedImage, load_image_from_bytes
from utils.samples import get_demo_sample

PERTURBATION_CONDITIONS: tuple[str, ...] = (
    "original",
    "metadata_stripped",
    "whatsapp_simulation",
    "heavy_compression",
)

CONDITION_LABELS: dict[str, str] = {
    "original": "Original",
    "metadata_stripped": "Metadata Stripped",
    "whatsapp_simulation": "WhatsApp Simulation",
    "heavy_compression": "Heavy Compression",
}

AI_VERDICTS: frozenset[str] = frozenset(
    {
        "Likely AI-Generated",
        "Likely AI-Generated (Metadata/C2PA Declared)",
    }
)
REAL_VERDICTS: frozenset[str] = frozenset(
    {
        "Likely Human-Made",
        "No Strong AI Artifacts Detected (Unverified Origin)",
    }
)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
)


def _strip_to_clean_rgb(image: Image.Image) -> Image.Image:
    """Create a fresh RGB image buffer with zero EXIF, ICC, XMP, or PNG metadata."""
    rgb = image.convert("RGB")
    return Image.frombytes("RGB", rgb.size, rgb.tobytes())


def _resize_max_side(image: Image.Image, max_side: int) -> Image.Image:
    w, h = image.size
    if max(w, h) <= max_side:
        return image
    scale = max_side / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def apply_perturbation(
    raw_bytes: bytes,
    condition: str,
    source_name: str,
) -> LoadedImage:
    """Apply one standardized real-world perturbation condition to an encoded image."""
    base_loaded = load_image_from_bytes(raw_bytes, source_label=source_name)
    label = CONDITION_LABELS.get(condition, condition)

    if condition == "original":
        return LoadedImage(
            image=base_loaded.image,
            raw_bytes=raw_bytes,
            source_label=f"{source_name} [{label}]",
            detected_format=base_loaded.detected_format,
        )

    clean_rgb = _strip_to_clean_rgb(base_loaded.image)
    buf = io.BytesIO()

    if condition == "metadata_stripped":
        clean_rgb.save(buf, format="PNG")
    elif condition == "whatsapp_simulation":
        resized = _resize_max_side(clean_rgb, max_side=1280)
        resized.save(buf, format="JPEG", quality=72)
    elif condition == "heavy_compression":
        resized = _resize_max_side(clean_rgb, max_side=640)
        resized.save(buf, format="JPEG", quality=40)
    else:
        raise ValueError(f"Unknown perturbation condition: {condition!r}")

    return load_image_from_bytes(
        buf.getvalue(),
        source_label=f"{source_name} [{label}]",
    )


def _compute_roc_auc(y_true: list[int], y_scores: list[float]) -> float | None:
    """Compute ROC-AUC using average-rank Mann-Whitney U without crashing on single class."""
    arr_y = np.asarray(y_true, dtype=np.int32)
    arr_s = np.asarray(y_scores, dtype=np.float64)
    n_pos = int((arr_y == 1).sum())
    n_neg = int((arr_y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    ranks = rankdata(arr_s, method="average")
    pos_rank_sum = float(ranks[arr_y == 1].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(float(auc), 4)


def compute_condition_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute accuracy, ROC-AUC, FPR, FNR, inconclusive rate, and latency for one condition."""
    total = len(records)
    if total == 0:
        return {
            "samples": 0,
            "decisive_accuracy_pct": None,
            "roc_auc": None,
            "false_positive_rate_pct": None,
            "false_negative_rate_pct": None,
            "inconclusive_rate_pct": None,
            "avg_latency_ms": None,
        }

    y_true = [1 if r["true_label"] == "ai" else 0 for r in records]
    y_scores = [float(r["ai_probability"]) / 100.0 for r in records]

    real_records = [r for r in records if r["true_label"] == "real"]
    ai_records = [r for r in records if r["true_label"] == "ai"]

    fp_count = sum(1 for r in real_records if r["verdict"] in AI_VERDICTS)
    fn_count = sum(1 for r in ai_records if r["verdict"] in REAL_VERDICTS)
    inconclusive_count = sum(
        1
        for r in records
        if r["verdict"] not in AI_VERDICTS and r["verdict"] not in REAL_VERDICTS
    )

    decisive_records = [
        r
        for r in records
        if r["verdict"] in AI_VERDICTS or r["verdict"] in REAL_VERDICTS
    ]
    decisive_correct = sum(
        1
        for r in decisive_records
        if (r["true_label"] == "ai" and r["verdict"] in AI_VERDICTS)
        or (r["true_label"] == "real" and r["verdict"] in REAL_VERDICTS)
    )

    decisive_acc = (
        round((decisive_correct / len(decisive_records)) * 100.0, 1)
        if decisive_records
        else None
    )
    fpr = round((fp_count / len(real_records)) * 100.0, 1) if real_records else None
    fnr = round((fn_count / len(ai_records)) * 100.0, 1) if ai_records else None
    inc_rate = round((inconclusive_count / total) * 100.0, 1)
    avg_latency = round(
        float(np.mean([float(r["latency_ms"]) for r in records])), 1
    )

    return {
        "samples": total,
        "decisive_accuracy_pct": decisive_acc,
        "roc_auc": _compute_roc_auc(y_true, y_scores),
        "false_positive_rate_pct": fpr,
        "false_negative_rate_pct": fnr,
        "inconclusive_rate_pct": inc_rate,
        "avg_latency_ms": avg_latency,
    }


def _discover_dataset_items(
    data_dir: Path,
    max_per_class: int | None = None,
) -> list[tuple[str, str, bytes]]:
    """Collect `(filename, true_label, raw_bytes)` items from `data_dir/real` and `data_dir/ai`."""
    items: list[tuple[str, str, bytes]] = []
    for label_name in ("real", "ai"):
        cls_dir = data_dir / label_name
        if not cls_dir.exists():
            continue
        files = sorted(
            p
            for p in cls_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if max_per_class is not None:
            files = files[:max_per_class]
        for path in files:
            items.append((path.name, label_name, path.read_bytes()))
    return items


def generate_synthetic_smoke_items(
    max_per_class: int | None = None,
) -> list[tuple[str, str, bytes]]:
    """Generate deterministic in-memory samples for CI / smoke verification without dataset files."""
    cam = get_demo_sample("camera_photo")
    ai_art = get_demo_sample("ai_artifact_sample")

    # Second real variant: cropped landscape camera capture with EXIF
    w, h = cam.image.size
    crop_real = cam.image.crop((0, int(h * 0.2), w, int(h * 0.85)))
    exif = Image.Exif()
    exif[0x010F] = "Canon"
    exif[0x0110] = "EOS R6"
    exif[0x829A] = (1, 320)
    exif[0x8827] = 200
    real2_buf = io.BytesIO()
    crop_real.save(real2_buf, format="JPEG", quality=92, exif=exif.tobytes())

    # Second AI variant: smooth synthetic gradient PNG without C2PA tags to test visual/texture paths
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    grad = np.stack(
        [
            120.0 + 90.0 * np.sin(xx / 90.0),
            70.0 + 110.0 * np.cos(yy / 110.0),
            165.0 + 60.0 * np.sin((xx + yy) / 130.0),
        ],
        axis=-1,
    )
    ai2_img = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8), mode="RGB")
    ai2_buf = io.BytesIO()
    ai2_img.save(ai2_buf, format="PNG")

    real_items = [
        ("smoke_real_camera_1.jpg", "real", cam.raw_bytes),
        ("smoke_real_camera_2.jpg", "real", real2_buf.getvalue()),
    ]
    ai_items = [
        ("smoke_ai_c2pa_1.png", "ai", ai_art.raw_bytes),
        ("smoke_ai_smooth_2.png", "ai", ai2_buf.getvalue()),
    ]
    if max_per_class is not None:
        real_items = real_items[:max_per_class]
        ai_items = ai_items[:max_per_class]
    return real_items + ai_items


def _fmt_metric(val: float | int | None, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val}{suffix}"


def _format_backbones_cell(diags: list[dict[str, Any]]) -> str:
    if not diags:
        return "N/A"
    return ", ".join(
        f"{d['model_id'].split('/')[-1]}={d['final_prob'] * 100:.1f}%"
        for d in diags
    )


def render_markdown_summary(
    summary_payload: dict[str, Any],
    all_records: list[dict[str, Any]],
) -> str:
    """Format portfolio-ready Markdown benchmark table and Top Errors breakdown."""
    lines: list[str] = [
        "# AI Media Forensics Studio — Perturbation Robustness Benchmark",
        "",
        f"- **Generated (UTC):** {summary_payload['timestamp_utc']}",
        f"- **Mode:** `{summary_payload['mode']}`",
        f"- **Models:** `{summary_payload['model_ids']}`",
        f"- **Fast Inference (`compute_heatmap=False`):** Enabled",
        f"- **Total Scans:** {summary_payload['total_scans']}",
        "",
        "## Per-Condition Robustness Metrics",
        "",
        "| Condition | Samples | Decisive Accuracy (%) | ROC-AUC | False Positive Rate (%) | False Negative Rate (%) | Inconclusive Rate (%) | Avg Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cond in PERTURBATION_CONDITIONS:
        m = summary_payload["conditions"].get(cond, {})
        label = CONDITION_LABELS[cond]
        lines.append(
            f"| {label} | {m.get('samples', 0)} | "
            f"{_fmt_metric(m.get('decisive_accuracy_pct'), '%')} | "
            f"{_fmt_metric(m.get('roc_auc'))} | "
            f"{_fmt_metric(m.get('false_positive_rate_pct'), '%')} | "
            f"{_fmt_metric(m.get('false_negative_rate_pct'), '%')} | "
            f"{_fmt_metric(m.get('inconclusive_rate_pct'), '%')} | "
            f"{_fmt_metric(m.get('avg_latency_ms'), ' ms')} |"
        )

    false_positives = sorted(
        [r for r in all_records if r.get("error_type") == "FP"],
        key=lambda r: float(r["ai_probability"]),
        reverse=True,
    )[:5]
    false_negatives = sorted(
        [r for r in all_records if r.get("error_type") == "FN"],
        key=lambda r: float(r["ai_probability"]),
    )[:5]

    lines.extend(["", "## Top Errors", "", "### Worst False Positives (Real Flagged as AI)", ""])
    if false_positives:
        lines.extend(
            [
                "| File | Condition | Verdict | AI Prob (%) | Per-Backbone Scores |",
                "| :--- | :--- | :--- | ---: | :--- |",
            ]
        )
        for r in false_positives:
            lines.append(
                f"| `{r['filename']}` | {CONDITION_LABELS[r['condition']]} | "
                f"{r['verdict']} | {r['ai_probability']:.1f}% | "
                f"{_format_backbones_cell(r.get('model_diagnostics', []))} |"
            )
    else:
        lines.append("_None observed in this run._")

    lines.extend(["", "### Worst False Negatives (AI Flagged as Real)", ""])
    if false_negatives:
        lines.extend(
            [
                "| File | Condition | Verdict | AI Prob (%) | Per-Backbone Scores |",
                "| :--- | :--- | :--- | ---: | :--- |",
            ]
        )
        for r in false_negatives:
            lines.append(
                f"| `{r['filename']}` | {CONDITION_LABELS[r['condition']]} | "
                f"{r['verdict']} | {r['ai_probability']:.1f}% | "
                f"{_format_backbones_cell(r.get('model_diagnostics', []))} |"
            )
    else:
        lines.append("_None observed in this run._")

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    data_dir: Path,
    output_dir: Path,
    *,
    max_per_class: int | None = None,
    synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Execute perturbation benchmark and write JSON + Markdown summary reports."""
    if synthetic_smoke:
        items = generate_synthetic_smoke_items(max_per_class=max_per_class)
        mode = "synthetic-smoke"
    else:
        items = _discover_dataset_items(data_dir, max_per_class=max_per_class)
        mode = "dataset"
        if not items:
            raise FileNotFoundError(
                f"No images found under '{data_dir / 'real'}' or '{data_dir / 'ai'}'. "
                "Add test images or pass `--synthetic-smoke` for an automated check."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    model_ids_used = " + ".join(config.ENSEMBLE_MODEL_IDS)

    total_scans = len(items) * len(PERTURBATION_CONDITIONS)
    done = 0
    started_all = time.perf_counter()

    for filename, true_label, raw_bytes in items:
        for condition in PERTURBATION_CONDITIONS:
            done += 1
            try:
                loaded = apply_perturbation(raw_bytes, condition, source_name=filename)
                report = analyze_frame(
                    loaded.image,
                    raw_bytes=loaded.raw_bytes,
                    source_label=loaded.source_label,
                    include_visuals=False,
                    compute_heatmap=False,
                )
                model_ids_used = report.model_id

                error_type: str | None = None
                if true_label == "real" and report.verdict in AI_VERDICTS:
                    error_type = "FP"
                elif true_label == "ai" and report.verdict in REAL_VERDICTS:
                    error_type = "FN"

                record = {
                    "filename": filename,
                    "true_label": true_label,
                    "condition": condition,
                    "verdict": report.verdict,
                    "friendly_title": report.friendly_title,
                    "ai_probability": report.ai_probability,
                    "reliability": report.reliability,
                    "provenance_state": report.quality_audit.provenance_state,
                    "latency_ms": report.processing_time_ms,
                    "ensemble_disagreement": report.ensemble_disagreement,
                    "model_diagnostics": [
                        m.model_dump() for m in report.model_diagnostics
                    ],
                    "error_type": error_type,
                }
                all_records.append(record)
                print(
                    f"[{done}/{total_scans}] {filename} ({condition}) -> "
                    f"{report.verdict} ({report.ai_probability:.1f}%, {report.processing_time_ms:.0f} ms)"
                )
            except Exception as exc:
                print(
                    f"[{done}/{total_scans}] ERROR on {filename} ({condition}): {exc}",
                    file=sys.stderr,
                )

    condition_metrics: dict[str, dict[str, Any]] = {}
    for cond in PERTURBATION_CONDITIONS:
        cond_records = [r for r in all_records if r["condition"] == cond]
        condition_metrics[cond] = compute_condition_metrics(cond_records)

    total_elapsed_s = round(time.perf_counter() - started_all, 2)
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "model_ids": model_ids_used,
        "total_images": len(items),
        "total_scans": len(all_records),
        "total_wall_time_s": total_elapsed_s,
        "conditions": condition_metrics,
        "records": all_records,
    }

    import json

    json_path = output_dir / "latest_benchmark.json"
    md_path = output_dir / "benchmark_summary.md"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(
        render_markdown_summary(payload, all_records), encoding="utf-8"
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run multi-condition perturbation robustness benchmark."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_PROJECT_ROOT / "eval" / "data",
        help="Directory containing `real/` and `ai/` subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "eval" / "results",
        help="Directory where `latest_benchmark.json` and `benchmark_summary.md` are written.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap on number of images loaded per class (`real` / `ai`).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run automated smoke benchmark on deterministic generated samples without external files.",
    )
    args = parser.parse_args(argv)

    try:
        payload = run_benchmark(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            max_per_class=args.max_per_class,
            synthetic_smoke=args.synthetic_smoke,
        )
    except FileNotFoundError as exc:
        print(f"Benchmark aborted: {exc}", file=sys.stderr)
        return 1

    print(
        f"\nBenchmark complete: {payload['total_scans']} scans in {payload['total_wall_time_s']}s."
    )
    print(f"Saved: {args.output_dir / 'benchmark_summary.md'}")
    print(f"Saved: {args.output_dir / 'latest_benchmark.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
