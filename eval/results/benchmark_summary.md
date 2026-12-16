# AI Media Forensics Studio — Perturbation Robustness Benchmark

- **Generated (UTC):** 2026-12-16T10:39:41+00:00
- **Mode:** `synthetic-smoke`
- **Models:** `Organika/sdxl-detector + Ateeqq/ai-vs-human-image-detector`
- **Fast Inference (`compute_heatmap=False`):** Enabled
- **Total Scans:** 16

## Per-Condition Robustness Metrics

| Condition | Samples | Decisive Accuracy (%) | ROC-AUC | False Positive Rate (%) | False Negative Rate (%) | Inconclusive Rate (%) | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 4 | 100.0% | 1.0 | 0.0% | 0.0% | 0.0% | 2729.9 ms |
| Metadata Stripped | 4 | 100.0% | 1.0 | 0.0% | 0.0% | 25.0% | 2158.3 ms |
| WhatsApp Simulation | 4 | 100.0% | 1.0 | 0.0% | 0.0% | 75.0% | 2098.4 ms |
| Heavy Compression | 4 | N/A | 0.75 | 0.0% | 0.0% | 100.0% | 1978.2 ms |

## Top Errors

### Worst False Positives (Real Flagged as AI)

_None observed in this run._

### Worst False Negatives (AI Flagged as Real)

_None observed in this run._
