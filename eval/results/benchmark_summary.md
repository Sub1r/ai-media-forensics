# AI Media Forensics Studio — Perturbation Robustness Benchmark

- **Generated (UTC):** 2026-12-18T11:50:56+00:00
- **Mode:** `dataset`
- **Models:** `s-gehring/detectra-openfake + Ateeqq/ai-vs-human-image-detector`
- **Fast Inference (`compute_heatmap=False`):** Enabled
- **Total Scans:** 168

## Per-Condition Robustness Metrics

| Condition | Samples | Decisive Accuracy (%) | ROC-AUC | False Positive Rate (%) | False Negative Rate (%) | Inconclusive Rate (%) | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 42 | 100.0% | 1.0 | 0.0% | 0.0% | 4.8% | 2628.9 ms |
| Metadata Stripped | 42 | 96.8% | 0.9955 | 0.0% | 4.8% | 26.2% | 2464.0 ms |
| WhatsApp Simulation | 42 | 83.3% | 0.898 | 0.0% | 14.3% | 57.1% | 2328.9 ms |
| Heavy Compression | 42 | N/A | 0.8107 | 0.0% | 0.0% | 100.0% | 2150.9 ms |

## Top Errors

### Worst False Positives (Real Flagged as AI)

_None observed in this run._

### Worst False Negatives (AI Flagged as Real)

| File | Condition | Verdict | AI Prob (%) | Per-Backbone Scores |
| :--- | :--- | :--- | ---: | :--- |
| `image (12).png` | WhatsApp Simulation | No Strong AI Artifacts Detected (Unverified Origin) | 21.1% | detectra-openfake=20.3%, ai-vs-human-image-detector=0.1% |
| `image (20).png` | WhatsApp Simulation | No Strong AI Artifacts Detected (Unverified Origin) | 22.3% | detectra-openfake=22.2%, ai-vs-human-image-detector=0.0% |
| `image (12).png` | Metadata Stripped | No Strong AI Artifacts Detected (Unverified Origin) | 27.1% | detectra-openfake=31.9%, ai-vs-human-image-detector=0.0% |
| `image (18).png` | WhatsApp Simulation | No Strong AI Artifacts Detected (Unverified Origin) | 29.0% | detectra-openfake=32.5%, ai-vs-human-image-detector=0.3% |
