# AI Media Forensics Studio — Perturbation Robustness Benchmark

- **Generated (UTC):** 2026-12-18T11:57:52+00:00
- **Mode:** `dataset`
- **Models:** `s-gehring/detectra-openfake`
- **Fast Inference (`compute_heatmap=False`):** Enabled
- **Total Scans:** 168

## Per-Condition Robustness Metrics

| Condition | Samples | Decisive Accuracy (%) | ROC-AUC | False Positive Rate (%) | False Negative Rate (%) | Inconclusive Rate (%) | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 42 | 100.0% | 1.0 | 0.0% | 0.0% | 2.4% | 2210.7 ms |
| Metadata Stripped | 42 | 97.4% | 0.9977 | 0.0% | 4.8% | 9.5% | 2178.9 ms |
| WhatsApp Simulation | 42 | 88.9% | 0.9184 | 0.0% | 9.5% | 57.1% | 2162.8 ms |
| Heavy Compression | 42 | N/A | 0.8265 | 0.0% | 0.0% | 100.0% | 2026.4 ms |

## Top Errors

### Worst False Positives (Real Flagged as AI)

_None observed in this run._

### Worst False Negatives (AI Flagged as Real)

| File | Condition | Verdict | AI Prob (%) | Per-Backbone Scores |
| :--- | :--- | :--- | ---: | :--- |
| `image (20).png` | WhatsApp Simulation | No Strong AI Artifacts Detected (Unverified Origin) | 22.9% | detectra-openfake=17.5% |
| `image (12).png` | WhatsApp Simulation | No Strong AI Artifacts Detected (Unverified Origin) | 25.3% | detectra-openfake=20.3% |
| `image (12).png` | Metadata Stripped | No Strong AI Artifacts Detected (Unverified Origin) | 34.1% | detectra-openfake=31.9% |
