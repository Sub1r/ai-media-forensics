# AI Media Forensics Studio — Perturbation Robustness Benchmark

- **Generated (UTC):** 2026-12-18T10:27:24+00:00
- **Mode:** `dataset`
- **Models:** `Organika/sdxl-detector + Ateeqq/ai-vs-human-image-detector`
- **Fast Inference (`compute_heatmap=False`):** Enabled
- **Total Scans:** 168

## Per-Condition Robustness Metrics

| Condition | Samples | Decisive Accuracy (%) | ROC-AUC | False Positive Rate (%) | False Negative Rate (%) | Inconclusive Rate (%) | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 42 | 100.0% | 1.0 | 0.0% | 0.0% | 26.2% | 2899.4 ms |
| Metadata Stripped | 42 | 56.5% | 0.5465 | 0.0% | 47.6% | 45.2% | 2817.9 ms |
| WhatsApp Simulation | 42 | 69.2% | 0.6122 | 4.8% | 14.3% | 69.0% | 2619.3 ms |
| Heavy Compression | 42 | N/A | 0.576 | 0.0% | 0.0% | 100.0% | 2439.2 ms |

## Top Errors

### Worst False Positives (Real Flagged as AI)

| File | Condition | Verdict | AI Prob (%) | Per-Backbone Scores |
| :--- | :--- | :--- | ---: | :--- |
| `Image (12).jpg` | WhatsApp Simulation | Likely AI-Generated | 84.8% | sdxl-detector=100.0%, ai-vs-human-image-detector=83.5% |

### Worst False Negatives (AI Flagged as Real)

| File | Condition | Verdict | AI Prob (%) | Per-Backbone Scores |
| :--- | :--- | :--- | ---: | :--- |
| `image (17).png` | Metadata Stripped | No Strong AI Artifacts Detected (Unverified Origin) | 5.8% | sdxl-detector=0.0%, ai-vs-human-image-detector=0.1% |
| `image (6).png` | Metadata Stripped | No Strong AI Artifacts Detected (Unverified Origin) | 5.8% | sdxl-detector=0.0%, ai-vs-human-image-detector=0.0% |
| `image (18).png` | Metadata Stripped | No Strong AI Artifacts Detected (Unverified Origin) | 6.6% | sdxl-detector=1.1%, ai-vs-human-image-detector=0.3% |
| `image (2).png` | Metadata Stripped | No Strong AI Artifacts Detected (Unverified Origin) | 7.2% | sdxl-detector=3.1%, ai-vs-human-image-detector=0.1% |
| `image (5).png` | Metadata Stripped | No Strong AI Artifacts Detected (Unverified Origin) | 8.6% | sdxl-detector=6.2%, ai-vs-human-image-detector=0.1% |
