# Operational inference benchmark

This directory contains the single-thread CPU timing script, deposited benchmark summary, and environment metadata for the reconstructed 20-feature reference implementation at seed 2026.

Batch sizes: 1, 64, 256, and 1,024 flows. Each model was warmed up for 20 iterations. Timed operations include normalization, forward inference, probability calculation, probability fusion for BIAS+TDC, and final class selection. Batch construction and disk I/O are excluded.

The deposited values apply only to the reconstructed reference implementation in the recorded virtualized x86-64 environment. They are not embedded-device measurements and are not end-to-end network response times. Timing measurements are hardware- and load-dependent; reruns write to `generated_results` and may differ slightly from the deposited summary.

Run after reconstructing the dataset:

```bash
python 05_inference_benchmark/inference_benchmark.py
```
