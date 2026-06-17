# BIAS+TDC Complete Reproducibility Package v2.2.0

This archive contains the data, code, benchmark outputs, statistical analyses, ablation evidence, multiclass diagnostic outputs, and manuscript source values supporting **Development of Robust Security Frameworks for Threat Detection and Classification in IoT and Industrial IoT Networks Using AI and Bio-Inspired Optimization**.

## What is included

1. **Dataset reproducibility** — complete 176,200-record synthetic dataset, split into two raw CSV files of 88,100 records each; deterministic generation, reconstruction, validation, feature definitions, class distributions, split policy, and checksums.
2. **Repeated-run analysis** — 660 run-level results covering 10 seeds, 22 parameter configurations, and BIAS, TDC, and BIAS+TDC; aggregated Tables 2–8; Wilcoxon tests with Holm correction and rank-biserial effects.
3. **PBFT blockchain benchmark** — seven-validator single-host benchmark with 64, 128, and 256 transactions per block, executable code, environment metadata, and Table 9 results.
4. **Manuscript assets** — editable Tables 2–8 workbook, Figures 2–3, exact source data, and CSV snapshots of Tables 1–11.
5. **Inference benchmark** — single-thread latency code, timing summary for four batch sizes, and environment metadata.
6. **Baseline comparison** — exact Table 11 values, configurations, and executable code for Linear SVM, Random Forest, and MLP on the same dataset and split.
7. **Component ablation analysis** — raw and aggregated evidence supporting Table 10 for GA, PSO, WOA, CSO, blockchain, and AI removal.
8. **Multiclass diagnostics** — 10-seed one-versus-rest ROC/AUC results, aggregated confusion matrices, and the publication-ready Figure 3.
9. **Verification** — an automated package audit and human-readable validation report.

## Dataset reconstruction

```bash
cd 01_dataset_reproducibility
python reconstruct_dataset.py
```

The reconstructed CSV has 176,200 records and SHA-256 `9c981ed704c75c1b8f0fd7f850b0ca6a2530642ad824957f00caf0423b331660`.

## Key findings

At 20 input features, BIAS+TDC achieved accuracy 0.875 ± 0.003, macro-precision 0.723 ± 0.005, macro-recall 0.755 ± 0.003, macro-F1 0.734 ± 0.004, and multiclass MCC 0.782 ± 0.005 across 10 runs. Paired seed-level Wilcoxon tests yielded Holm-adjusted p = 0.003906 for BIAS+TDC versus BIAS and versus TDC.

The controlled seed-2026 comparison did **not** show universal superiority over conventional classifiers. MLP produced the highest accuracy, macro-recall, macro-F1, and MCC; Random Forest produced the highest macro-precision; BIAS+TDC was strongest among the three proposed architectures.

The multiclass diagnostic analysis yielded macro AUC 0.960 ± 0.002, weighted AUC 0.979 ± 0.001, and micro AUC 0.9870 ± 0.0005. MitM remained the most difficult class.

## Methodological disclosure

The dataset is fully synthetic. The original executable author training code for BIAS and TDC was unavailable. Consequently, repeated-run, ablation, multiclass diagnostic, and inference results use a **reconstructed reproducible reference implementation** derived from the manuscript's mathematical and architectural descriptions. This package must not be represented as containing recovered original training code or operational industrial packet captures.

## Integrity check

From the package root:

```bash
python 09_verification/verify_package.py
sha256sum -c SHA256SUMS.txt
```

## Versioning and publication

Version 2.2.0 supersedes v2.1.0 by adding Table 10 ablation data, Figure 3 ROC/AUC and confusion-matrix evidence, the renumbered Table 11 baseline materials, updated crosswalks, and expanded validation. Publish it as a **new version of the existing Zenodo v2.1.0 record**, not as an unrelated standalone record.

GitHub repository: https://github.com/dzbIGa/BIAS-TDC
Previous Zenodo version DOI: https://doi.org/10.5281/zenodo.20726958
