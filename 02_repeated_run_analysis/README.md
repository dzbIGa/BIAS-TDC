# Repeated-run analysis

This directory contains the 10-seed reference implementation and all outputs used for Tables 2-8 and the Wilcoxon analysis.

- Seeds: 2026-2035
- Parameter configurations per seed: 22
- Models: BIAS, TDC, BIAS+TDC
- Raw result rows: 660
- Metrics: accuracy, macro-precision, macro-recall, macro-F1, multiclass MCC
- Statistical tests: paired two-sided Wilcoxon signed-rank tests, Holm correction, rank-biserial effect sizes

The original executable author training code was unavailable. Therefore, `run_repeated_experiments.py` is a reconstructed reproducible reference implementation based on the mathematical and architectural descriptions in the manuscript; it must not be described as recovered original source code.

Before rerunning, reconstruct the dataset in `01_dataset_reproducibility`. Execute from this directory or the package root:

```bash
python 01_dataset_reproducibility/reconstruct_dataset.py
python 02_repeated_run_analysis/run_repeated_experiments.py
```

New outputs are written to `02_repeated_run_analysis/generated_results` and do not overwrite the deposited results.
