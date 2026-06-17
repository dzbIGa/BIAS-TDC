# Multiclass ROC/AUC and confusion-matrix diagnostics (Figure 3)

This directory supports Figure 3 of the revised manuscript for the strongest 20-feature BIAS+TDC configuration across the 10 fixed seeds 2026–2035.

- `roc_auc_by_seed.csv` contains macro-, weighted-, micro-, and class-specific one-versus-rest AUC values for every seed.
- `roc_auc_summary.csv` contains means, sample standard deviations, minima, and maxima.
- `confusion_matrix_counts_10_runs.csv` contains the aggregate confusion counts across all runs.
- `confusion_matrix_row_normalized.csv` contains the row-normalized matrix used for class-wise recall interpretation.
- `Figure_3_multiclass_diagnostics_vertical.png` is the publication-readable vertical composite.
- The component PNG files are retained to support independent reuse and verification.

The ROC curves were obtained from posterior probabilities averaged across the 10 fixed-seed runs; the legend reports mean class-specific AUC. The confusion matrix was summed across runs and normalized by true-class totals.
