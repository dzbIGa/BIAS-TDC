# Controlled baseline comparison (Table 11)

This directory documents the fair within-study comparison requested during peer review. Linear SVM, Random Forest, and MLP use the same 25 input features, run-grouped training/validation/testing split, random seed 2026, and multiclass evaluation protocol as the proposed models. The BIAS, TDC, and BIAS+TDC rows are the seed-2026 outputs from the deposited repeated-run analysis at 25 features.

`baseline_results_table11.csv` contains the exact values reported in Table 11. `baseline_configuration.json` records all hyperparameters. `baseline_comparison.py` reruns the three conventional classifiers and appends the deposited proposed-model rows. Random Forest and MLP retraining can require substantial CPU time.

The comparison is reported without claiming universal superiority: the MLP has the highest accuracy, macro-recall, macro-F1, and MCC; Random Forest has the highest macro-precision; BIAS+TDC is strongest among the three proposed architectures.
