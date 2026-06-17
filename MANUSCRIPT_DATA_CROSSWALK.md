# Manuscript data crosswalk — v2.2.0

| Manuscript element | Repository evidence |
|---|---|
| Table 1: 176,200 records, exact class counts and network settings | `01_dataset_reproducibility/BIAS_TDC_dataset_part1.csv`, `BIAS_TDC_dataset_part2.csv`, `class_distribution_expected.csv`, `config.yaml`, `04_manuscript_assets/Table_1_manuscript_snapshot.csv` |
| Tables 2–8: 10-run mean ± SD sensitivity results | `02_repeated_run_analysis/raw_repeated_run_results.csv`, `aggregated_tables_2_8.csv`, formatted table CSVs, and `04_manuscript_assets/BIAS_TDC_Tables_2_8_Repeated_Runs.xlsx` |
| Figure 2: BIAS+TDC at 20 features | `04_manuscript_assets/Figure_2_source_data.csv` and `Figure_2_repeated_run_metrics.png` |
| Wilcoxon/Holm/rank-biserial statistics | `02_repeated_run_analysis/seed_level_summary.csv` and `wilcoxon_results.csv` |
| Figure 3: multiclass confusion matrix and ROC/AUC | `08_multiclass_diagnostics/roc_auc_by_seed.csv`, `roc_auc_summary.csv`, `confusion_matrix_counts_10_runs.csv`, `confusion_matrix_row_normalized.csv`, and `Figure_3_multiclass_diagnostics_vertical.png` |
| Table 9: seven-validator PBFT benchmark | `03_blockchain_benchmark/blockchain_benchmark_results.csv` and executable benchmark script |
| Table 10: component-level ablation analysis | `07_component_ablation_analysis/Table_10_component_ablation.csv`, raw ablation CSVs, and `ablation_summary.csv` |
| Table 11: controlled baseline comparison | `06_baseline_comparison/baseline_results_table11.csv`, configuration JSON, and executable comparison script |
| Operational inference latency | `05_inference_benchmark/inference_benchmark_results.csv`, environment JSON, and executable timing script |

The original executable author training code was unavailable. The BIAS/TDC repeated-run, ablation, multiclass diagnostic, and timing code/results are part of a reconstructed reproducible reference implementation, explicitly disclosed throughout this package.
