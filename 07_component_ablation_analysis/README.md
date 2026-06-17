# Component-level ablation analysis (Table 10)

This directory contains the raw and aggregated data supporting Table 10 of the revised manuscript. The analysis used the reconstructed reference implementation and the 10 fixed seeds 2026–2035.

- `ga_pso_ablation_raw.csv` contains the hybrid, PSO-only, and GA-only clustering-energy results.
- `woa_ablation_raw.csv` contains the 20-feature and 25-feature TDC results used to assess WOA removal.
- `cso_ablation_raw.csv` contains the tuned and untuned RVFL results used to assess CSO removal.
- `ablation_summary.csv` contains the numerical mean, sample standard deviation, and changes.
- `Table_10_component_ablation.csv` is the exact manuscript-ready Table 10 snapshot.
- `summarize_ablation.py` regenerates the numerical summary and checks the manuscript snapshot.

The original executable author training code was unavailable. These results therefore belong to the explicitly disclosed reconstructed reproducible reference implementation and must not be described as recovered original author experiments.
