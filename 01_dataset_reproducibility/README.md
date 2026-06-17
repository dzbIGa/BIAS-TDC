# Dataset reproducibility component

This directory contains the complete synthetic IoT/IIoT dataset used in the manuscript. The dataset has **176,200 records**, **30 columns** (5 metadata/label fields and 25 model input features), one benign class, and nine malicious classes.

## Dataset files and the 25 MB limit

The raw CSV is divided into two independently readable parts so that no individual file exceeds 25 MB:

- `BIAS_TDC_dataset_part1.csv`: 88,100 records;
- `BIAS_TDC_dataset_part2.csv`: 88,100 records.

Both files contain the header. Their uncompressed sizes are 14.57 MB and 14.96 MB. Reconstruct the exact original CSV with:

```bash
python reconstruct_dataset.py
```

The reconstruction script verifies the row count and SHA-256 hash against `dataset_split_manifest.json`. The reconstructed file must have SHA-256 `9c981ed704c75c1b8f0fd7f850b0ca6a2530642ad824957f00caf0423b331660`.

## Generation and split policy

`generate_dataset.py` and `traffic_generation.py` deterministically regenerate the same 176,200 records using 20 generation runs and fixed seeds 2025-2044 with class-specific offsets. Runs 1-14 form the training split, runs 15-17 the validation split, and runs 18-20 the testing split. This yields 123,340 training, 26,431 validation, and 26,429 testing records.

## Validation

After reconstruction, run:

```bash
python validate_dataset.py --dataset BIAS_TDC_dataset_v1.0.csv --output-dir validation_recomputed
```

The supplied validation outputs document class counts, split counts, integrity checks, standardized mean differences, and Jensen-Shannon divergence. The predefined thresholds are an absolute standardized mean difference below 0.15 and Jensen-Shannon divergence below 0.02 bits.

## Important scope statement

The dataset is fully synthetic and must not be represented as traffic captured from an operational industrial network.
