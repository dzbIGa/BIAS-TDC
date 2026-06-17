# Statistical validation report

Dataset: `BIAS_TDC_dataset_v1.0.csv`

## Integrity checks

- Records: 176,200 (expected 176,200)
- Exact class counts: True
- Missing cells: 0
- Duplicate sample IDs: 0
- Invalid protocol one-hot rows: 0
- UDP rows carrying TCP flags: 0
- Out-of-range bounded features: 0

## Split stability

The 20 independent generation runs were split by run identifier: runs 1-14 for training, 15-17 for validation, and 18-20 for testing. No run appears in more than one subset.

- Maximum absolute standardized mean difference between train and test within class: 0.103838
- Median absolute standardized mean difference: 0.020495
- Maximum Jensen-Shannon divergence for the six discrete experimental parameters: 0.00127997 bits
- Median Jensen-Shannon divergence: 0.00020292 bits

The predefined acceptance thresholds were |SMD| < 0.15 and Jensen-Shannon divergence < 0.02 bits. These checks assess distributional stability across independent generation runs; they do not establish equivalence to a real-world benchmark.

## Derived-feature consistency

- Mean relative consistency error for `bytes_per_packet = flow_bytes / packet_count`: 0.0000000004
- Mean relative deviation of `packets_per_second` from `packet_count / connection_duration_s` (intentional ±8% generation noise): 0.040016

## Overall result

Validation pass: **True**

## Scope limitation

The dataset is synthetic. The validation above demonstrates numerical integrity, class-count consistency, run-grouped separation, logical feature constraints, and stable train/test distributions. External validity must additionally be assessed on a recognized public IoT/IIoT benchmark; this is treated separately in the manuscript's benchmark-comparison revision.
