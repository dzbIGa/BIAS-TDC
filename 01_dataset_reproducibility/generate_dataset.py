#!/usr/bin/env python3
"""Generate the complete 176,200-record BIAS+TDC synthetic dataset."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from preprocessing_split import split_for_run
from traffic_generation import CLASS_COUNTS, FEATURE_COLUMNS, allocate_counts, generate_class_run

META_COLUMNS = ["sample_id", "run_id", "split", "class_label", "binary_label"]
FLOAT_FORMATS = {
    "transmission_interval_s": "{:.2f}",
    "latency_s": "{:.2f}",
    "inbound_outbound_ratio": "{:.6f}",
    "mean_interarrival_ms": "{:.6f}",
    "std_interarrival_ms": "{:.6f}",
    "packets_per_second": "{:.6f}",
    "bytes_per_packet": "{:.6f}",
    "payload_entropy": "{:.6f}",
    "retransmission_rate": "{:.6f}",
    "connection_state_score": "{:.6f}",
}


def _format_value(name: str, value):
    if name in FLOAT_FORMATS:
        return FLOAT_FORMATS[name].format(float(value))
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.6f}"
    return str(value)


def generate(output_path: Path, runs: int = 20, seed_start: int = 2025) -> None:
    if runs != 20:
        raise ValueError("The published v1.0 split policy requires exactly 20 runs.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_expected = sum(CLASS_COUNTS.values())
    sample_counter = 0

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(META_COLUMNS + FEATURE_COLUMNS)
        for class_index, (class_name, class_total) in enumerate(CLASS_COUNTS.items()):
            per_run = allocate_counts(class_total, runs, rotation=(class_index * 3) % runs)
            for run_offset, n in enumerate(per_run):
                run_id = run_offset + 1
                split = split_for_run(run_id)
                seed = seed_start + run_offset + class_index * 10_000
                block = generate_class_run(class_name, int(n), seed)
                order = np.random.default_rng(seed + 777).permutation(int(n))
                for j in order:
                    sample_counter += 1
                    binary_label = 0 if class_name == "Benign" else 1
                    row = [
                        f"BTD{sample_counter:07d}",
                        run_id,
                        split,
                        class_name,
                        binary_label,
                    ]
                    row.extend(_format_value(name, block[name][j]) for name in FEATURE_COLUMNS)
                    writer.writerow(row)

    if sample_counter != total_expected:
        raise RuntimeError(f"Generated {sample_counter} rows; expected {total_expected}.")
    print(f"Generated {sample_counter:,} records at {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="BIAS_TDC_dataset_v1.0.csv")
    args = parser.parse_args()
    generate(Path(args.output))


if __name__ == "__main__":
    main()
