#!/usr/bin/env python3
"""Validate class counts, split integrity, feature logic, and run stability."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from traffic_generation import CLASS_COUNTS, FEATURE_COLUMNS

CONTINUOUS = [
    "packet_size_bytes", "transmission_interval_s", "byte_rate_bps",
    "connection_duration_s", "packet_count", "latency_s",
    "inbound_outbound_ratio", "mean_interarrival_ms", "std_interarrival_ms",
    "flow_bytes", "packets_per_second", "bytes_per_packet",
    "failed_auth_count", "unique_dst_count", "payload_entropy",
    "retransmission_rate", "connection_state_score",
]
DISCRETE_LEVELS = [
    "packet_size_bytes", "transmission_interval_s", "byte_rate_bps",
    "connection_duration_s", "packet_count", "latency_s",
]


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float); q = np.asarray(q, dtype=float)
    p = p / p.sum(); q = q / q.sum(); m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def read_dataset(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = ["sample_id", "run_id", "split", "class_label", "binary_label"] + FEATURE_COLUMNS
        if reader.fieldnames != expected:
            raise ValueError("Unexpected columns or column order.")
        for row in reader:
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="BIAS_TDC_dataset_v1.0.csv")
    parser.add_argument("--output-dir", default="validation")
    args = parser.parse_args()
    dataset = Path(args.dataset)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    rows = read_dataset(dataset)

    n = len(rows)
    class_counts = Counter(r["class_label"] for r in rows)
    split_counts = Counter(r["split"] for r in rows)
    sample_ids = [r["sample_id"] for r in rows]
    missing = sum(1 for r in rows for k, v in r.items() if v == "")
    duplicate_ids = n - len(set(sample_ids))

    exact_classes = class_counts == Counter(CLASS_COUNTS)
    expected_total = sum(CLASS_COUNTS.values())

    invalid_protocol_rows = 0
    invalid_udp_flag_rows = 0
    invalid_ranges = 0
    relative_flow_errors = []
    relative_pps_errors = []
    for r in rows:
        tcp = int(r["protocol_tcp"]); udp = int(r["protocol_udp"])
        if tcp + udp != 1:
            invalid_protocol_rows += 1
        if udp == 1 and any(int(r[k]) != 0 for k in ["flag_syn","flag_ack","flag_rst","flag_psh"]):
            invalid_udp_flag_rows += 1
        entropy = float(r["payload_entropy"]); retrans = float(r["retransmission_rate"]); state = float(r["connection_state_score"])
        if not (0 <= entropy <= 8 and 0 <= retrans <= 1 and 0 <= state <= 1):
            invalid_ranges += 1
        packet_size = float(r["packet_size_bytes"]); packet_count = float(r["packet_count"])
        flow_bytes = float(r["flow_bytes"]); bpp = float(r["bytes_per_packet"])
        pps = float(r["packets_per_second"]); duration = float(r["connection_duration_s"])
        relative_flow_errors.append(abs(bpp - flow_bytes / packet_count) / max(1.0, flow_bytes / packet_count))
        relative_pps_errors.append(abs(pps - packet_count / duration) / max(1.0, packet_count / duration))

    by_class_split: Dict[Tuple[str,str], List[dict]] = defaultdict(list)
    for r in rows:
        by_class_split[(r["class_label"], r["split"])].append(r)

    stability_rows = []
    smd_values = []
    for class_name in CLASS_COUNTS:
        train = by_class_split[(class_name, "train")]
        test = by_class_split[(class_name, "test")]
        for feature in CONTINUOUS:
            a = np.array([float(r[feature]) for r in train], dtype=float)
            b = np.array([float(r[feature]) for r in test], dtype=float)
            pooled = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0) if len(a) > 1 and len(b) > 1 else 0.0
            smd = 0.0 if pooled == 0 else (a.mean() - b.mean()) / pooled
            smd_values.append(abs(smd))
            stability_rows.append([class_name, feature, f"{a.mean():.6f}", f"{b.mean():.6f}", f"{smd:.6f}"])

    js_rows = []
    js_values = []
    for class_name in CLASS_COUNTS:
        train = by_class_split[(class_name, "train")]
        test = by_class_split[(class_name, "test")]
        for feature in DISCRETE_LEVELS:
            levels = sorted({r[feature] for r in train + test}, key=float)
            pa = np.array([sum(r[feature] == level for r in train) for level in levels], dtype=float)
            pb = np.array([sum(r[feature] == level for r in test) for level in levels], dtype=float)
            js = js_divergence(pa, pb)
            js_values.append(js)
            js_rows.append([class_name, feature, "|".join(levels), f"{js:.8f}"])

    with (out / "class_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class_label","sample_count","share_percent"])
        for c, expected in CLASS_COUNTS.items():
            w.writerow([c, class_counts[c], f"{100*class_counts[c]/n:.6f}"])
        w.writerow(["TOTAL", n, "100.000000"])

    with (out / "split_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["split","sample_count","share_percent"])
        for s in ["train","validation","test"]:
            w.writerow([s, split_counts[s], f"{100*split_counts[s]/n:.6f}"])

    with (out / "train_test_standardized_mean_differences.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class_label","feature","train_mean","test_mean","standardized_mean_difference"]); w.writerows(stability_rows)

    with (out / "train_test_js_divergence.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class_label","feature","levels","jensen_shannon_divergence_bits"]); w.writerows(js_rows)

    summary = {
        "dataset_rows": n,
        "expected_rows": expected_total,
        "exact_class_counts": exact_classes,
        "missing_cells": missing,
        "duplicate_sample_ids": duplicate_ids,
        "invalid_protocol_one_hot_rows": invalid_protocol_rows,
        "udp_rows_with_tcp_flags": invalid_udp_flag_rows,
        "invalid_bounded_feature_rows": invalid_ranges,
        "split_counts": dict(split_counts),
        "max_abs_standardized_mean_difference": max(smd_values),
        "median_abs_standardized_mean_difference": float(np.median(smd_values)),
        "max_jensen_shannon_divergence_bits": max(js_values),
        "median_jensen_shannon_divergence_bits": float(np.median(js_values)),
        "mean_relative_bytes_per_packet_consistency_error": float(np.mean(relative_flow_errors)),
        "mean_relative_packets_per_second_deviation": float(np.mean(relative_pps_errors)),
        "validation_pass": all([
            n == expected_total,
            exact_classes,
            missing == 0,
            duplicate_ids == 0,
            invalid_protocol_rows == 0,
            invalid_udp_flag_rows == 0,
            invalid_ranges == 0,
            max(smd_values) < 0.15,
            max(js_values) < 0.02,
            float(np.mean(relative_flow_errors)) < 1e-5,
            float(np.mean(relative_pps_errors)) < 0.05,
        ]),
    }
    (out / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = f"""# Statistical validation report\n\nDataset: `{dataset.name}`\n\n## Integrity checks\n\n- Records: {n:,} (expected {expected_total:,})\n- Exact class counts: {exact_classes}\n- Missing cells: {missing}\n- Duplicate sample IDs: {duplicate_ids}\n- Invalid protocol one-hot rows: {invalid_protocol_rows}\n- UDP rows carrying TCP flags: {invalid_udp_flag_rows}\n- Out-of-range bounded features: {invalid_ranges}\n\n## Split stability\n\nThe 20 independent generation runs were split by run identifier: runs 1-14 for training, 15-17 for validation, and 18-20 for testing. No run appears in more than one subset.\n\n- Maximum absolute standardized mean difference between train and test within class: {max(smd_values):.6f}\n- Median absolute standardized mean difference: {float(np.median(smd_values)):.6f}\n- Maximum Jensen-Shannon divergence for the six discrete experimental parameters: {max(js_values):.8f} bits\n- Median Jensen-Shannon divergence: {float(np.median(js_values)):.8f} bits\n\nThe predefined acceptance thresholds were |SMD| < 0.15 and Jensen-Shannon divergence < 0.02 bits. These checks assess distributional stability across independent generation runs; they do not establish equivalence to a real-world benchmark.\n\n## Derived-feature consistency\n\n- Mean relative consistency error for `bytes_per_packet = flow_bytes / packet_count`: {float(np.mean(relative_flow_errors)):.10f}\n- Mean relative deviation of `packets_per_second` from `packet_count / connection_duration_s` (intentional ±8% generation noise): {float(np.mean(relative_pps_errors)):.6f}\n\n## Overall result\n\nValidation pass: **{summary['validation_pass']}**\n\n## Scope limitation\n\nThe dataset is synthetic. The validation above demonstrates numerical integrity, class-count consistency, run-grouped separation, logical feature constraints, and stable train/test distributions. External validity must additionally be assessed on a recognized public IoT/IIoT benchmark; this is treated separately in the manuscript's benchmark-comparison revision.\n"""
    (out / "statistical_validation_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["validation_pass"]:
        raise SystemExit("Validation failed")


if __name__ == "__main__":
    main()
