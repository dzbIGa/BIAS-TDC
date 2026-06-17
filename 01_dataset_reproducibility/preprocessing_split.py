#!/usr/bin/env python3
"""Run-grouped split policy used by the BIAS+TDC reproducibility package."""
from __future__ import annotations

TRAIN_RUNS = tuple(range(1, 15))
VALIDATION_RUNS = (15, 16, 17)
TEST_RUNS = (18, 19, 20)


def split_for_run(run_id: int) -> str:
    if run_id in TRAIN_RUNS:
        return "train"
    if run_id in VALIDATION_RUNS:
        return "validation"
    if run_id in TEST_RUNS:
        return "test"
    raise ValueError(f"run_id must be 1..20, received {run_id}")
