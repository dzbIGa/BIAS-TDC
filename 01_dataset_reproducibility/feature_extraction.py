#!/usr/bin/env python3
"""Feature definitions and deterministic derived-feature helpers."""
from __future__ import annotations

import numpy as np


def derive_flow_features(packet_size_bytes, packet_count, connection_duration_s, direction_factor):
    packet_size_bytes = np.asarray(packet_size_bytes, dtype=float)
    packet_count = np.asarray(packet_count, dtype=float)
    connection_duration_s = np.asarray(connection_duration_s, dtype=float)
    direction_factor = np.asarray(direction_factor, dtype=float)
    flow_bytes = np.rint(packet_size_bytes * packet_count * direction_factor).astype(np.int64)
    packets_per_second = packet_count / connection_duration_s
    bytes_per_packet = flow_bytes / packet_count
    return flow_bytes, packets_per_second, bytes_per_packet
