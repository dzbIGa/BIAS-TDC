#!/usr/bin/env python3
"""Deterministic synthetic IoT/IIoT traffic-record generator for the BIAS+TDC study.

This module creates non-operational, tabular traffic features only. It does not
transmit packets, scan networks, or execute attacks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

FEATURE_COLUMNS: List[str] = [
    "packet_size_bytes",
    "transmission_interval_s",
    "byte_rate_bps",
    "connection_duration_s",
    "packet_count",
    "latency_s",
    "src_port",
    "dst_port",
    "protocol_tcp",
    "protocol_udp",
    "flag_syn",
    "flag_ack",
    "flag_rst",
    "flag_psh",
    "inbound_outbound_ratio",
    "mean_interarrival_ms",
    "std_interarrival_ms",
    "flow_bytes",
    "packets_per_second",
    "bytes_per_packet",
    "failed_auth_count",
    "unique_dst_count",
    "payload_entropy",
    "retransmission_rate",
    "connection_state_score",
]

CLASS_COUNTS: Dict[str, int] = {
    "Benign": 114_500,
    "DoS": 6_900,
    "DDoS": 6_850,
    "Reconnaissance": 6_800,
    "Spoofing": 6_900,
    "MitM": 6_750,
    "Injection": 6_850,
    "Unauthorized access": 6_800,
    "Data exfiltration": 6_900,
    "Botnet and malware activity": 6_950,
}

PACKET_SIZES = np.array([200, 540, 800], dtype=np.int32)
TRANSMISSION_INTERVALS = np.array([0.05, 0.5, 0.9], dtype=np.float64)
BYTE_RATES = np.array([150, 750, 900], dtype=np.int32)
CONNECTION_DURATIONS = np.array([10, 50, 100], dtype=np.int32)
PACKET_COUNTS = np.array([100, 300, 470], dtype=np.int32)
LATENCIES = np.array([0.01, 0.05, 0.1], dtype=np.float64)

SERVICE_PORTS = np.array([22, 23, 80, 443, 445, 502, 1883, 5683, 8080], dtype=np.int32)

@dataclass(frozen=True)
class ClassProfile:
    packet_size_w: Tuple[float, float, float]
    interval_w: Tuple[float, float, float]
    byte_rate_w: Tuple[float, float, float]
    duration_w: Tuple[float, float, float]
    packet_count_w: Tuple[float, float, float]
    latency_w: Tuple[float, float, float]
    tcp_probability: float
    syn_probability: float
    ack_probability: float
    rst_probability: float
    psh_probability: float
    inbound_ratio_mu: float
    failed_auth_lambda: float
    unique_dst_lambda: float
    entropy_alpha: float
    entropy_beta: float
    retrans_alpha: float
    retrans_beta: float
    state_alpha: float
    state_beta: float
    service_port_w: Tuple[float, ...]


def _w(a: Sequence[float]) -> Tuple[float, ...]:
    arr = np.asarray(a, dtype=float)
    arr = arr / arr.sum()
    return tuple(float(x) for x in arr)


PROFILES: Mapping[str, ClassProfile] = {
    "Benign": ClassProfile(_w([.25,.50,.25]), _w([.20,.55,.25]), _w([.35,.45,.20]), _w([.25,.50,.25]), _w([.30,.50,.20]), _w([.55,.35,.10]), .65,.12,.82,.02,.18, 0.00,0.15,1.8,4.0,2.5,1.2,18.0,8.0,2.5,_w([.05,.02,.19,.30,.02,.12,.15,.10,.05])),
    "DoS": ClassProfile(_w([.55,.30,.15]), _w([.75,.20,.05]), _w([.10,.35,.55]), _w([.15,.35,.50]), _w([.10,.35,.55]), _w([.20,.40,.40]), .75,.78,.25,.08,.12, 0.65,0.8,4.0,2.8,2.0,3.5,9.0,3.5,4.5,_w([.04,.05,.22,.22,.03,.12,.08,.08,.16])),
    "DDoS": ClassProfile(_w([.65,.25,.10]), _w([.85,.12,.03]), _w([.05,.25,.70]), _w([.10,.30,.60]), _w([.05,.25,.70]), _w([.15,.35,.50]), .70,.84,.18,.10,.08, 0.85,0.5,13.0,2.5,2.1,3.8,8.0,3.0,5.0,_w([.03,.04,.24,.20,.04,.10,.07,.07,.21])),
    "Reconnaissance": ClassProfile(_w([.75,.20,.05]), _w([.50,.40,.10]), _w([.55,.35,.10]), _w([.55,.35,.10]), _w([.50,.40,.10]), _w([.40,.45,.15]), .85,.72,.22,.20,.05, -0.45,2.2,18.0,2.2,2.6,2.8,10.0,2.0,5.0,_w([.18,.16,.14,.12,.14,.08,.05,.04,.09])),
    "Spoofing": ClassProfile(_w([.40,.40,.20]), _w([.35,.45,.20]), _w([.35,.45,.20]), _w([.45,.40,.15]), _w([.40,.45,.15]), _w([.30,.45,.25]), .60,.45,.42,.08,.09, 0.25,1.0,5.5,3.2,2.2,2.5,10.0,2.8,4.2,_w([.07,.06,.18,.19,.05,.13,.11,.08,.13])),
    "MitM": ClassProfile(_w([.25,.50,.25]), _w([.25,.50,.25]), _w([.25,.45,.30]), _w([.20,.50,.30]), _w([.25,.50,.25]), _w([.25,.45,.30]), .80,.25,.78,.04,.30, 0.15,0.7,3.8,4.2,2.0,2.1,12.0,4.2,3.8,_w([.03,.02,.13,.30,.03,.18,.12,.10,.09])),
    "Injection": ClassProfile(_w([.15,.35,.50]), _w([.20,.50,.30]), _w([.20,.40,.40]), _w([.25,.45,.30]), _w([.20,.40,.40]), _w([.25,.45,.30]), .90,.20,.76,.05,.62, -0.05,2.8,3.0,5.0,1.8,2.5,8.0,4.5,3.2,_w([.10,.04,.16,.18,.06,.20,.07,.05,.14])),
    "Unauthorized access": ClassProfile(_w([.50,.35,.15]), _w([.40,.45,.15]), _w([.40,.45,.15]), _w([.50,.35,.15]), _w([.45,.40,.15]), _w([.35,.45,.20]), .85,.58,.35,.14,.08, -0.25,8.5,6.0,2.8,2.4,2.7,10.0,2.2,4.8,_w([.30,.24,.08,.10,.12,.04,.03,.02,.07])),
    "Data exfiltration": ClassProfile(_w([.05,.25,.70]), _w([.10,.35,.55]), _w([.05,.25,.70]), _w([.10,.35,.55]), _w([.05,.25,.70]), _w([.20,.40,.40]), .90,.10,.88,.03,.70, 1.10,0.9,3.0,6.0,1.5,1.9,13.0,5.0,2.4,_w([.02,.01,.08,.35,.02,.12,.18,.08,.14])),
    "Botnet and malware activity": ClassProfile(_w([.35,.40,.25]), _w([.55,.35,.10]), _w([.25,.40,.35]), _w([.25,.45,.30]), _w([.25,.45,.30]), _w([.25,.40,.35]), .75,.48,.40,.12,.22, 0.45,1.8,9.0,4.5,2.0,3.0,9.5,3.5,4.0,_w([.06,.10,.12,.14,.08,.07,.18,.07,.18])),
}


def allocate_counts(total: int, n_runs: int, rotation: int = 0) -> np.ndarray:
    """Allocate an exact class total across runs with a rotating remainder."""
    base = total // n_runs
    remainder = total % n_runs
    out = np.full(n_runs, base, dtype=np.int64)
    for i in range(remainder):
        out[(rotation + i) % n_runs] += 1
    return out


def _choice(rng: np.random.Generator, values: np.ndarray, weights: Sequence[float], n: int) -> np.ndarray:
    return rng.choice(values, size=n, p=np.asarray(weights, dtype=float))


def generate_class_run(class_name: str, n: int, seed: int) -> Dict[str, np.ndarray]:
    """Generate one class/run block with the 25 declared input features."""
    if class_name not in PROFILES:
        raise KeyError(f"Unknown class: {class_name}")
    p = PROFILES[class_name]
    rng = np.random.default_rng(seed)

    packet_size = _choice(rng, PACKET_SIZES, p.packet_size_w, n).astype(np.int32)
    interval = _choice(rng, TRANSMISSION_INTERVALS, p.interval_w, n).astype(np.float64)
    byte_rate = _choice(rng, BYTE_RATES, p.byte_rate_w, n).astype(np.int32)
    duration = _choice(rng, CONNECTION_DURATIONS, p.duration_w, n).astype(np.int32)
    packet_count = _choice(rng, PACKET_COUNTS, p.packet_count_w, n).astype(np.int32)
    latency = _choice(rng, LATENCIES, p.latency_w, n).astype(np.float64)

    protocol_tcp = rng.binomial(1, p.tcp_probability, n).astype(np.int8)
    protocol_udp = (1 - protocol_tcp).astype(np.int8)
    flag_syn = (rng.binomial(1, p.syn_probability, n) * protocol_tcp).astype(np.int8)
    flag_ack = (rng.binomial(1, p.ack_probability, n) * protocol_tcp).astype(np.int8)
    flag_rst = (rng.binomial(1, p.rst_probability, n) * protocol_tcp).astype(np.int8)
    flag_psh = (rng.binomial(1, p.psh_probability, n) * protocol_tcp).astype(np.int8)

    src_port = rng.integers(1024, 65536, n, endpoint=False, dtype=np.int32)
    dst_port = _choice(rng, SERVICE_PORTS, p.service_port_w, n).astype(np.int32)

    inbound_outbound_ratio = np.exp(rng.normal(p.inbound_ratio_mu, 0.38, n)).clip(0.03, 18.0)
    mean_interarrival_ms = (interval * 1000.0 * rng.lognormal(mean=0.0, sigma=0.16, size=n)).clip(1.0, 5000.0)
    std_interarrival_ms = (mean_interarrival_ms * rng.uniform(0.08, 0.70, n)).clip(0.1, 3000.0)

    direction_factor = rng.uniform(0.82, 1.35, n)
    flow_bytes = np.rint(packet_size * packet_count * direction_factor).astype(np.int64)
    packets_per_second = (packet_count / duration) * rng.uniform(0.92, 1.08, n)
    bytes_per_packet = flow_bytes / packet_count

    failed_auth_count = rng.poisson(p.failed_auth_lambda, n).clip(0, 40).astype(np.int16)
    unique_dst_count = (1 + rng.poisson(p.unique_dst_lambda, n)).clip(1, 80).astype(np.int16)
    payload_entropy = (8.0 * rng.beta(p.entropy_alpha, p.entropy_beta, n)).clip(0.0, 8.0)
    retransmission_rate = rng.beta(p.retrans_alpha, p.retrans_beta, n).clip(0.0, 1.0)
    connection_state_score = rng.beta(p.state_alpha, p.state_beta, n).clip(0.0, 1.0)

    return {
        "packet_size_bytes": packet_size,
        "transmission_interval_s": interval,
        "byte_rate_bps": byte_rate,
        "connection_duration_s": duration,
        "packet_count": packet_count,
        "latency_s": latency,
        "src_port": src_port,
        "dst_port": dst_port,
        "protocol_tcp": protocol_tcp,
        "protocol_udp": protocol_udp,
        "flag_syn": flag_syn,
        "flag_ack": flag_ack,
        "flag_rst": flag_rst,
        "flag_psh": flag_psh,
        "inbound_outbound_ratio": inbound_outbound_ratio,
        "mean_interarrival_ms": mean_interarrival_ms,
        "std_interarrival_ms": std_interarrival_ms,
        "flow_bytes": flow_bytes,
        "packets_per_second": packets_per_second,
        "bytes_per_packet": bytes_per_packet,
        "failed_auth_count": failed_auth_count,
        "unique_dst_count": unique_dst_count,
        "payload_entropy": payload_entropy,
        "retransmission_rate": retransmission_rate,
        "connection_state_score": connection_state_score,
    }
