# BIAS+TDC Blockchain Benchmark v1.0

This package contains the reproducible software benchmark used to characterize the
permissioned PBFT blockchain component proposed for the BIAS model.

## Configuration

- Permissioned PBFT network with 7 validator cluster heads;
- tolerance of up to 2 Byzantine validators;
- block interval: 0.5 s;
- block capacities: 64, 128, and 256 transactions;
- 10 runs per configuration;
- ECDH P-256 + HKDF-SHA256 for 256-bit session-key derivation;
- AES-256-GCM for payload confidentiality and integrity;
- ECDSA P-256 for cluster-head and validator signatures;
- SHA-256 for transaction and block hashing.

The benchmark is a single-host software prototype that measures cryptographic and
PBFT message-processing overhead. It does not represent wide-area network delay.
Ledger commitment is asynchronous relative to the online threat-classification path.

## Run

```bash
python blockchain_benchmark.py
```

The reported results are stored in `blockchain_benchmark_results.csv`.
