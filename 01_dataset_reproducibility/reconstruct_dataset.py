#!/usr/bin/env python3
"""Reconstruct and verify BIAS_TDC_dataset_v1.0.csv from two CSV parts."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output', default=str(HERE/'BIAS_TDC_dataset_v1.0.csv'))
    ap.add_argument('--overwrite', action='store_true')
    args=ap.parse_args()
    out=Path(args.output)
    if out.exists() and not args.overwrite:
        raise SystemExit(f'{out} already exists; use --overwrite to replace it')
    meta=json.loads((HERE/'dataset_split_manifest.json').read_text(encoding='utf-8'))
    parts=[HERE/x['filename'] for x in meta['parts']]
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('wb') as dst:
        for i,p in enumerate(parts):
            with p.open('rb') as src:
                header=src.readline()
                if i==0: dst.write(header)
                for line in src: dst.write(line)
    got=sha256(out)
    expected=meta['reconstructed_sha256']
    if got != expected:
        out.unlink(missing_ok=True)
        raise SystemExit(f'Hash mismatch: expected {expected}, obtained {got}')
    with out.open('rb') as f:
        rows=sum(1 for _ in f)-1
    if rows != meta['total_rows_excluding_header']:
        raise SystemExit(f'Row-count mismatch: expected {meta["total_rows_excluding_header"]}, obtained {rows}')
    print(f'Reconstructed {out} ({rows:,} rows); SHA-256 verified: {got}')

if __name__=='__main__': main()
