#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audit BPSD musical↔physical sync without motifs.
For every (work, performance) found under 2_Annotations, it checks:
- A: downbeat agreement (ann_audio_measure vs syncInfo via Φ⁻¹)  (PASS if max_abs_error < 1e-3)
- B: pickup presence via min(μ) < 1.0

Usage:
  python audit_sync.py --root /path/to/Beethoven_Piano_Sonata_Dataset_v2 --works Op002No1-01 Op002No2-01 --perfs AS35 FG58 FJ62 WK64 --out /tmp/audit_sync.json
"""
import os, argparse, json, numpy as np
import pandas as pd

def read_semicolon_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=';', engine='python')

def load_syncinfo(path: str):
    df = read_semicolon_csv(path)
    cols = [c.strip().lower() for c in df.columns]
    if cols == ['time', 'measure']:
        t = df.iloc[:,0].astype(float).to_numpy()
        mu = df.iloc[:,1].astype(float).to_numpy()
    elif cols == ['measure', 'time']:
        mu = df.iloc[:,0].astype(float).to_numpy()
        t = df.iloc[:,1].astype(float).to_numpy()
    else:
        raise ValueError(f'Unexpected syncInfo header: {df.columns.tolist()} in {path}')
    order = np.argsort(mu)
    mu = mu[order]; t = t[order]
    uniq_mu, idx = np.unique(mu, return_inverse=True)
    t_avg = np.zeros_like(uniq_mu)
    counts = np.zeros_like(uniq_mu)
    for i, g in enumerate(idx):
        t_avg[g] += t[i]; counts[g] += 1
    t_avg = t_avg / np.maximum(counts, 1)
    return uniq_mu, t_avg

def piecewise_linear_phi(mu_grid, t_grid):
    mu = mu_grid.astype(float).copy()
    t = t_grid.astype(float).copy()
    eps = 1e-9
    for i in range(1, len(mu)):
        if mu[i] <= mu[i-1]:
            mu[i] = mu[i-1] + eps
    def phi_inv(query_t):
        # build inverse by swapping domains
        t2 = t.copy(); mu2 = mu.copy()
        for i in range(1, len(t2)):
            if t2[i] <= t2[i-1]:
                t2[i] = t2[i-1] + eps
        return np.interp(query_t, t2, mu2, left=mu2[0], right=mu2[-1])
    return phi_inv

def load_downbeats(path: str):
    df = read_semicolon_csv(path)
    cols = [c.strip().lower() for c in df.columns]
    if cols == ['time', 'measure']:
        t = df.iloc[:,0].astype(float).to_numpy()
        m = df.iloc[:,1].astype(float).to_numpy()
    elif cols == ['measure', 'time']:
        m = df.iloc[:,0].astype(float).to_numpy()
        t = df.iloc[:,1].astype(float).to_numpy()
    else:
        raise ValueError(f'Unexpected measure header: {df.columns.tolist()} in {path}')
    return t, m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--works', nargs='+', required=True)
    ap.add_argument('--perfs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    base = os.path.join(args.root, '2_Annotations')
    out_rows = []
    for w in args.works:
        for p in args.perfs:
            sync_path = os.path.join(base, 'ann_audio_syncInfo', f'Beethoven_{w}_{p}.csv')
            meas_path = os.path.join(base, 'ann_audio_measure', f'Beethoven_{w}_{p}.csv')
            if not (os.path.exists(sync_path) and os.path.exists(meas_path)):
                out_rows.append({'work': w, 'perf': p, 'status': 'missing', 'syncInfo': os.path.exists(sync_path), 'measure': os.path.exists(meas_path)})
                continue
            mu, t = load_syncinfo(sync_path)
            phi_inv = piecewise_linear_phi(mu, t)
            tb, mb = load_downbeats(meas_path)
            # Keep only integer downbeats from the measure file
            keep = [i for i, m in enumerate(mb) if abs(m - round(m)) < 1e-6]
            errs = []
            for i in keep:
                mu_hat = float(phi_inv(tb[i]))
                errs.append(abs(mu_hat - mb[i]))
            max_err = float(np.max(errs)) if errs else 0.0
            mean_err = float(np.mean(errs)) if errs else 0.0
            pickup = float(np.min(mu)) < 1.0
            out_rows.append({
                'work': w, 'perf': p, 'status': 'ok',
                'downbeat_max_err': max_err, 'downbeat_mean_err': mean_err,
                'downbeat_pass': max_err < 1e-3, 'pickup_detected': pickup
            })
    with open(args.out, 'w') as f:
        json.dump(out_rows, f, indent=2)
    print('Wrote', args.out)

if __name__ == '__main__':
    main()
