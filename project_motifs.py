#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Project BPS-motif spans to BPSD audio and run confirmation checks (A–D).
Usage example:
python project_motifs.py --root /path/to/Beethoven_Piano_Sonata_Dataset_v2 \  --work Op002No1-01 --performances AB96 WK64 \  --motif_csv /path/to/csv_label/01-1.csv --outdir /tmp/out --make_mask
"""
from __future__ import annotations

import os, json, argparse, math
from typing import Tuple, Dict, List, Optional
import numpy as np
import pandas as pd


def read_semicolon_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", engine="python")


def load_syncinfo(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mu, t) sorted by mu, with duplicates removed by averaging times."""
    df = read_semicolon_csv(path)
    cols = [c.strip().lower() for c in df.columns]
    if cols == ["time", "measure"]:
        t = df.iloc[:, 0].astype(float).to_numpy()
        mu = df.iloc[:, 1].astype(float).to_numpy()
    elif cols == ["measure", "time"]:
        mu = df.iloc[:, 0].astype(float).to_numpy()
        t = df.iloc[:, 1].astype(float).to_numpy()
    else:
        raise ValueError(f"Unexpected syncInfo header: {df.columns.tolist()} in {path}")
    # Sort by mu
    order = np.argsort(mu)
    mu = mu[order]
    t = t[order]
    # Deduplicate mu by averaging t
    uniq_mu, idx = np.unique(mu, return_inverse=True)
    t_avg = np.zeros_like(uniq_mu)
    counts = np.zeros_like(uniq_mu)
    for i, g in enumerate(idx):
        t_avg[g] += t[i]
        counts[g] += 1
    t_avg = t_avg / np.maximum(counts, 1)
    return uniq_mu, t_avg


def piecewise_linear_phi(mu_grid: np.ndarray, t_grid: np.ndarray):
    """Return two callables: phi(mu)->t and phi_inv(t)->mu.
    Assumes mu_grid strictly increasing; if not, it is made strictly increasing by tiny jitter.
    """
    mu = mu_grid.astype(float).copy()
    t = t_grid.astype(float).copy()
    eps = 1e-9
    for i in range(1, len(mu)):
        if mu[i] <= mu[i - 1]:
            mu[i] = mu[i - 1] + eps

    def phi(query_mu):
        return np.interp(query_mu, mu, t, left=t[0], right=t[-1])

    # Build inverse by swapping domains; ensure strictly increasing t
    t2 = t.copy()
    mu2 = mu.copy()
    for i in range(1, len(t2)):
        if t2[i] <= t2[i - 1]:
            t2[i] = t2[i - 1] + eps

    def phi_inv(query_t):
        return np.interp(query_t, t2, mu2, left=mu2[0], right=mu2[-1])

    return phi, phi_inv


def parse_ts(ts_str: str) -> Tuple[int, int]:
    ts_str = str(ts_str).strip()
    if ts_str.lower() in ("nan", "none", ""):
        raise ValueError("Missing TS (time signature) in motif CSV row.")
    if "/" not in ts_str:
        raise ValueError(f"Unexpected TS format: {ts_str}")
    a, b = ts_str.split("/")
    return int(a), int(b)


def B_q(a: int, b: int) -> float:
    return a * (4.0 / b)


def compute_mu_from_motif_row(row: pd.Series) -> Tuple[float, float, str]:
    """Return (mu_start, mu_end, motif_id). Expects columns: measure, start_beat, duration, TS, type."""
    try:
        measure = int(row["measure"])
    except Exception:
        measure = int(float(row["measure"]))
    start_beat = float(row["start_beat"])
    duration = float(row["duration"])
    motif_id = str(row.get("type", "")).strip()
    a, b = parse_ts(row["TS"])
    bq = B_q(a, b)
    m_prime = 0 if measure < 0 else measure
    mu_start = m_prime + (start_beat / bq)
    mu_end = mu_start + (duration / bq)
    return mu_start, mu_end, motif_id


def load_downbeats(path: str) -> Tuple[np.ndarray, np.ndarray]:
    df = read_semicolon_csv(path)
    cols = [c.strip().lower() for c in df.columns]
    if cols == ["time", "measure"]:
        t = df.iloc[:, 0].astype(float).to_numpy()
        m = df.iloc[:, 1].astype(float).to_numpy()
    elif cols == ["measure", "time"]:
        m = df.iloc[:, 0].astype(float).to_numpy()
        t = df.iloc[:, 1].astype(float).to_numpy()
    else:
        raise ValueError(f"Unexpected measure header: {df.columns.tolist()} in {path}")
    return t, m


def load_beats(path: str) -> np.ndarray:
    df = read_semicolon_csv(path)
    cols = [c.strip().lower() for c in df.columns]
    if cols[0] != "time":
        raise ValueError(f"Unexpected beat header: {df.columns.tolist()} in {path}")
    return df.iloc[:, 0].astype(float).to_numpy()


def estimate_start_end(
    sync_t: np.ndarray, startend_path: Optional[str]
) -> Tuple[float, float]:
    if startend_path and os.path.exists(startend_path):
        df = read_semicolon_csv(startend_path)
        times = df.iloc[:, 0].astype(float).to_numpy()
        if len(times) >= 2:
            return float(np.min(times)), float(np.max(times))
    return float(sync_t[0]), float(sync_t[-1])


def check_A_downbeat_agreement(
    phi_inv, downbeat_times: np.ndarray, downbeat_measures: np.ndarray
) -> Dict:
    errs = []
    for t, m in zip(downbeat_times, downbeat_measures):
        mu_hat = float(phi_inv(t))
        err = abs(mu_hat - round(mu_hat))
        errs.append(err)
    res = {
        "num": int(len(errs)),
        "mean_abs_error": float(np.mean(errs)) if errs else 0.0,
        "max_abs_error": float(np.max(errs)) if errs else 0.0,
        "threshold": 1e-3,
        "pass": bool(len(errs) == 0 or (np.max(errs) < 1e-3)),
    }
    return res


def check_A_downbeat_agreement_v2(phi_inv, downbeat_times, downbeat_measures, tol=1e-6):
    """
    Verify that *true downbeats* (integer bars in ann_audio_measure) map to integers via Φ⁻¹.
    Ignores pickup/partial entries where 'measure' is non-integer (e.g., 0.75).
    """
    errs = []
    kept = 0
    for t, m in zip(downbeat_times, downbeat_measures):
        # keep only integer-bar anchors from ann_audio_measure
        if abs(m - round(m)) > tol:
            continue
        kept += 1
        mu_hat = float(phi_inv(t))
        # compare against the annotated integer m, not round(mu_hat)
        errs.append(abs(mu_hat - m))
    if kept == 0:
        return {
            "num": 0,
            "mean_abs_error": 0.0,
            "max_abs_error": 0.0,
            "threshold": 1e-3,
            "pass": True,
            "note": "no integer downbeats found",
        }
    return {
        "num": int(kept),
        "mean_abs_error": float(np.mean(errs)),
        "max_abs_error": float(np.max(errs)),
        "threshold": 1e-3,
        "pass": float(np.max(errs)) < 1e-3,
    }


def check_B_pickup(mu_grid: np.ndarray) -> Dict:
    mu_min = float(np.min(mu_grid))
    pickup = mu_min < 1.0
    return {
        "mu_min": mu_min,
        "pickup_detected": pickup,
        "policy": "pickup corresponds to 0.xxx (bar 0) if pickup_detected else first bar at 1.000",
    }


def check_C_units(
    motif_df: pd.DataFrame, phi, phi_inv, beat_times: Optional[np.ndarray]
) -> Dict:
    if beat_times is None or len(beat_times) == 0:
        return {"status": "not_run", "reason": "no beat file provided"}
    diffs = []
    for _, row in motif_df.iterrows():
        try:
            mu_start, mu_end, motif_id = compute_mu_from_motif_row(row)
        except Exception:
            continue
        t_start = float(phi(mu_start))
        j = int(np.argmin(np.abs(beat_times - t_start)))
        t_b = float(beat_times[j])
        mu_b = float(phi_inv(t_b))
        diffs.append(abs(mu_start - mu_b))
    if not diffs:
        return {"status": "not_run", "reason": "no usable motif rows"}
    diffs = np.array(diffs)
    return {
        "status": "ok",
        "median_bar_units": float(np.median(diffs)),
        "p90_bar_units": float(np.percentile(diffs, 90)),
        "count": int(len(diffs)),
    }


def project_and_qc(
    root: str,
    work_id: str,
    performance_id: str,
    motif_csv_path: str,
    outdir: str,
    make_mask: bool = False,
    mask_hz: float = 100.0,
) -> Dict:
    base = os.path.join(root, "2_Annotations")
    sync_path = os.path.join(
        base, "ann_audio_syncInfo", f"Beethoven_{work_id}_{performance_id}.csv"
    )
    meas_path = os.path.join(
        base, "ann_audio_measure", f"Beethoven_{work_id}_{performance_id}.csv"
    )
    beat_path = os.path.join(
        base, "ann_audio_beat", f"Beethoven_{work_id}_{performance_id}.csv"
    )
    startend_path = os.path.join(
        base, "ann_audio_startEnd", f"Beethoven_{work_id}_{performance_id}.csv"
    )
    mu_grid, t_grid = load_syncinfo(sync_path)
    phi, phi_inv = piecewise_linear_phi(mu_grid, t_grid)
    downbeat_t, downbeat_m = load_downbeats(meas_path)
    beats_t = load_beats(beat_path) if os.path.exists(beat_path) else None
    t_min, t_max = estimate_start_end(
        t_grid, startend_path if os.path.exists(startend_path) else None
    )
    # qcA = check_A_downbeat_agreement(phi_inv, downbeat_t, downbeat_m)
    qcA = check_A_downbeat_agreement_v2(phi_inv, downbeat_t, downbeat_m)
    qcB = check_B_pickup(mu_grid)
    motif_df = pd.read_csv(motif_csv_path)
    qcC = check_C_units(motif_df, phi, phi_inv, beats_t)
    rows = []
    snapped = 0
    for _, row in motif_df.iterrows():
        try:
            mu_start, mu_end, motif_id = compute_mu_from_motif_row(row)
        except Exception:
            continue
        t_start = float(phi(mu_start))
        t_end = float(phi(mu_end))
        qflag = ""
        if t_start < t_min:
            t_start = t_min
            qflag = "snapped" if not qflag else qflag
        if t_end > t_max:
            t_end = t_max
            qflag = "snapped" if not qflag else qflag
        if t_end <= t_start:
            qflag = "invalid"
            continue
        if qflag == "snapped":
            snapped += 1
        rows.append(
            {
                "work_id": work_id,
                "performance_id": performance_id,
                "motif_id": motif_id,
                "mu_start": round(mu_start, 6),
                "mu_end": round(mu_end, 6),
                "t_start": round(t_start, 3),
                "t_end": round(t_end, 3),
                "quality_flag": qflag,
            }
        )
    os.makedirs(outdir, exist_ok=True)
    out_tsv = os.path.join(
        outdir, f"motif_intervals_audio_{work_id}_{performance_id}.tsv"
    )
    pd.DataFrame(rows).to_csv(out_tsv, sep="\t", index=False)
    mask_path = None
    if make_mask and rows:
        dur = t_max - t_min
        n = int(math.ceil(dur * mask_hz))
        mask = np.zeros(n, dtype=np.uint8)
        for r in rows:
            i0 = max(0, int(math.floor((r["t_start"] - t_min) * mask_hz)))
            i1 = min(n, int(math.ceil((r["t_end"] - t_min) * mask_hz)))
            mask[i0:i1] = 1
        mask_path = os.path.join(
            outdir, f"motif_mask_{work_id}_{performance_id}_{int(mask_hz)}Hz.npz"
        )
        np.savez_compressed(mask_path, mask=mask, t_min=t_min, t_max=t_max, sr=mask_hz)
    qc = {
        "work_id": work_id,
        "performance_id": performance_id,
        "paths": {
            "syncInfo": sync_path,
            "measure": meas_path,
            "beat": beat_path if os.path.exists(beat_path) else None,
        },
        "check_A_downbeat_agreement": qcA,
        "check_B_pickup": qcB,
        "check_C_units": qcC,
        "projection": {
            "num_rows": len(rows),
            "snapped": snapped,
            "snapped_ratio": float(snapped / max(1, len(rows))),
        },
        "outputs": {"intervals_tsv": out_tsv, "mask_npz": mask_path},
    }
    qc_path = os.path.join(outdir, f"qc_{work_id}_{performance_id}.json")
    with open(qc_path, "w") as f:
        json.dump(qc, f, indent=2)
    return {"qc_path": qc_path, "intervals_tsv": out_tsv, "mask_npz": mask_path}


def main():
    ap = argparse.ArgumentParser(
        description="Project BPS-motif spans to BPSD audio and run confirmation checks (A–D)."
    )
    ap.add_argument(
        "--root", required=True, help="Path to Beethoven_Piano_Sonata_Dataset_v2"
    )
    ap.add_argument("--work", required=True, help="Work ID, e.g., Op002No1-01")
    ap.add_argument(
        "--performances", nargs="+", required=True, help="List like AS35 FG58 FJ62 WK64"
    )
    ap.add_argument(
        "--motif_csv",
        required=True,
        help="Path to motif CSV for this work (e.g., csv_label/01-1.csv)",
    )
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument(
        "--make_mask", action="store_true", help="Emit 100 Hz motif mask .npz"
    )
    ap.add_argument(
        "--mask_hz",
        type=float,
        default=100.0,
        help="Sampling rate for mask (default 100 Hz)",
    )
    args = ap.parse_args()

    results = []
    for perf in args.performances:
        res = project_and_qc(
            args.root,
            args.work,
            perf,
            args.motif_csv,
            args.outdir,
            args.make_mask,
            args.mask_hz,
        )
        results.append(res)
    index_path = os.path.join(args.outdir, "index.jsonl")
    with open(index_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("Wrote outputs to:", args.outdir)


if __name__ == "__main__":
    main()
