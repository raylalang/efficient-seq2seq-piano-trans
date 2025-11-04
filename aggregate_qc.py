#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aggregate qc_*.json files produced by project_motifs.py and print a summary table.
Usage:
  python aggregate_qc.py --qc_dir /path/to/out > summary.tsv
"""
import os, argparse, json, glob
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qc_dir', required=True)
    args = ap.parse_args()
    rows = []
    for path in glob.glob(os.path.join(args.qc_dir, 'qc_*.json')):
        with open(path, 'r') as f:
            j = json.load(f)
        w = j.get('work_id'); p = j.get('performance_id')
        A = j.get('check_A_downbeat_agreement', {})
        B = j.get('check_B_pickup', {})
        C = j.get('check_C_units', {})
        proj = j.get('projection', {})
        rows.append({
            'work': w, 'perf': p,
            'downbeat_pass': A.get('pass'),
            'downbeat_max_err': A.get('max_abs_error'),
            'pickup_mu_min': B.get('mu_min'),
            'units_median_bar': C.get('median_bar_units') if C.get('status')=='ok' else None,
            'units_p90_bar': C.get('p90_bar_units') if C.get('status')=='ok' else None,
            'intervals': proj.get('num_rows'),
            'snapped': proj.get('snapped'),
            'snapped_ratio': proj.get('snapped_ratio')
        })
    if not rows:
        print('No qc_*.json files found in', args.qc_dir)
        return
    df = pd.DataFrame(rows).sort_values(['work','perf'])
    print(df.to_csv(sep='\t', index=False))

if __name__ == '__main__':
    main()
