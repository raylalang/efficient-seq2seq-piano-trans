#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copy/rename projected motif interval TSVs into DATASET_ROOT/motif_intervals/ with a canonical name
that the dataloader can easily find.

Assumes you already ran project_motifs.py and produced files like:
  <motif_out_dir>/motif_intervals_audio_<work>_<perf>.tsv

Usage:
  python collect_motif_intervals_BPSD.py --motif_out_dir /path/to/motif_out                                          --dataset_root /path/to/DATASET_ROOT
"""
import os, re, argparse, shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motif_out_dir", default="dataset/Beethoven_motif/out")
    ap.add_argument("--dataset_root", default="dataset/BPSD")
    args = ap.parse_args()

    dst = os.path.join(args.dataset_root, "motif_intervals")
    os.makedirs(dst, exist_ok=True)

    n = 0
    for f in sorted(os.listdir(args.motif_out_dir)):
        m = re.match(r"motif_intervals_audio_(.+)_(AS35|FG58|FJ62|WK64)\.tsv$", f)
        if not m:
            continue
        work, perf = m.group(1), m.group(2)
        src = os.path.join(args.motif_out_dir, f)
        out = os.path.join(dst, f"Beethoven_{work}_{perf}.tsv")
        os.utime(src, None)
        shutil.copy2(src, out)
        n += 1
    print("Copied", n, "interval TSVs to", dst)


if __name__ == "__main__":
    main()
