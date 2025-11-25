#!/usr/bin/env python3
import os
import json
import argparse
from glob import glob

import numpy as np
import pandas as pd

from data.constants import sm_tokenizer
from data.symbolic_music_tokenizer import TokenOnset


def analyze(test_dir: str, out_csv: str = None):
    """
    Inspect how many onset tokens appear in target vs generated sequences,
    using the *.output.json files written by on_test_epoch_end().

    For each piece:
      - counts target_tokens and output_tokens (excluding PAD/EOS)
      - counts how many of those are TokenOnset
      - computes onset fraction for target and output

    Also prints global aggregates.
    """

    paths = sorted(glob(os.path.join(test_dir, "*.output.json")))
    if not paths:
        raise FileNotFoundError(f"No *.output.json found in {test_dir}")

    recs = []
    total_toks_t = total_on_t = 0
    total_toks_o = total_on_o = 0

    for p in paths:
        with open(p, "r") as f:
            obj = json.load(f)

        piece = os.path.splitext(os.path.basename(p))[0]  # e.g. "Op002No1-01_AS35"

        n_tok_t = 0
        n_on_t = 0
        n_tok_o = 0
        n_on_o = 0

        for row in obj["data_list"]:
            tgt = row["target_tokens"]
            out = row["output_tokens"]

            # target side
            for t in tgt:
                t = int(t)
                if t in (sm_tokenizer.PAD, sm_tokenizer.EOS):
                    continue
                n_tok_t += 1
                if TokenOnset.is_instance(t):
                    n_on_t += 1

            # output side
            for t in out:
                t = int(t)
                if t in (sm_tokenizer.PAD, sm_tokenizer.EOS):
                    continue
                n_tok_o += 1
                if TokenOnset.is_instance(t):
                    n_on_o += 1

        total_toks_t += n_tok_t
        total_on_t += n_on_t
        total_toks_o += n_tok_o
        total_on_o += n_on_o

        recs.append(
            dict(
                piece=piece,
                target_tokens=n_tok_t,
                target_onsets=n_on_t,
                target_onset_frac=n_on_t / max(1, n_tok_t),
                output_tokens=n_tok_o,
                output_onsets=n_on_o,
                output_onset_frac=n_on_o / max(1, n_tok_o),
            )
        )

    print("=== GLOBAL ===")
    print(
        f"TARGET : tokens={total_toks_t}  onsets={total_on_t}  "
        f"onset_frac={total_on_t / max(1, total_toks_t):.4f}"
    )
    print(
        f"OUTPUT : tokens={total_toks_o}  onsets={total_on_o}  "
        f"onset_frac={total_on_o / max(1, total_toks_o):.4f}"
    )

    df = pd.DataFrame(recs).sort_values("piece")
    if out_csv is not None:
        df.to_csv(out_csv, index=False)
        print(f"[analyze_mnid_onsets] wrote per-piece stats to {out_csv}")
    else:
        # print a small preview
        print("\nSample rows:")
        print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--test_dir",
        type=str,
        help="Directory containing *.output.json from on_test_epoch_end()",
    )
    ap.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Optional path to write per-piece stats CSV",
    )
    args = ap.parse_args()
    analyze(args.test_dir, args.out_csv)


if __name__ == "__main__":
    main()
