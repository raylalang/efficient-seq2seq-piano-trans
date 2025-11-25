#!/usr/bin/env python3
import sys
import os
import random
from collections import defaultdict


def main():
    if len(sys.argv) < 2:
        print("Usage: python make_sonata_split.py <input_tsv>")
        sys.exit(1)

    input_tsv = sys.argv[1]
    if not os.path.exists(input_tsv):
        print(f"Input file not found: {input_tsv}")
        sys.exit(1)

    # Read rows: idx \t path
    by_sonata = defaultdict(list)  # sonata_id -> list of (idx, path)
    with open(input_tsv, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"Bad line (expected 'idx<TAB>path'): {line}")
            idx, path = parts
            # "Op002No1-01/AS35.wav" -> sonata_id = "Op002No1-01"
            sonata_id = path.split("/")[0]
            by_sonata[sonata_id].append((idx, path))

    sonatas = sorted(by_sonata.keys())
    n_sonatas = len(sonatas)
    print(f"Found {n_sonatas} sonatas.")

    if n_sonatas != 32:
        print(f"WARNING: expected 32 sonatas, got {n_sonatas}")

    # Reproducible shuffle
    rng = random.Random(1234)
    rng.shuffle(sonatas)

    # 20 / 4 / 8 split
    n_train, n_val, n_test = 20, 4, 8
    assert n_train + n_val + n_test == n_sonatas, "Split sizes must sum to #sonatas"

    train_sonatas = set(sonatas[:n_train])
    val_sonatas = set(sonatas[n_train : n_train + n_val])
    test_sonatas = set(sonatas[n_train + n_val :])

    print("Train sonatas:", sorted(train_sonatas))
    print("Val   sonatas:", sorted(val_sonatas))
    print("Test  sonatas:", sorted(test_sonatas))

    # Write out three subset files, same format: idx<TAB>path
    def write_split(fname, selected_sonatas):
        with open(fname, "w") as out:
            for s in sorted(selected_sonatas):
                for idx, path in by_sonata[s]:
                    out.write(f"{idx}\t{path}\n")

    out_dir = os.path.dirname(os.path.abspath(input_tsv))
    train_path = os.path.join(out_dir, "subset_train.tsv")
    val_path = os.path.join(out_dir, "subset_validation.tsv")
    test_path = os.path.join(out_dir, "subset_test.tsv")

    write_split(train_path, train_sonatas)
    write_split(val_path, val_sonatas)
    write_split(test_path, test_sonatas)

    # Simple sanity counts
    def count_rows(p):
        c = 0
        with open(p, "r") as f:
            for _ in f:
                c += 1
        return c

    print("Wrote:")
    print(f"  {train_path}: {count_rows(train_path)} rows")
    print(f"  {val_path}:   {count_rows(val_path)} rows")
    print(f"  {test_path}:  {count_rows(test_path)} rows")


if __name__ == "__main__":
    main()
