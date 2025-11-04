#!/usr/bin/env python3
import os, re, argparse

PERFS = ("AS35", "FG58", "FJ62", "WK64")


def discover_items(bpsd_root: str):
    ann_midi_dir = os.path.join(bpsd_root, "2_Annotations", "ann_audio_midi")
    rows = []
    for f in sorted(os.listdir(ann_midi_dir)):
        m = re.match(r"Beethoven_(.+)_(AS35|FG58|FJ62|WK64)\.mid$", f, re.IGNORECASE)
        if m:
            work, perf = m.group(1), m.group(2)
            rel = f"{work}/{perf}.wav"
            rows.append((work, perf, rel))
    return rows


def write_subset(path: str, rels, rel2gid):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as w:
        for rel in rels:
            gid = rel2gid[rel]
            w.write(f"{gid}\t{rel}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpsd_root", default="dataset/Beethoven_Piano_Sonata_Dataset_v2")
    ap.add_argument("--dataset_root", default="dataset/BPSD")
    ap.add_argument("--val_perf", default="FJ62", choices=PERFS)
    ap.add_argument("--test_perf", default="WK64", choices=PERFS)
    args = ap.parse_args()

    items = discover_items(args.bpsd_root)  # global, sorted
    rels = [rel for _, _, rel in items]
    rel2gid = {rel: i for i, rel in enumerate(rels)}  # global index map

    train, val, test = [], [], []
    for work, perf, rel in items:
        if perf == args.val_perf:
            val.append(rel)
        elif perf == args.test_perf:
            test.append(rel)
        else:
            train.append(rel)

    write_subset(os.path.join(args.dataset_root, "subset_train.tsv"), train, rel2gid)
    write_subset(os.path.join(args.dataset_root, "subset_validation.tsv"), val, rel2gid)
    write_subset(os.path.join(args.dataset_root, "subset_test.tsv"), test, rel2gid)

    print("Wrote subsets with GLOBAL indices to", args.dataset_root)
    print("counts — train:", len(train), "val:", len(val), "test:", len(test))


if __name__ == "__main__":
    main()
