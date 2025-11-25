#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Make BPSD_v2 subset_{all,train,validation,test}.tsv

- Split is done by *piece/work*, not by performance.
- Each work_id has 4 performances (AS35, FG58, FJ62, WK64).
- There are 32 works (first movements), 2 are "unused" and excluded.
- Remaining 30 works are split 20 / 2 / 8 into train / validation / test.

TSV format (like MAESTRO):
    <global_id> <TAB> <relative_audio_path>

Where:
- global_id is consistent with audio_to_h5_BPSD.py:
  we enumerate annotated MIDIs in 2_Annotations/ann_audio_midi, and build
  rel paths exactly as in audio_to_h5_BPSD._list_ann_items().
- relative_audio_path is e.g.:
    Beethoven_Op002No1-01_AS35.wav
"""

import os
import re
import argparse
import random
from typing import Dict, List, Tuple

# ---- MUST stay consistent with audio_to_h5_BPSD.py ----

AUDIO_PERF_RE = re.compile(r"Beethoven_(.+)_(AS35|FG58|FJ62|WK64)\.mid$", re.IGNORECASE)


def _list_ann_items(bpsd_root: str) -> List[str]:
    """
    Rebuild the same ordering as audio_to_h5_BPSD._list_ann_items():
      2_Annotations/ann_audio_midi/Beethoven_<work>_<perf>.mid
    ->
      ["Beethoven_<work>_<perf>.wav", ...]
    """
    ann_dir = os.path.join(bpsd_root, "2_Annotations", "ann_audio_midi")
    rels: List[str] = []
    for f in sorted(os.listdir(ann_dir)):
        m = AUDIO_PERF_RE.match(f)
        if m:
            work, perf = m.group(1), m.group(2)
            rels.append(f"Beethoven_{work}_{perf}.wav")
    return rels  # index in this list == global id used in audio.h5


UNUSED_WORK_IDS = {
    "Beethoven_Op010No2-01",
    "Beethoven_Op026-01",
}


def _group_by_work(
    rels: List[str],
) -> Dict[str, List[Tuple[int, str]]]:
    """
    Group (global_id, rel) by work_id.

    rel example: "Beethoven_Op002No1-01_AS35.wav"
    work_id: "Beethoven_Op002No1-01"
    """
    work_to_items: Dict[str, List[Tuple[int, str]]] = {}
    for gid, rel in enumerate(rels):
        base = os.path.splitext(os.path.basename(rel))[0]
        m = re.match(r"(Beethoven_.+)_([A-Z0-9]+)$", base)
        if not m:
            raise ValueError(f"Could not parse work/perf from {rel}")
        work_id = m.group(1)
        work_to_items.setdefault(work_id, []).append((gid, rel))
    return work_to_items


def _collect_rows(
    work_ids: List[str],
    work_to_items: Dict[str, List[Tuple[int, str]]],
) -> List[Tuple[int, str]]:
    rows: List[Tuple[int, str]] = []
    for wid in work_ids:
        items = work_to_items.get(wid, [])
        rows.extend(items)
    # sort by global id for deterministic output
    rows.sort(key=lambda x: x[0])
    return rows


def _write_tsv(path: str, rows: List[Tuple[int, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for gid, rel in rows:
            f.write(f"{gid}\t{rel}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bpsd_root",
        default="dataset/Beethoven_Piano_Sonata_Dataset_v2",
        help="Original BPSD root (with 1_Audio and 2_Annotations).",
    )
    ap.add_argument(
        "--dataset_root",
        default="dataset/BPSD_v2",
        help="Target dataset root (where subset_*.tsv live).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling works before splitting.",
    )
    args = ap.parse_args()

    # 1) Get the rel paths in the SAME order as audio_to_h5_BPSD
    rels = _list_ann_items(args.bpsd_root)
    if not rels:
        raise RuntimeError(
            f"No annotated MIDIs found under {args.bpsd_root}/2_Annotations/ann_audio_midi"
        )

    # 2) Group by work_id
    work_to_items = _group_by_work(rels)
    all_work_ids = sorted(work_to_items.keys())

    print(f"Found {len(all_work_ids)} works:")
    for wid in all_work_ids:
        print("  ", wid, f"({len(work_to_items[wid])} performances)")

    # 3) Exclude the unused works
    used_work_ids = [w for w in all_work_ids if w not in UNUSED_WORK_IDS]

    if len(all_work_ids) - len(used_work_ids) != len(UNUSED_WORK_IDS):
        print(
            "[WARN] Number of excluded works doesn't match len(UNUSED_WORK_IDS). "
            "Check UNUSED_WORK_IDS."
        )

    if len(used_work_ids) != 30:
        print(
            f"[WARN] Expected 30 used works after exclusion, got {len(used_work_ids)}."
        )

    # 4) Shuffle and split 20 / 2 / 8
    rng = random.Random(args.seed)
    rng.shuffle(used_work_ids)

    n_train, n_val = 20, 2
    train_works = used_work_ids[:n_train]
    val_works = used_work_ids[n_train : n_train + n_val]
    test_works = used_work_ids[n_train + n_val :]

    print("\nTrain works:")
    for w in sorted(train_works):
        print("  ", w)
    print("\nValidation works:")
    for w in sorted(val_works):
        print("  ", w)
    print("\nTest works:")
    for w in sorted(test_works):
        print("  ", w)

    # 5) Collect rows per split
    train_rows = _collect_rows(train_works, work_to_items)
    val_rows = _collect_rows(val_works, work_to_items)
    test_rows = _collect_rows(test_works, work_to_items)
    all_rows = _collect_rows(train_works + val_works + test_works, work_to_items)

    # 6) Write TSVs
    subset_all = os.path.join(args.dataset_root, "subset_all.tsv")
    subset_train = os.path.join(args.dataset_root, "subset_train.tsv")
    subset_val = os.path.join(args.dataset_root, "subset_validation.tsv")
    subset_test = os.path.join(args.dataset_root, "subset_test.tsv")

    _write_tsv(subset_all, all_rows)
    _write_tsv(subset_train, train_rows)
    _write_tsv(subset_val, val_rows)
    _write_tsv(subset_test, test_rows)

    print("\nWrote:")
    print(f"  {subset_all}     ({len(all_rows)} rows)")
    print(f"  {subset_train}   ({len(train_rows)} rows)")
    print(f"  {subset_val}     ({len(val_rows)} rows)")
    print(f"  {subset_test}    ({len(test_rows)} rows)")


if __name__ == "__main__":
    main()
