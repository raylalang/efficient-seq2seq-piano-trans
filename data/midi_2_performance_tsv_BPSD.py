#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Make BPSD cache/<work>><perf>.mid and cache/<work>><perf>.midi-notes.tsv
with the EXACT SAME columns and format as the MAESTRO pipeline.

Columns (tab-separated, with header):
type    type_id    onset_sec   duration_sec    offset_sec  pitch   velocity
"""
import os, re, argparse, shutil
import pandas as pd
from glob import glob

# same libs as your MAESTRO script
import partitura

# import symusic  # optional: not needed here


def find_bpsd_midis(bpsd_root: str):
    ann_midi_dir = os.path.join(bpsd_root, "2_Annotations", "ann_audio_midi")
    if not os.path.isdir(ann_midi_dir):
        raise FileNotFoundError(f"Missing dir: {ann_midi_dir}")
    return sorted(glob(os.path.join(ann_midi_dir, "Beethoven_*_*.mid")))


def parse_work_perf(basename: str):
    # keep the same perf IDs
    m = re.match(r"Beethoven_(.+)_(AS35|FG58|FJ62|WK64)\.mid$", basename, re.IGNORECASE)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def process_midi_to_cache(mid_src_path: str, dataset_dir: str):
    base = os.path.basename(mid_src_path)
    work, perf = parse_work_perf(base)
    if work is None:
        return False

    # relpath in cache uses ">"
    rel_gt = f"{work}>{perf}"
    notes_tsv_path = os.path.join(dataset_dir, "cache", rel_gt + ".midi-notes.tsv")
    mid_out_path = os.path.join(dataset_dir, "cache", rel_gt + ".mid")
    os.makedirs(os.path.dirname(notes_tsv_path), exist_ok=True)

    # copy .mid
    shutil.copyfile(mid_src_path, mid_out_path)

    # EXACTLY the same note extraction + columns as your MAESTRO script
    perf = partitura.load_performance(
        mid_src_path, merge_tracks=True, pedal_threshold=64
    )
    na = perf.note_array()  # onset_sec, duration_sec, pitch, velocity, ...

    df_notes = pd.DataFrame(
        {
            "type": "note",  # identical
            "type_id": 1,  # identical
            "onset_sec": na["onset_sec"],
            "duration_sec": na["duration_sec"],
            "offset_sec": na["onset_sec"] + na["duration_sec"],
            "pitch": na["pitch"],
            "velocity": na["velocity"],
        }
    )
    # same stable ordering as MAESTRO version
    df_notes.sort_values(
        by=["onset_sec", "type_id", "pitch"], ascending=[True, True, True], inplace=True
    )

    # write WITH header, tab-separated
    df_notes.to_csv(notes_tsv_path, sep="\t", index=False)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpsd_root", default="dataset/Beethoven_Piano_Sonata_Dataset_v2")
    ap.add_argument(
        "--dataset_root", default="dataset/BPSD"
    )  # target root (like MAESTRO)
    args = ap.parse_args()

    mids = find_bpsd_midis(args.bpsd_root)
    ok = 0
    for mp in mids:
        ok += int(process_midi_to_cache(mp, args.dataset_root))
    print(
        f"Done. Wrote {ok} cache .mid/.midi-notes.tsv files under {args.dataset_root}/cache"
    )


if __name__ == "__main__":
    main()
