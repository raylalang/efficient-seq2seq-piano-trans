import os
import pandas as pd
import numpy as np
import json

MIDI_DIR = "dataset/maestro-v3.0.0"
MIDI_LIST = "dataset/maestro-v3.0.0/subset_all.tsv"
OUT_DIR = "dataset/maestro-v3.0.0/csa"


def _already_done(out_dir, mp):
    stem = os.path.splitext(os.path.basename(mp))[0]
    d = os.path.join(out_dir, stem)
    mg = os.path.join(d, "motif_groups.json")
    ml = os.path.join(d, "mnid_labels.npy")
    try:
        if not (os.path.getsize(mg) > 2 and os.path.getsize(ml) > 0):
            return False
        # quick validation
        with open(mg, "r") as f:
            json.load(f)
        _ = np.load(ml, mmap_mode="r")
        return True
    except Exception:
        return False


midi_paths = pd.read_csv(MIDI_LIST, sep="\t", header=None).iloc[:, 1].tolist()
midi_paths = [os.path.join(MIDI_DIR, p) for p in midi_paths]
resolved = []
for p in midi_paths:
    cand = p.replace(".wav", ".midi")
    if not os.path.isfile(cand):
        cand2 = p.replace(".wav", ".mid")
        if os.path.isfile(cand2):
            cand = cand2
    if not os.path.isfile(cand):
        raise FileNotFoundError(f"Missing MIDI file (tried .midi/.mid): {p}")
    resolved.append(cand)
midi_paths = resolved

done = 0
pending = []
for p in midi_paths:
    if _already_done(OUT_DIR, p):
        done += 1
    else:
        pending.append(p)
midi_paths = pending
print(f"Found {done} already done, {len(midi_paths)} to process.")
