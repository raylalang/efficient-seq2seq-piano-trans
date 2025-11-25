"""
Build per-performance motif note labels for BPSD, using:
- BPSD_v2/matches/*.csv (note-level BPS-motif -> BPSD mapping)
- BPSD ann_score_note / ann_audio_note (for score<->time alignment)
- BPSD cache/*.midi-notes.tsv (performance MIDI notes, MAESTRO-style)

For each performance, writes:
    DATASET_ROOT/cache/Beethoven_<work_id>><perf_id>.midi-motif.tsv

Columns = midi-notes.tsv columns +:
    is_motif    {0,1}
    motif_id    occurrence_id in BPS-motif (e.g. "A-3")
    motif_class motif class (e.g. "a")
    score_idx   row index in ann_score_note (0-based, -1 if unmatched)
"""

import os
import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from tqdm import tqdm

# Completely drop motif supervision for these BPS piece_ids
BAD_PIECE_IDS = {"06-1", "12-1"}

# Performances we care about
PERF_IDS = ("AS35", "FG58", "FJ62", "WK64")

# Max |t_midi - t_score| to accept MIDI->score alignment
TIME_TOLERANCE = 0.05  # seconds


def _norm_meas(x) -> str:
    """Normalize measure float/str to a canonical string key."""
    return f"{float(x):.3f}"


def load_score_motif_labels(
    work_id: str,
    matches_root: Path,
    occ_root: Path,
) -> Dict[int, Dict[str, object]]:
    """
    From BPSD_v2 matches/occurrences, build mapping:
        score_idx -> {is_motif, motif_id, motif_class}

    score_idx is the 0-based row index in ann_score_note (derived from bpsd_note_id).
    """
    matches_path = matches_root / f"{work_id}.csv"
    occ_path = occ_root / f"{work_id}.csv"
    if not matches_path.exists() or not occ_path.exists():
        raise FileNotFoundError(f"Missing matches/occurrences for work_id={work_id}")

    matches = pd.read_csv(matches_path)
    occ = pd.read_csv(occ_path)

    piece_ids = sorted(set(matches["piece_id"].astype(str)))
    if any(pid in BAD_PIECE_IDS for pid in piece_ids):
        # keep dataset for transcription, but no motif supervision at all
        return {}

    # Keep only occurrences with reasonable coverage
    if "missing_ratio" in occ.columns and "n_matched_notes" in occ.columns:
        good_occ = occ[(occ["n_matched_notes"] > 0) & (occ["missing_ratio"] <= 0.5)]
        good_occ_ids = set(good_occ["occurrence_id"].astype(str))
    else:
        good_occ_ids = set(occ["occurrence_id"].astype(str))

    m = matches[matches["match_status"] == "OK"].copy()
    m = m[m["occurrence_id"].isin(good_occ_ids)]

    out: Dict[int, Dict[str, object]] = {}
    for _, row in m.iterrows():
        nid = row.get("bpsd_note_id")
        if not isinstance(nid, str) or not nid.startswith("n"):
            continue
        try:
            score_idx = int(nid[1:])
        except ValueError:
            continue
        occ_id = str(row["occurrence_id"])
        motif_class = str(row["motif_class"])
        if score_idx not in out:
            out[score_idx] = {
                "is_motif": 1,
                "motif_id": occ_id,
                "motif_class": motif_class,
            }
        else:
            # already labeled; keep first (we don't distinguish overlaps here)
            pass
    return out


# def build_score_time_map(
#     work_id: str,
#     bpsd_root: Path,
# ) -> Tuple[pd.DataFrame, Dict[int, Tuple[float, float]]]:
#     """
#     Build mapping score_idx -> (start_sec, end_sec) for a work_id.

#     Uses:
#       2_Annotations/ann_score_note/<work_id>.csv
#       2_Annotations/ann_audio_note/<work_id>_<perf>.csv

#     Here work_id already includes the 'Beethoven_' prefix,
#     e.g. 'Beethoven_Op002No1-01'.
#     """
#     score_path = bpsd_root / "2_Annotations" / "ann_score_note" / f"{work_id}.csv"
#     if not score_path.exists():
#         raise FileNotFoundError(score_path)

#     score_df = pd.read_csv(score_path, sep=";")

#     # pick one audio-note annotation file (any perf Id)
#     audio_dir = bpsd_root / "2_Annotations" / "ann_audio_note"
#     candidates = sorted(audio_dir.glob(f"{work_id}_*.csv"))
#     if not candidates:
#         raise FileNotFoundError(f"No ann_audio_note for work_id={work_id}")
#     audio_df = pd.read_csv(candidates[0], sep=";")

#     # index audio rows by (pitch, start_meas)
#     audio_index: Dict[Tuple[int, str], list] = {}
#     for a_idx, a in audio_df.iterrows():
#         key = (int(a["pitch"]), _norm_meas(a["start_meas"]))
#         audio_index.setdefault(key, []).append(a_idx)

#     score_to_time: Dict[int, Tuple[float, float]] = {}
#     for s_idx, s in score_df.iterrows():
#         key = (int(s["pitch"]), _norm_meas(s["start_meas"]))
#         cand = audio_index.get(key)
#         if not cand:
#             continue
#         # greedily take one audio note per score note
#         a_idx = cand.pop(0)
#         arow = audio_df.loc[a_idx]
#         score_to_time[s_idx] = (float(arow["start"]), float(arow["end"]))

#     return score_df, score_to_time


def build_score_time_map(
    work_id: str,
    perf_id: str,
    bpsd_root: Path,
) -> Tuple[pd.DataFrame, Dict[int, Tuple[float, float]]]:
    """
    Build mapping score_idx -> (start_sec, end_sec) for a specific (work_id, perf_id).

    Uses:
      2_Annotations/ann_score_note/<work_id>.csv
      2_Annotations/ann_audio_note/<work_id>_<perf_id>.csv
    """
    score_path = bpsd_root / "2_Annotations" / "ann_score_note" / f"{work_id}.csv"
    if not score_path.exists():
        raise FileNotFoundError(score_path)

    score_df = pd.read_csv(score_path, sep=";")

    audio_dir = bpsd_root / "2_Annotations" / "ann_audio_note"
    audio_path = audio_dir / f"{work_id}_{perf_id}.csv"
    if not audio_path.exists():
        # Fallback to old behaviour, but be loud about it
        candidates = sorted(audio_dir.glob(f"{work_id}_*.csv"))
        if not candidates:
            raise FileNotFoundError(f"No ann_audio_note for work_id={work_id}")
        print(
            f"[WARN] ann_audio_note missing for {work_id}_{perf_id}, "
            f"falling back to {candidates[0].name}"
        )
        audio_path = candidates[0]

    audio_df = pd.read_csv(audio_path, sep=";")

    # index audio rows by (pitch, start_meas) as before
    audio_index: Dict[Tuple[int, str], list] = {}
    for a_idx, a in audio_df.iterrows():
        key = (int(a["pitch"]), _norm_meas(a["start_meas"]))
        audio_index.setdefault(key, []).append(a_idx)

    score_to_time: Dict[int, Tuple[float, float]] = {}
    for s_idx, s in score_df.iterrows():
        key = (int(s["pitch"]), _norm_meas(s["start_meas"]))
        cand = audio_index.get(key)
        if not cand:
            continue
        a_idx = cand.pop(0)
        arow = audio_df.loc[a_idx]
        score_to_time[s_idx] = (float(arow["start"]), float(arow["end"]))

    return score_df, score_to_time


def build_midi_motif_for_perf(
    work_id: str,
    perf_id: str,
    dataset_root: Path,
    score_df: pd.DataFrame,
    score_to_time: Dict[int, Tuple[float, float]],
    score_motif_labels: Dict[int, Dict[str, object]],
    time_tolerance: float = TIME_TOLERANCE,
) -> bool:
    from bisect import bisect_left

    cache_root = dataset_root / "cache"

    rel_base = f"{work_id}_{perf_id}"  # "Beethoven_Op002No1-01_AS35"
    midi_notes_path = cache_root / f"{rel_base}.midi-notes.tsv"
    if not midi_notes_path.exists():
        print(f"[WARN] Missing MIDI notes: {midi_notes_path}")
        return False

    midi_df = pd.read_csv(midi_notes_path, sep="\t")

    # Build pitch -> sorted list of (t_start_sec, score_idx)
    pitch_map: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for s_idx, (t_start, t_end) in score_to_time.items():
        p = int(score_df.loc[s_idx, "pitch"])
        if p not in pitch_map:
            pitch_map[p] = ([], [])
        pitch_map[p][0].append(float(t_start))
        pitch_map[p][1].append(int(s_idx))

    for p in list(pitch_map.keys()):
        ts, idxs = pitch_map[p]
        order = np.argsort(ts)
        pitch_map[p] = (
            np.asarray(ts, dtype=np.float32)[order],
            np.asarray(idxs, dtype=np.int64)[order],
        )

    n = len(midi_df)
    is_motif = np.zeros(n, dtype=np.int64)
    motif_id = np.array([""] * n, dtype=object)
    motif_class = np.array([""] * n, dtype=object)
    score_idx_arr = np.full(n, -1, dtype=np.int64)

    for j, row in midi_df.iterrows():
        p = int(row["pitch"])
        t = float(row["onset_sec"])
        if p not in pitch_map:
            continue
        ts, idxs = pitch_map[p]
        if ts.size == 0:
            continue
        pos = bisect_left(ts, t)
        cand_idxs = []
        if pos < ts.size:
            cand_idxs.append(pos)
        if pos > 0:
            cand_idxs.append(pos - 1)
        if not cand_idxs:
            continue
        # choose nearest
        best = min(cand_idxs, key=lambda k: abs(float(ts[k]) - t))
        t_best = float(ts[best])
        if abs(t_best - t) > time_tolerance:
            continue
        s_idx = int(idxs[best])
        score_idx_arr[j] = s_idx
        info = score_motif_labels.get(s_idx)
        if info is not None:
            is_motif[j] = int(info["is_motif"])
            motif_id[j] = str(info["motif_id"])
            motif_class[j] = str(info["motif_class"])

    out_df = midi_df.copy()
    out_df["is_motif"] = is_motif
    out_df["motif_id"] = motif_id
    out_df["motif_class"] = motif_class
    out_df["score_idx"] = score_idx_arr

    out_df.to_csv(midi_notes_path, sep="\t", index=False)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bpsd_root",
        type=str,
        default="dataset/Beethoven_Piano_Sonata_Dataset_v2",
        help="Root of Beethoven_Piano_Sonata_Dataset_v2",
    )
    ap.add_argument(
        "--bpsd_v2_root",
        type=str,
        default="dataset/BPSD_v2",
        help="Root of BPSD_v2 (where matches/occurrences live, and cache/ for MIDI)",
    )
    ap.add_argument(
        "--perf_ids",
        type=str,
        default=",".join(PERF_IDS),
        help="Comma-separated performance IDs to process (default AS35,FG58,FJ62,WK64)",
    )
    ap.add_argument(
        "--time_tolerance",
        type=float,
        default=TIME_TOLERANCE,
        help="Maximum |t_midi - t_score| in seconds to accept a match.",
    )
    args = ap.parse_args()

    bpsd_root = Path(args.bpsd_root)
    dataset_root = Path(args.bpsd_v2_root)
    matches_root = dataset_root / "matches"
    occ_root = dataset_root / "occurrences"

    perf_ids = [p.strip() for p in args.perf_ids.split(",") if p.strip()]
    time_tol = float(args.time_tolerance)

    match_files = sorted(matches_root.glob("*.csv"))
    if not match_files:
        raise RuntimeError(f"No matches/*.csv found in {matches_root}")

    n_written = 0
    for mf in tqdm(match_files, desc="Processing match files"):
        work_id = mf.stem
        score_motif_labels = load_score_motif_labels(work_id, matches_root, occ_root)

        for perf_id in perf_ids:
            score_df, score_to_time = build_score_time_map(
                work_id=work_id,
                perf_id=perf_id,
                bpsd_root=bpsd_root,
            )
            ok = build_midi_motif_for_perf(
                work_id=work_id,
                perf_id=perf_id,
                dataset_root=dataset_root,
                score_df=score_df,
                score_to_time=score_to_time,
                score_motif_labels=score_motif_labels,
                time_tolerance=time_tol,
            )
            if ok:
                n_written += 1

    print(f"Done. Wrote motif labels for {n_written} performance files.")


if __name__ == "__main__":
    main()
