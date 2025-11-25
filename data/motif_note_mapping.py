from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
# 1. Utilities
# ============================================================


def _parse_ts_string(ts: str) -> Tuple[int, int]:
    """
    Parse time signature string like '2/2' -> (2, 2).
    """
    num, den = ts.split("/")
    return int(num), int(den)


# ============================================================
# 2. Load BPS-motif motif notes + compute μ_BPS per note
# ============================================================


def load_bps_motif_notes_for_piece(
    motif_root: Path,
    label_root: Path,
    piece_id: str,
    work_id: str,
) -> pd.DataFrame:
    """
    Load motif notes for a given piece (movement) from the BPS-motif dataset
    and compute a BPS-side μ coordinate per note that is consistent with BPSD.

    Assumed structure:

    - motif_root / "<piece_short>"/ "<TYPE-idx>.csv"
        e.g. motif_root / "01" / "A-1.csv"
      columns (no header):
        onset, midi_number, morphetic_number, duration, staff_number, measure

    - label_root / "<piece_id>.csv"
        e.g. label_root / "01-1.csv"
      columns:
        start,end,type,measure,start_beat,duration,track,TS,measure_score,start_midi,end_midi

    piece_id: "01-1" etc.
    work_id:  "Op002No1-01" etc.

    Returns
    -------
    DataFrame with columns:
        piece_id, work_id, occurrence_id, motif_class,
        onset, duration, midi_number, staff_number, measure,
        mu_bps
    """
    piece_short = piece_id.split("-")[0]  # "01" from "01-1"

    label_path = label_root / f"{piece_id}.csv"
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    label_df = pd.read_csv(label_path)

    # Track counters per motif type to map rows -> A-1, A-2, B-1, ...
    type_counter: Dict[str, int] = defaultdict(int)

    rows = []

    for _, lab in label_df.iterrows():
        mot_type = str(lab["type"]).strip()
        if mot_type == "" or mot_type.lower() == "nan":
            # Non-motif row or empty – skip
            continue

        # Occurrence name like "A-1", "B-2", etc.
        type_counter[mot_type] += 1
        occ_idx = type_counter[mot_type]
        occ_name = f"{mot_type.upper()}-{occ_idx}"

        # Corresponding motif_notes file
        motif_file = motif_root / piece_short / f"{occ_name}.csv"
        if not motif_file.exists():
            raise FileNotFoundError(
                f"Motif notes file not found for occurrence {occ_name}: {motif_file}"
            )

        # Motif notes: onset, midi, morphetic, duration, staff, measure (no header)
        notes_df = pd.read_csv(
            motif_file,
            header=None,
            names=[
                "onset",
                "midi_number",
                "morphetic_number",
                "duration",
                "staff_number",
                "measure",
            ],
        )

        # Occurrence-level metadata from label
        start_q = float(lab["start"])  # start time in crotchet beats
        measure0 = int(lab["measure"])  # measure index
        start_beat = float(
            lab["start_beat"]
        )  # beat position within bar, in crotchet beats
        ts_str = str(lab["TS"]).strip()  # e.g. "2/2"
        if ts_str == "" or ts_str.lower() == "nan":
            raise ValueError(
                f"Missing TS for motif occurrence {occ_name} in {label_path}"
            )
        a, b = _parse_ts_string(ts_str)
        # B_q = number of crotchet beats per bar in this TS
        B_q = a * (4.0 / b)

        # Map occurrence start to μ in [measure, measure+1)
        m_prime = measure0 if measure0 >= 0 else 0
        occ_start_mu = m_prime + (start_beat / B_q)

        # Now for each note: μ_note = occ_start_mu + (onset - start) / B_q
        for _, n in notes_df.iterrows():
            onset_q = float(n["onset"])
            dur_q = float(n["duration"])
            midi = int(n["midi_number"])
            staff = int(n["staff_number"])
            note_measure = int(n["measure"])
            delta_q = onset_q - start_q
            mu_note = occ_start_mu + (delta_q / B_q)

            rows.append(
                {
                    "piece_id": piece_id,
                    "work_id": work_id,
                    "occurrence_id": occ_name,
                    "motif_class": mot_type,
                    "onset": onset_q,
                    "duration": dur_q,
                    "midi_number": midi,
                    "staff_number": staff,
                    "measure": note_measure,
                    "mu_bps": mu_note,
                }
            )

    if not rows:
        raise RuntimeError(f"No motif notes found for piece {piece_id}")

    return pd.DataFrame(rows)


# ============================================================
# 3. Load BPSD score notes (ann_score_note)
# ============================================================


def load_bpsd_score_notes(
    bpsd_root: Path,
    work_id: str,
) -> pd.DataFrame:
    """
    Load BPSD score notes from ann_score_note:

        bpsd_root / "2_Annotations" / "ann_score_note" / f"{work_id}.csv"

    Example:
        start_meas;end_meas;duration_quarterLength;pitch;pitchName;timeSig;articulation;grace

    Returns
    -------
    DataFrame with:
        work_id, note_id, mu, pitch
    """
    path = bpsd_root / "2_Annotations" / "ann_score_note" / f"{work_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"BPSD ann_score_note not found: {path}")

    df = pd.read_csv(path, sep=";")

    # Create simple note ids n00001, n00002, ...
    note_ids = [f"n{idx:05d}" for idx in range(len(df))]

    out = pd.DataFrame(
        {
            "work_id": work_id,
            "note_id": note_ids,
            "mu": df["start_meas"].astype(float),
            "pitch": df["pitch"].astype(int),
        }
    )
    # No staff/voice info in this file; we leave them out.
    return out


# ============================================================
# 4. Matching logic: BPS motif notes -> BPSD notes
# ============================================================


@dataclass
class Candidate:
    mu: float
    note_id: str


def _build_pitch_mu_index(
    bpsd_notes: pd.DataFrame,
    mu_col: str = "mu",
    pitch_col: str = "pitch",
) -> Dict[int, Dict[str, List]]:
    """
    Build index[pitch] with sorted 'mu' list for fast window search.
    """
    index: Dict[int, Dict[str, List]] = {}
    grouped = bpsd_notes.groupby(pitch_col)
    for pitch, g in grouped:
        g_sorted = g.sort_values(mu_col)
        mu_list = g_sorted[mu_col].astype(float).to_list()
        note_list: List[Candidate] = []
        for _, row in g_sorted.iterrows():
            note_list.append(
                Candidate(
                    mu=float(row[mu_col]),
                    note_id=str(row["note_id"]),
                )
            )
        index[int(pitch)] = {"mu": mu_list, "notes": note_list}
    return index


def _search_candidates(
    pitch_index: Dict[int, Dict[str, List]],
    pitch: int,
    mu: float,
    mu_tolerance: float,
) -> List[Candidate]:
    """
    Return all BPSD notes with given pitch and |mu_bpsd - mu| <= mu_tolerance.
    """
    bucket = pitch_index.get(int(pitch))
    if bucket is None:
        return []
    mu_list = bucket["mu"]
    notes = bucket["notes"]
    lo = bisect_left(mu_list, mu - mu_tolerance)
    hi = bisect_right(mu_list, mu + mu_tolerance)
    return notes[lo:hi]


def _choose_best_candidate(
    candidates: List[Candidate],
    mu_bps: float,
) -> Tuple[Optional[Candidate], str, float]:
    """
    Choose best candidate among BPSD notes with same pitch.

    Returns (candidate or None, match_status, mu_diff).
    """
    if not candidates:
        return None, "NO_MATCH", np.nan
    if len(candidates) == 1:
        c = candidates[0]
        return c, "OK", float(c.mu - mu_bps)

    diffs = np.array([abs(c.mu - mu_bps) for c in candidates], dtype=float)
    min_diff = float(diffs.min())
    best_idxs = np.where(diffs == min_diff)[0]

    if len(best_idxs) == 1:
        c = candidates[int(best_idxs[0])]
        return c, "OK", float(c.mu - mu_bps)

    # Several candidates at the same distance – mark ambiguous but choose first.
    c = candidates[int(best_idxs[0])]
    return c, "AMBIGUOUS", float(c.mu - mu_bps)


def match_bps_motif_notes_to_bpsd(
    bps_motif_notes: pd.DataFrame,
    bpsd_notes: pd.DataFrame,
    mu_tolerance: float = 1e-3,
) -> pd.DataFrame:
    """
    Core mapping: each BPS motif note -> one BPSD score note (if possible).

    Inputs
    ------
    bps_motif_notes: DataFrame from load_bps_motif_notes_for_piece().
        Required columns:
          piece_id, work_id, occurrence_id, motif_class,
          mu_bps, midi_number

    bpsd_notes: DataFrame from load_bpsd_score_notes().
        Required columns:
          work_id, note_id, mu, pitch

    mu_tolerance:
        Allowed |mu_bpsd - mu_bps| for a candidate match, in bars.

    Returns
    -------
    matches_df: one row per BPS motif note, with mapping and QC info:
        piece_id, work_id, occurrence_id, motif_class,
        bps_mu, bps_pitch,
        bpsd_note_id, bpsd_mu, bpsd_pitch,
        mu_diff, match_status
    """
    for col in [
        "piece_id",
        "work_id",
        "occurrence_id",
        "motif_class",
        "mu_bps",
        "midi_number",
    ]:
        if col not in bps_motif_notes.columns:
            raise ValueError(f"bps_motif_notes missing column '{col}'")

    for col in ["work_id", "note_id", "mu", "pitch"]:
        if col not in bpsd_notes.columns:
            raise ValueError(f"bpsd_notes missing column '{col}'")

    pitch_index = _build_pitch_mu_index(bpsd_notes)

    out_rows = []

    for _, row in bps_motif_notes.iterrows():
        piece_id = row["piece_id"]
        work_id = row["work_id"]
        pitch = int(row["midi_number"])
        mu_bps = float(row["mu_bps"])

        cand = _search_candidates(pitch_index, pitch, mu_bps, mu_tolerance)
        best, status, mu_diff = _choose_best_candidate(cand, mu_bps)

        if best is None:
            out_rows.append(
                {
                    "piece_id": piece_id,
                    "work_id": work_id,
                    "occurrence_id": row["occurrence_id"],
                    "motif_class": row["motif_class"],
                    "bps_mu": mu_bps,
                    "bps_pitch": pitch,
                    "bpsd_note_id": None,
                    "bpsd_mu": np.nan,
                    "bpsd_pitch": np.nan,
                    "mu_diff": mu_diff,
                    "match_status": status,
                }
            )
        else:
            out_rows.append(
                {
                    "piece_id": piece_id,
                    "work_id": work_id,
                    "occurrence_id": row["occurrence_id"],
                    "motif_class": row["motif_class"],
                    "bps_mu": mu_bps,
                    "bps_pitch": pitch,
                    "bpsd_note_id": best.note_id,
                    "bpsd_mu": best.mu,
                    "bpsd_pitch": pitch,  # same pitch by construction
                    "mu_diff": mu_diff,
                    "match_status": status,
                }
            )

    return pd.DataFrame(out_rows)


# ============================================================
# 5. Aggregate to motif occurrences + QC helpers
# ============================================================


def aggregate_occurrences_from_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-occurrence summary from note-level matches.

    Output columns:
      piece_id, work_id, occurrence_id, motif_class,
      n_bps_notes, n_matched_notes, missing_notes, missing_ratio,
      mu_start_bpsd, mu_end_bpsd, mu_span_bpsd,
      mu_start_bps,  mu_end_bps,  mu_span_bps,
      median_mu_diff
    """
    grouped = matches.groupby(["piece_id", "work_id", "occurrence_id"])
    rows = []

    for (piece_id, work_id, occ_id), g in grouped:
        motif_class = g["motif_class"].iloc[0]

        n_bps_notes = len(g)
        matched_mask = g["match_status"] == "OK"
        n_matched = int(matched_mask.sum())
        missing_notes = n_bps_notes - n_matched
        missing_ratio = (
            missing_notes / float(n_bps_notes) if n_bps_notes > 0 else np.nan
        )

        # BPSD μ range over matched
        if n_matched > 0:
            mu_bpsd_vals = g.loc[matched_mask, "bpsd_mu"].astype(float)
            mu_start_bpsd = float(mu_bpsd_vals.min())
            mu_end_bpsd = float(mu_bpsd_vals.max())
            mu_span_bpsd = mu_end_bpsd - mu_start_bpsd
        else:
            mu_start_bpsd = np.nan
            mu_end_bpsd = np.nan
            mu_span_bpsd = np.nan

        # BPS μ range over original motif notes
        mu_bps_vals = g["bps_mu"].astype(float)
        mu_start_bps = float(mu_bps_vals.min())
        mu_end_bps = float(mu_bps_vals.max())
        mu_span_bps = mu_end_bps - mu_start_bps

        # Per-note μ diff over matched
        if n_matched > 0:
            mu_diff_vals = g.loc[matched_mask, "mu_diff"].astype(float)
            median_mu_diff = float(mu_diff_vals.median())
        else:
            median_mu_diff = np.nan

        rows.append(
            {
                "piece_id": piece_id,
                "work_id": work_id,
                "occurrence_id": occ_id,
                "motif_class": motif_class,
                "n_bps_notes": n_bps_notes,
                "n_matched_notes": n_matched,
                "missing_notes": missing_notes,
                "missing_ratio": missing_ratio,
                "mu_start_bpsd": mu_start_bpsd,
                "mu_end_bpsd": mu_end_bpsd,
                "mu_span_bpsd": mu_span_bpsd,
                "mu_start_bps": mu_start_bps,
                "mu_end_bps": mu_end_bps,
                "mu_span_bps": mu_span_bps,
                "median_mu_diff": median_mu_diff,
            }
        )

    return pd.DataFrame(rows)


def qc_summary(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Quick per-piece QC summary.
    """
    grouped = matches.groupby(["piece_id", "work_id"])
    rows = []
    for (piece_id, work_id), g in grouped:
        n_total = len(g)
        n_ok = int((g["match_status"] == "OK").sum())
        n_no = int((g["match_status"] == "NO_MATCH").sum())
        n_amb = int((g["match_status"] == "AMBIGUOUS").sum())
        mu_diff_ok = g.loc[g["match_status"] == "OK", "mu_diff"].astype(float)
        rows.append(
            {
                "piece_id": piece_id,
                "work_id": work_id,
                "n_notes": n_total,
                "n_ok": n_ok,
                "n_no_match": n_no,
                "n_ambiguous": n_amb,
                "ok_ratio": n_ok / n_total if n_total > 0 else np.nan,
                "mu_diff_median": (
                    float(mu_diff_ok.median()) if len(mu_diff_ok) > 0 else np.nan
                ),
                "mu_diff_p90": (
                    float(mu_diff_ok.quantile(0.9)) if len(mu_diff_ok) > 0 else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# 6. High-level driver
# ============================================================


def run_mapping_for_piece(
    piece_id: str,
    work_id: str,
    bps_motif_root: Path,
    bps_label_root: Path,
    bpsd_root: Path,
    mu_tolerance: float = 1e-3,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience wrapper for a single movement.

    piece_id: BPS id, e.g. "01-1"
    work_id:  BPSD work id, e.g. "Op002No1-01" for Op.2 No.1, 1st movement

    Returns
    -------
    matches_df: note-level mapping table (with piece_id, work_id)
    occ_df:     occurrence-level table (with piece_id, work_id)
    """
    bps_motif_notes = load_bps_motif_notes_for_piece(
        motif_root=bps_motif_root,
        label_root=bps_label_root,
        piece_id=piece_id,
        work_id=work_id,
    )
    bpsd_notes = load_bpsd_score_notes(
        bpsd_root=bpsd_root,
        work_id=work_id,
    )
    matches_df = match_bps_motif_notes_to_bpsd(
        bps_motif_notes=bps_motif_notes,
        bpsd_notes=bpsd_notes,
        mu_tolerance=mu_tolerance,
    )
    occ_df = aggregate_occurrences_from_matches(matches_df)
    return matches_df, occ_df


# ============================================================
# 7. Mapping
# ============================================================


def build_bps_to_bpsd_mapping(
    bps_label_root: Path,
    bpsd_root: Path,
    require_first_movement_suffix: bool = True,
) -> Dict[str, str]:
    """
    Automatically build mapping: BPS piece_id -> BPSD work_id.

    BPS:  piece_ids from csv_label/*.csv, e.g. "01-1"
    BPSD: work_ids from 2_Annotations/ann_score_note/Beethoven_*.csv,
          filtered to first movements ("*-01") by default.

    Assumes:
      - Both lists refer to the same 32 sonatas in the same alphanumerical order.
    """

    # 1) BPS piece_ids from csv_label/*.csv
    piece_ids = sorted(p.stem for p in bps_label_root.glob("*.csv"))

    if not piece_ids:
        raise RuntimeError(f"No BPS label files found in {bps_label_root}")

    # 2) BPSD work_ids from ann_score_note
    ann_score_root = bpsd_root / "2_Annotations" / "ann_score_note"
    work_ids = []
    for f in ann_score_root.glob("Beethoven_*.csv"):
        wid = f.stem  # e.g. "Beethoven_Op002No1-01"
        if not wid.startswith("Beethoven_"):
            continue
        if require_first_movement_suffix and not wid.endswith("-01"):
            continue
        work_ids.append(wid)

    work_ids = sorted(work_ids)

    if not work_ids:
        raise RuntimeError(f"No BPSD work_ids found in {ann_score_root}")

    # 3) Length check
    if len(piece_ids) != len(work_ids):
        raise RuntimeError(
            f"Length mismatch: {len(piece_ids)} BPS piece_ids vs "
            f"{len(work_ids)} BPSD work_ids.\n"
            f"piece_ids[:5]={piece_ids[:5]}\nwork_ids[:5]={work_ids[:5]}"
        )

    # 4) Zip together
    mapping = dict(zip(piece_ids, work_ids))

    # 5) Optional sanity check
    example_piece = "01-1"
    if example_piece in mapping:
        expected = "Beethoven_Op002No1-01"
        if mapping[example_piece] != expected:
            raise RuntimeError(
                f"Sanity check failed: expected {example_piece} -> {expected}, "
                f"got {mapping[example_piece]}"
            )

    return mapping


# ============================================================
# 8. Unmatched-nearest-μ analysis
# ============================================================


def analyze_unmatched_nearest_mu(
    piece_id: str,
    work_id: str,
    bpsd_root: Path,
    matches_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    For all BPS motif notes with match_status == 'NO_MATCH' in `matches_df`,
    find the nearest BPSD note (same pitch) in μ (no tolerance),
    and record the distance.

    Uses matches_df (which already has bps_mu / bps_pitch), and bpsd_root.

    Returns a DataFrame with:
        piece_id, work_id, occurrence_id, bps_mu, bps_pitch,
        nearest_mu_diff, nearest_mu_bpsd, has_candidate
    """
    # Load BPSD notes and build index
    bpsd_notes = load_bpsd_score_notes(
        bpsd_root=bpsd_root,
        work_id=work_id,
    )
    index = _build_pitch_mu_index(bpsd_notes)

    unmatched = matches_df[matches_df["match_status"] == "NO_MATCH"].copy()

    rows = []
    for _, r in unmatched.iterrows():
        pitch = int(r["bps_pitch"])
        mu_bps = float(r["bps_mu"])

        bucket = index.get(pitch)
        if bucket is None or len(bucket["mu"]) == 0:
            rows.append(
                {
                    "piece_id": piece_id,
                    "work_id": work_id,
                    "occurrence_id": r["occurrence_id"],
                    "bps_mu": mu_bps,
                    "bps_pitch": pitch,
                    "nearest_mu_diff": np.nan,
                    "nearest_mu_bpsd": np.nan,
                    "has_candidate": False,
                }
            )
            continue

        mu_list = np.array(bucket["mu"], dtype=float)
        diffs = np.abs(mu_list - mu_bps)
        idx = int(diffs.argmin())
        nearest_mu = float(mu_list[idx])
        nearest_mu_diff = float(nearest_mu - mu_bps)

        rows.append(
            {
                "piece_id": piece_id,
                "work_id": work_id,
                "occurrence_id": r["occurrence_id"],
                "bps_mu": mu_bps,
                "bps_pitch": pitch,
                "nearest_mu_diff": nearest_mu_diff,
                "nearest_mu_bpsd": nearest_mu,
                "has_candidate": True,
            }
        )

    return pd.DataFrame(rows)


def summarize_nearest_mu_for_unmatched(
    piece_id: str,
    work_id: str,
    bpsd_root: Path,
    matches_df: pd.DataFrame,
) -> dict:
    ua = analyze_unmatched_nearest_mu(
        piece_id=piece_id,
        work_id=work_id,
        bpsd_root=bpsd_root,
        matches_df=matches_df,
    )
    if len(ua) == 0:
        return {
            "piece_id": piece_id,
            "work_id": work_id,
            "n_unmatched": 0,
            "nearest_mu_abs_median": 0.0,
            "nearest_mu_abs_p90": 0.0,
        }
    diffs = ua["nearest_mu_diff"].abs()
    return {
        "piece_id": piece_id,
        "work_id": work_id,
        "n_unmatched": len(ua),
        "nearest_mu_abs_median": float(diffs.median()),
        "nearest_mu_abs_p90": float(diffs.quantile(0.9)),
    }


# ============================================================
# 9. Script entry
# ============================================================


if __name__ == "__main__":

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    BPS_ROOT = Path("dataset/Beethoven_motif")
    BPS_MOTIF_ROOT = BPS_ROOT / "motif_notes"
    BPS_LABEL_ROOT = BPS_ROOT / "csv_label"

    BPSD_ROOT = Path("dataset/Beethoven_Piano_Sonata_Dataset_v2")
    BPSD_NEW_ROOT = Path("dataset/BPSD_v2")

    BPSD_NEW_ROOT.mkdir(parents=True, exist_ok=True)
    (BPSD_NEW_ROOT / "matches").mkdir(exist_ok=True)
    (BPSD_NEW_ROOT / "occurrences").mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # Piece-specific tolerance + structural blacklist
    # ------------------------------------------------------------------
    DEFAULT_TOL = 1e-3
    TOLERANCE_OVERRIDES = {
        "02-1": 0.005,
        "10-1": 0.005,
        "15-1": 0.005,
        "18-1": 0.005,
        "22-1": 0.005,
        "27-1": 0.005,
        "32-1": 0.005,
    }

    STRUCTURAL_BAD = {
        "06-1",
        "31-1",
        "29-1",
        "01-1",
        "04-1",
        "28-1",
        "11-1",
        "09-1",
        "12-1",
        "24-1",
        "03-1",
        "07-1",
        "26-1",
        "17-1",
    }

    # ------------------------------------------------------------------
    # Build mapping: piece_id -> work_id
    # ------------------------------------------------------------------
    mapping = build_bps_to_bpsd_mapping(BPS_LABEL_ROOT, BPSD_ROOT)

    all_match_qc = []
    all_occ_qc = []
    nearest_qc_rows = []

    # ------------------------------------------------------------------
    # Main loop: run mapping per piece, save outputs, collect QC
    # ------------------------------------------------------------------
    for piece_id, work_id in mapping.items():
        mu_tol = TOLERANCE_OVERRIDES.get(piece_id, DEFAULT_TOL)

        matches_df, occ_df = run_mapping_for_piece(
            piece_id=piece_id,
            work_id=work_id,
            bps_motif_root=BPS_MOTIF_ROOT,
            bps_label_root=BPS_LABEL_ROOT,
            bpsd_root=BPSD_ROOT,
            mu_tolerance=mu_tol,
        )

        # Save raw matches and occurrence summaries
        matches_df.to_csv(
            BPSD_NEW_ROOT / "matches" / f"{work_id}.csv",
            index=False,
        )
        occ_df.to_csv(
            BPSD_NEW_ROOT / "occurrences" / f"{work_id}.csv",
            index=False,
        )

        # Per-piece QC from matches
        all_match_qc.append(qc_summary(matches_df))

        # Per-occurrence QC
        all_occ_qc.append(occ_df)

        # Nearest-μ QC for unmatched notes
        nearest_qc_rows.append(
            summarize_nearest_mu_for_unmatched(
                piece_id=piece_id,
                work_id=work_id,
                bpsd_root=BPSD_ROOT,
                matches_df=matches_df,
            )
        )

    # ------------------------------------------------------------------
    # Aggregate QC + save
    # ------------------------------------------------------------------
    match_qc_df = pd.concat(all_match_qc, ignore_index=True)
    occ_qc_df = pd.concat(all_occ_qc, ignore_index=True)
    nearest_qc_df = pd.DataFrame(nearest_qc_rows)

    match_qc_df.to_csv(BPSD_NEW_ROOT / "qc_notes_per_piece.csv", index=False)
    occ_qc_df.to_csv(BPSD_NEW_ROOT / "qc_occurrences_detailed.csv", index=False)
    nearest_qc_df.to_csv(BPSD_NEW_ROOT / "qc_nearest_mu_unmatched.csv", index=False)

    # ------------------------------------------------------------------
    # Print concise diagnostics
    # ------------------------------------------------------------------
    print("=== Global note-level QC ===")
    print(match_qc_df)

    bad_match = match_qc_df[
        (match_qc_df["ok_ratio"] < 0.99) | (match_qc_df["mu_diff_p90"].abs() > 1e-4)
    ]

    print("\n=== Pieces with suspicious note-level matches ===")
    print(bad_match)

    print("\n=== Occurrence-level QC (top bad ones) ===")
    print(
        occ_qc_df.sort_values("missing_ratio", ascending=False).head(20)[
            [
                "piece_id",
                "work_id",
                "occurrence_id",
                "motif_class",
                "missing_ratio",
                "n_bps_notes",
                "n_matched_notes",
            ]
        ]
    )

    print("\n=== Nearest-μ QC per piece (sorted by median abs diff) ===")
    print(nearest_qc_df.sort_values("nearest_mu_abs_median", ascending=False))

    print("\n=== Structural-bad pieces (for motif use) ===")
    print(sorted(STRUCTURAL_BAD))
