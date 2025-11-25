import os
import json
import argparse
from typing import List, Dict, Tuple

import numpy as np
from tqdm import tqdm
from multiprocessing import Pool

from motif_discovery.SIA import find_motives


def _patterns_to_jsonable(patterns):
    """
    Convert patterns = list of groups, where each group is list of occurrences,
    each occurrence is iterable of records with fields onset/pitch.
    Output: list[group][occurrence][[onset, pitch], ...]
    """
    out = []
    for group in patterns:
        new_group = []
        for occ in group:
            if not occ:
                continue
            new_occ = []
            for p in occ:
                try:
                    on, pi = p[0], p[1]
                except Exception:
                    on, pi = p["onset"], p["pitch"]
                new_occ.append([float(on), int(pi)])
            if new_occ and new_occ[0][0] >= 0:
                new_group.append(new_occ)
        if new_group:
            out.append(new_group)
    return out


def run_csa_for_piece(
    notes: np.recarray,
    scores: np.ndarray,
    tau: float,
    horizontalTolerance: float,
    verticalTolerance: int,
    adjacentTolerance: Tuple[float, float],
    min_notes: int,
    min_cardinality: float,
    n_context: float,
):
    """
    Filter notes by tau and run CSA.
    Returns:
        motif_groups_jsonable, stats_dict
    """
    assert notes.shape[0] == scores.shape[0]
    keep = scores >= tau
    notes_kept = notes[keep]

    stats = dict(
        n_notes=int(notes.shape[0]),
        n_kept=int(notes_kept.shape[0]),
        tau=float(tau),
    )

    if notes_kept.shape[0] < max(1, min_notes):
        # no patterns possible
        stats["n_groups"] = 0
        return [], stats

    patterns = find_motives(
        notes_kept,
        horizontalTolerance=horizontalTolerance,
        verticalTolerance=verticalTolerance,
        adjacentTolerance=adjacentTolerance,
        min_notes=min_notes,
        min_cardinality=min_cardinality,
        n_context=n_context,
    )
    patterns_json = _patterns_to_jsonable(patterns)
    stats["n_groups"] = int(len(patterns_json))
    return patterns_json, stats


def _process_one_piece(task):
    """
    Worker function for a single piece.

    task = (
        piece_id,
        export_root,
        out_root,
        tau,
        horizontalTolerance,
        verticalTolerance,
        adjacentTolerance (tuple),
        min_notes,
        min_cardinality,
        n_context,
    )
    """
    (
        piece_id,
        export_root,
        out_root,
        tau,
        horizontalTolerance,
        verticalTolerance,
        adjacentTolerance,
        min_notes,
        min_cardinality,
        n_context,
    ) = task

    in_dir = os.path.join(export_root, piece_id)
    notes_path = os.path.join(in_dir, "notes.npz")
    scores_path = os.path.join(in_dir, "mnid_scores.npy")
    meta_path = os.path.join(in_dir, "meta.json")

    if not (os.path.isfile(notes_path) and os.path.isfile(scores_path)):
        # nothing to do
        return None

    try:
        with np.load(notes_path, allow_pickle=False) as z:
            notes = z["notes"]
        scores = np.load(scores_path)

        meta = {}
        if os.path.isfile(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)

        patterns_json, stats = run_csa_for_piece(
            notes,
            scores,
            tau=tau,
            horizontalTolerance=horizontalTolerance,
            verticalTolerance=verticalTolerance,
            adjacentTolerance=adjacentTolerance,
            min_notes=min_notes,
            min_cardinality=min_cardinality,
            n_context=n_context,
        )

        piece_out_dir = os.path.join(out_root, piece_id)
        os.makedirs(piece_out_dir, exist_ok=True)

        # motif_groups.json
        out_json_path = os.path.join(piece_out_dir, "motif_groups.json")
        with open(out_json_path, "w") as f:
            json.dump(patterns_json, f, indent=2)

        row = dict(
            piece_id=piece_id,
            export_dir=in_dir,
            out_dir=piece_out_dir,
            tau=float(tau),
            n_notes=stats.get("n_notes", 0),
            n_kept=stats.get("n_kept", 0),
            n_groups=stats.get("n_groups", 0),
        )
        row.update(
            {
                f"meta_{k}": v
                for k, v in meta.items()
                if isinstance(v, (int, float, str))
            }
        )
        return row

    except Exception as e:
        # propagate as a manifest row with error info instead of crashing
        return dict(
            piece_id=piece_id,
            export_dir=in_dir,
            out_dir="",
            tau=float(tau),
            n_notes=0,
            n_kept=0,
            n_groups=0,
            error=str(e),
        )


def _piece_already_done(out_root: str, piece_id: str) -> bool:
    """
    Consider a piece "done" if out_root/piece_id/motif_groups.json exists
    and is valid JSON (non-empty).
    """
    path = os.path.join(out_root, piece_id, "motif_groups.json")
    if not os.path.isfile(path):
        return False
    try:
        if os.path.getsize(path) <= 2:
            return False
        with open(path, "r") as f:
            obj = json.load(f)
        # basic sanity: must be a list
        return isinstance(obj, list)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export_root", required=True, help="MNID export root dir")
    ap.add_argument("--out_dir", required=True, help="Output dir for CSA results")
    ap.add_argument(
        "--tau", type=float, default=0.0, help="MNID threshold on note prob"
    )

    ap.add_argument("--horizontalTolerance", type=float, default=0.0)
    ap.add_argument("--verticalTolerance", type=int, default=1)
    ap.add_argument(
        "--adjacentTolerance",
        nargs=2,
        type=float,
        default=[2.0, 12.0],
        help="(max_ioi, max_interval)",
    )
    ap.add_argument("--min_notes", type=int, default=4)
    ap.add_argument("--min_cardinality", type=float, default=0.5)
    ap.add_argument("--n_context", type=float, default=12.0)

    ap.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (1 = no multiprocessing)",
    )
    ap.add_argument(
        "--rerun_all",
        action="store_true",
        default=False,
        help="If set, recompute all pieces even if motif_groups.json already exists",
    )

    args = ap.parse_args()

    export_root = os.path.abspath(args.export_root)
    out_root = os.path.abspath(args.out_dir)
    os.makedirs(out_root, exist_ok=True)

    tau = float(args.tau)
    adj_tol = (float(args.adjacentTolerance[0]), float(args.adjacentTolerance[1]))

    piece_dirs = sorted(
        d
        for d in os.listdir(export_root)
        if os.path.isdir(os.path.join(export_root, d))
    )

    if not piece_dirs:
        print("No piece directories found in export_root.")
        return

    # --- skip already done pieces unless rerun_all ---
    if not args.rerun_all:
        pending = []
        skipped = 0
        for pid in piece_dirs:
            if _piece_already_done(out_root, pid):
                skipped += 1
            else:
                pending.append(pid)
        piece_dirs = pending
        print(f"Found {skipped} already done, {len(piece_dirs)} to process.")
    else:
        print(f"rerun_all=True, processing all {len(piece_dirs)} pieces.")

    if not piece_dirs:
        print("Nothing to do (all pieces already done).")
        return

    # Build tasks for workers
    tasks = [
        (
            piece_id,
            export_root,
            out_root,
            tau,
            args.horizontalTolerance,
            args.verticalTolerance,
            adj_tol,
            args.min_notes,
            args.min_cardinality,
            args.n_context,
        )
        for piece_id in piece_dirs
    ]

    manifest: List[Dict] = []

    num_workers = max(1, int(args.num_workers))

    if num_workers == 1:
        # original sequential behavior
        for task in tqdm(tasks, desc="CSA over MNID-filtered notes (1 worker)"):
            row = _process_one_piece(task)
            if row is not None:
                manifest.append(row)
    else:
        # multiprocessing across pieces
        print(f"Running with {num_workers} workers over {len(tasks)} pieces.")
        with Pool(processes=num_workers) as pool:
            for row in tqdm(
                pool.imap_unordered(_process_one_piece, tasks),
                total=len(tasks),
                desc=f"CSA over MNID-filtered notes ({num_workers} workers)",
            ):
                if row is not None:
                    manifest.append(row)

    # global manifest
    manifest_path = os.path.join(out_root, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(dict(items=manifest), f, indent=2)

    print(f"Done. pieces={len(manifest)}  tau={tau}  " f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
