import os, json, argparse
import numpy as np
import pretty_midi
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from .SIA import find_motives

# Global toggle set after arg parsing
FAST_IO = True  # default: prioritize speed over extra fsyncs


# -------- atomic I/O helpers (fast by default, durable if --no-fast_io) --------
def _fsync_path(path: str):
    if not FAST_IO:
        try:
            d = os.path.dirname(path) or "."
            os.makedirs(d, exist_ok=True)
            dirfd = os.open(d, os.O_RDONLY)
            try:
                os.fsync(dirfd)
            finally:
                os.close(dirfd)
        except Exception:
            pass


def _atomic_write_bytes(data: bytes, path: str):
    tmp = path + ".tmp"
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    with open(tmp, "wb") as f:
        f.write(data)
        if not FAST_IO:
            try:
                f.flush()
                os.fsync(f.fileno())
            except Exception:
                pass
    os.replace(tmp, path)
    _fsync_path(path)


def _np_save_atomic(path, arr=None, compressed=False, **kw):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    if compressed:
        with open(tmp, "wb") as f:
            if kw:
                np.savez_compressed(f, **kw)
            else:
                np.savez_compressed(f, arr=arr)
            if not FAST_IO:
                try:
                    f.flush()
                    os.fsync(f.fileno())
                except Exception:
                    pass
    else:
        with open(tmp, "wb") as f:
            np.save(f, arr)
            if not FAST_IO:
                try:
                    f.flush()
                    os.fsync(f.fileno())
                except Exception:
                    pass
    os.replace(tmp, path)
    _fsync_path(path)


def dump_json_to_file(obj, path):
    try:
        import orjson as _json_fast

        _atomic_write_bytes(_json_fast.dumps(obj), path)
    except Exception:
        import json as _json_fallback

        tmp = path + ".tmp"
        d = os.path.dirname(path) or "."
        os.makedirs(d, exist_ok=True)
        with open(tmp, "w") as f:
            _json_fallback.dump(obj, f, indent=2)
            if not FAST_IO:
                try:
                    f.flush()
                    os.fsync(f.fileno())
                except Exception:
                    pass
        os.replace(tmp, path)
        _fsync_path(path)


# ============================ time/beat utils ============================


def beats_from_time(pm: pretty_midi.PrettyMIDI) -> np.ndarray:
    beats = pm.get_beats()
    if len(beats) < 4:
        beats = pm.get_downbeats()
    if len(beats) < 2:
        T = pm.get_end_time()
        beats = np.linspace(0.0, max(0.5, T), num=max(2, int(T // 0.5) + 1))
    return np.asarray(beats, dtype=np.float32)


def times_to_beats(ts: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(beat_times, ts, side="right") - 1
    idx = np.clip(idx, 0, len(beat_times) - 2)
    t0 = beat_times[idx]
    t1 = beat_times[idx + 1]
    span = np.maximum(t1 - t0, 1e-12)
    frac = (ts - t0) / span
    return (idx + frac).astype(np.float32)


# ============================ note extraction ============================

DTYPE_NOTES = [
    ("onset", "<f4"),
    ("pitch", "<i4"),
    ("duration", "<f4"),
    ("staff", "<i4"),
    ("measure", "<i4"),
]


def _finish_notes_array(onset_b, pitch, dur_b, staff, round_to: float):
    rec = np.core.records.fromarrays(
        [
            onset_b,
            pitch.astype(np.int32),
            dur_b,
            staff.astype(np.int32),
            np.zeros_like(staff, dtype=np.int32),
        ],
        names=[n for n, _ in DTYPE_NOTES],
        formats=[t for _, t in DTYPE_NOTES],
    )
    rec["onset"] = np.round(rec["onset"] / round_to) * round_to
    rec["duration"] = np.round(rec["duration"] / round_to) * round_to
    rec = rec[rec["duration"] > 0]
    if rec.size == 0:
        return None
    _, idx = np.unique(rec[["onset", "pitch"]], return_index=True)
    rec = rec[np.sort(idx)]
    rec = np.sort(rec, order=["onset", "pitch"])
    return rec


def extract_all_notes(
    pm: pretty_midi.PrettyMIDI, beat_times: np.ndarray, round_to: float = 0.01
):
    starts, ends, pitches, staffs = [], [], [], []
    for s, inst in enumerate(pm.instruments):
        if inst.is_drum:
            continue
        if not inst.notes:
            continue
        starts.extend([n.start for n in inst.notes])
        ends.extend([n.end for n in inst.notes])
        pitches.extend([n.pitch for n in inst.notes])
        staffs.extend([s] * len(inst.notes))
    if not starts:
        return None
    starts = np.asarray(starts, dtype=np.float32)
    ends = np.asarray(ends, dtype=np.float32)
    pitches = np.asarray(pitches, dtype=np.int32)
    staffs = np.asarray(staffs, dtype=np.int32)
    onset_b = times_to_beats(starts, beat_times)
    end_b = times_to_beats(ends, beat_times)
    dur_b = np.maximum(1e-4, end_b - onset_b)
    return _finish_notes_array(onset_b, pitches, dur_b, staffs, round_to)


def extract_melody_stream(
    pm: pretty_midi.PrettyMIDI,
    beat_times: np.ndarray,
    onset_tol_s: float = 0.02,
    round_to: float = 0.01,
):
    all_notes = []
    for s, inst in enumerate(pm.instruments):
        if inst.is_drum:
            continue
        for n in inst.notes:
            all_notes.append((s, n))
    if not all_notes:
        return None
    all_notes.sort(key=lambda sp: (sp[1].start, -sp[1].pitch))
    buckets, cur = [], [all_notes[0]]
    for sp in all_notes[1:]:
        if abs(sp[1].start - cur[0][1].start) <= onset_tol_s:
            cur.append(sp)
        else:
            buckets.append(cur)
            cur = [sp]
    buckets.append(cur)
    s_top = np.asarray([b[0][0] for b in buckets], dtype=np.int32)
    starts = np.asarray([b[0][1].start for b in buckets], dtype=np.float32)
    ends = np.asarray([b[0][1].end for b in buckets], dtype=np.float32)
    pitches = np.asarray([b[0][1].pitch for b in buckets], dtype=np.int32)
    onset_b = times_to_beats(starts, beat_times)
    end_b = times_to_beats(ends, beat_times)
    dur_b = np.maximum(1e-4, end_b - onset_b)
    return _finish_notes_array(onset_b, pitches, dur_b, s_top, round_to)


# ============================ CSA driver ============================


def _patterns_to_jsonable(patterns):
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


def _cache_paths(item_dir):
    return (
        os.path.join(item_dir, "notes.npz"),
        os.path.join(item_dir, "beat_grid.npy"),
    )


def _process_one(
    mp,
    out_dir,
    variant,
    n_context,
    adjacentTolerance,
    horizontalTolerance,
    verticalTolerance,
    min_cardinality,
    min_notes,
    onset_tol_s,
    write_notes_csv,
    cache_notes,
):
    stem = os.path.splitext(os.path.basename(mp))[0]
    item_dir = os.path.join(out_dir, stem)
    os.makedirs(item_dir, exist_ok=True)

    notes = None
    notes_npz, beat_npy = _cache_paths(item_dir)
    if cache_notes and os.path.isfile(notes_npz) and os.path.isfile(beat_npy):
        try:
            beat_times = np.load(beat_npy)
            with np.load(notes_npz) as z:
                notes = z["notes"]
        except Exception:
            notes = None

    if notes is None:
        try:
            pm = pretty_midi.PrettyMIDI(mp)
        except Exception as e:
            return {"midi_path": mp, "error": f"PrettyMIDI: {type(e).__name__}: {e}"}
        beat_times = beats_from_time(pm)
        if variant == "all":
            notes = extract_all_notes(pm, beat_times)
        else:
            notes = extract_melody_stream(pm, beat_times, onset_tol_s=onset_tol_s)
        if notes is None or len(notes) < min_notes:
            _np_save_atomic(beat_npy, beat_times.astype(np.float32))
            return {"midi_path": mp, "num_notes": 0, "num_groups": 0}
        _np_save_atomic(beat_npy, beat_times.astype(np.float32))
        if cache_notes:
            _np_save_atomic(notes_npz, None, compressed=True, notes=notes)

    if write_notes_csv:
        try:
            import pandas as pd

            df = pd.DataFrame(
                {
                    "onset": notes["onset"].astype(float),
                    "pitch": notes["pitch"].astype(int),
                    "duration": notes["duration"].astype(float),
                    "staff": notes["staff"].astype(int),
                    "measure": notes["measure"].astype(int),
                }
            )
            df.to_csv(os.path.join(item_dir, "notes.csv"), index=False)
        except Exception:
            pass

    try:
        patterns = find_motives(
            notes,
            horizontalTolerance=horizontalTolerance,
            verticalTolerance=verticalTolerance,
            adjacentTolerance=adjacentTolerance,
            min_notes=min_notes,
            min_cardinality=min_cardinality,
            n_context=n_context,
        )
    except Exception as e:
        return {
            "midi_path": mp,
            "num_notes": int(len(notes)),
            "error": f"CSA: {type(e).__name__}: {e}",
        }

    cleaned = _patterns_to_jsonable(patterns)
    dump_json_to_file(cleaned, os.path.join(item_dir, "motif_groups.json"))

    mnid = np.zeros((len(notes),), dtype=np.int32)
    op2i = {
        (float(o), int(p)): i
        for i, (o, p) in enumerate(zip(notes["onset"], notes["pitch"]))
    }
    for group in cleaned:
        for occ in group:
            for on_b, pi in occ:
                idx = op2i.get((float(on_b), int(pi)))
                if idx is not None:
                    mnid[idx] = 1
    _np_save_atomic(os.path.join(item_dir, "mnid_labels.npy"), mnid)

    return {
        "midi_path": mp,
        "num_notes": int(len(notes)),
        "num_groups": int(len(cleaned)),
    }


def _worker(tup):
    return _process_one(*tup)


def _already_done(out_dir, mp):
    stem = os.path.splitext(os.path.basename(mp))[0]
    d = os.path.join(out_dir, stem)
    mg = os.path.join(d, "motif_groups.json")
    ml = os.path.join(d, "mnid_labels.npy")
    try:
        if not (os.path.getsize(mg) > 2 and os.path.getsize(ml) > 0):
            return False
        with open(mg, "r") as f:
            json.load(f)
        _ = np.load(ml, mmap_mode="r")
        return True
    except Exception:
        return False


def main():
    global FAST_IO

    ap = argparse.ArgumentParser()
    ap.add_argument("--midi_dir", required=True)
    ap.add_argument("--midi_list", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--variant", choices=["all", "melody"], default="all")
    ap.add_argument("--horizontalTolerance", type=float, default=0.0)
    ap.add_argument("--verticalTolerance", type=int, default=3)
    ap.add_argument("--adjacentTolerance", nargs=2, type=float, default=[2, 12])
    ap.add_argument("--min_notes", type=int, default=4)
    ap.add_argument("--min_cardinality", type=float, default=0.8)
    ap.add_argument("--n_context", type=float, default=12.0)
    ap.add_argument("--onset_tol_s", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--write_notes_csv", action="store_true", default=False)
    ap.add_argument("--cache_notes", action="store_true", default=False)
    ap.add_argument("--rerun_all", action="store_true", default=False)
    ap.add_argument(
        "--fast_io",
        dest="fast_io",
        action="store_true",
        default=False,
        help="Skip fsyncs/dirfsyncs for faster local I/O (default: off).",
    )
    ap.add_argument(
        "--chunksize",
        type=int,
        default=32,
        help="Chunksize for imap_unordered to reduce IPC overhead (default: 32).",
    )

    args = ap.parse_args()
    FAST_IO = bool(args.fast_io)

    os.makedirs(args.out_dir, exist_ok=True)

    # read file list and resolve to .midi/.mid
    import pandas as pd

    midi_paths = pd.read_csv(args.midi_list, sep="\t", header=None).iloc[:, 1].tolist()
    midi_paths = [os.path.join(args.midi_dir, p) for p in midi_paths]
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
    if not args.rerun_all:
        pending = []
        for p in midi_paths:
            if _already_done(args.out_dir, p):
                done += 1
            else:
                pending.append(p)
        midi_paths = pending
        print(f"Found {done} already done, {len(midi_paths)} to process.")

    W = args.workers or cpu_count()
    manifest = []

    task_args = [
        (
            mp,
            args.out_dir,
            args.variant,
            args.n_context,
            tuple(args.adjacentTolerance),
            args.horizontalTolerance,
            args.verticalTolerance,
            args.min_cardinality,
            args.min_notes,
            args.onset_tol_s,
            args.write_notes_csv,
            args.cache_notes,
        )
        for mp in midi_paths
    ]

    total_jobs = done + len(task_args)
    initial = done

    if W > 1 and len(task_args) > 0:
        chunksize = max(1, args.chunksize)
        with Pool(W) as pool:  # no maxtasksperchild => less churn
            for row in tqdm(
                pool.imap_unordered(_worker, task_args, chunksize=chunksize),
                total=total_jobs,
                initial=initial,
                desc=f"CSA (workers={W}, chunksize={chunksize})",
            ):
                manifest.append(row)
    else:
        for t in tqdm(task_args, total=total_jobs, initial=initial, desc="CSA"):
            manifest.append(_worker(t))

    # manifest
    try:
        params = {
            "midi_dir": args.midi_dir,
            "midi_list": args.midi_list,
            "out_dir": args.out_dir,
            "variant": args.variant,
            "horizontalTolerance": args.horizontalTolerance,
            "verticalTolerance": args.verticalTolerance,
            "adjacentTolerance": args.adjacentTolerance,
            "min_notes": args.min_notes,
            "min_cardinality": args.min_cardinality,
            "n_context": args.n_context,
            "onset_tol_s": args.onset_tol_s,
            "workers": args.workers,
            "write_notes_csv": bool(args.write_notes_csv),
            "cache_notes": bool(args.cache_notes),
            "fast_io": bool(args.fast_io),
            "chunksize": int(args.chunksize),
        }
        dump_json_to_file(
            {"params": params, "items": manifest},
            os.path.join(args.out_dir, "manifest.json"),
        )
    except Exception:
        with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
            json.dump({"params": params, "items": manifest}, f, indent=2)

    print("Done. Wrote cache to", args.out_dir)


if __name__ == "__main__":
    try:
        import multiprocessing as mp, os

        if os.name == "posix":
            mp.set_start_method("fork")
    except Exception:
        pass
    main()
