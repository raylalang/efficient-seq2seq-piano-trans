# data/motif_intervals.py
# -*- coding: utf-8 -*-
import os, re
import numpy as np

# Expected filename: DATASET_ROOT/motif_intervals/Beethoven_<work>_<perf>.tsv
# Expected columns (tab sep; header allowed/ignored):
# work_id  performance_id  motif_id  mu_start  mu_end  t_start  t_end  quality_flag

_NAME_RE = re.compile(r"Beethoven_(.+)_(AS35|FG58|FJ62|WK64)\.tsv$", re.IGNORECASE)


def _load_intervals_file(path):
    starts, ends = [], []
    with open(path, "r") as f:
        for line in f:
            if not line.strip() or line.lower().startswith("work_id"):
                continue
            parts = line.strip().split("\t")
            # be permissive: last two numeric columns must be t_start, t_end (seconds)
            try:
                t_start = (
                    float(parts[-3])
                    if parts[-3].replace(".", "", 1).isdigit()
                    else float(parts[-2])
                )
            except Exception:
                t_start = float(parts[-2])
            t_end = float(parts[-1])
            starts.append(t_start)
            ends.append(t_end)
    if not starts:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.stack(
        [np.array(starts, dtype=np.float32), np.array(ends, dtype=np.float32)], axis=-1
    )
    # normalize to non-decreasing and valid [s,e)
    arr[:, 0], arr[:, 1] = np.minimum(arr[:, 0], arr[:, 1]), np.maximum(
        arr[:, 0], arr[:, 1]
    )
    arr = arr[np.argsort(arr[:, 0])]
    return _merge_overlaps(arr)


def _merge_overlaps(arr):
    if len(arr) == 0:
        return arr
    out = [arr[0].tolist()]
    for s, e in arr[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], float(e))
        else:
            out.append([float(s), float(e)])
    return np.array(out, dtype=np.float32)


class MotifIntervalDB:
    """
    Lightweight cache: relkey -> Nx2 array of [t_start, t_end] in seconds.
    """

    def __init__(self, dataset_root):
        self.root = dataset_root
        self.dir = os.path.join(dataset_root, "motif_intervals")
        self.cache = {}

    @staticmethod
    def relkey_from_subset_path(rel_wav: str):
        # subset rows look like "beethoven/Op002No1-01/AB96.wav"
        if rel_wav.endswith(".wav"):
            rel_wav = rel_wav[:-4]
        return rel_wav  # "beethoven/<work>/<perf>"

    def _file_for_relkey(self, relkey: str):
        # accept either ".../<work>/<perf>" or "<work>/<perf>"
        parts = relkey.split("/")
        if len(parts) < 2:
            return None
        work, perf = parts[-2], parts[-1]
        # normalize perf to bare id (drop a trailing .wav if present)
        if perf.endswith(".wav"):
            perf = perf[:-4]
        return os.path.join(self.dir, f"Beethoven_{work}_{perf}.tsv")

    def get(self, rel_wav: str):
        relkey = self.relkey_from_subset_path(rel_wav)
        if relkey in self.cache:
            return self.cache[relkey]
        path = self._file_for_relkey(relkey)
        arr = (
            _load_intervals_file(path)
            if (path and os.path.exists(path))
            else np.zeros((0, 2), dtype=np.float32)
        )
        self.cache[relkey] = arr
        return arr


def mask_from_onsets(onsets_sec: np.ndarray, intervals: np.ndarray):
    """
    onsets_sec: shape [T] token onsets (seconds)
    intervals:  shape [N,2] [t_start, t_end]
    returns:    shape [T] boolean array: 1 if onset in any interval.
    """
    T = len(onsets_sec)
    mask = np.zeros((T,), dtype=np.float32)
    if intervals.shape[0] == 0 or T == 0:
        return mask
    # two-pointer sweep
    i = 0
    starts = intervals[:, 0]
    ends = intervals[:, 1]
    for t_idx, t0 in enumerate(onsets_sec):
        while i < len(starts) and ends[i] <= t0:
            i += 1
        if i < len(starts) and starts[i] <= t0 < ends[i]:
            mask[t_idx] = 1.0
    return mask


def inside_any(t, intervals):
    if intervals.size == 0:
        return False
    # intervals is Nx2 sorted by start, merged & non-overlapping
    i = np.searchsorted(intervals[:, 0], t, side="right") - 1
    return (i >= 0) and (t < intervals[i, 1])
