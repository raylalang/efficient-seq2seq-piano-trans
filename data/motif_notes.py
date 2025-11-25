import os
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd


class MotifNoteDB:
    """
    Lightweight cache over per-performance motif note labels.

    Expected files:
        DATASET_ROOT/<cache_dir_name>/Beethoven_<work>_<perf>.midi-notes.tsv

    These are the outputs of midi_2_performance_tsv_BPSD.py
    + build_midi_motif_labels_BPSD.py, and must have columns:
        onset_sec, is_motif, motif_id, motif_class
    """

    def __init__(self, dataset_root: str, cache_dir_name: str = "cache"):
        self.root = dataset_root
        self.cache_dir = os.path.join(dataset_root, cache_dir_name)
        # cache[relkey] -> dict or None
        self.cache: Dict[str, Optional[Dict[str, np.ndarray]]] = {}

    @staticmethod
    def relkey_from_subset_path(rel: str) -> str:
        """
        Accept anything that points to this performance:
            "Beethoven_Op002No1-01_AS35.wav"
            "Beethoven_Op002No1-01_AS35.mid"
            "Beethoven_Op002No1-01_AS35"
        and normalize to the cache basename:

            "Beethoven_Op002No1-01_AS35"
        """
        base = os.path.basename(rel)
        stem, _ = os.path.splitext(base)
        return stem  # e.g. "Beethoven_Op002No1-01_AS35"

    def _file_for_relkey(self, relkey: str) -> Optional[str]:
        """
        Map relkey (basename without extension) to:

            <cache_dir>/<relkey>.midi-notes.tsv
        """
        return os.path.join(self.cache_dir, relkey + ".midi-notes.tsv")

    def _load_entry_for_relkey(self, relkey: str) -> Optional[Dict[str, np.ndarray]]:
        """
        Load and cache motif note info for this relkey.

        Returns a dict with (all arrays sorted by onset_sec):

            {
                "onsets": np.float32 [N_motif],
                "motif_id": np.ndarray(dtype=object) [N_motif],
                "motif_class": np.ndarray(dtype=object) [N_motif],
            }

        or None if no motif information is available.
        """
        path = self._file_for_relkey(relkey)
        if not path or not os.path.exists(path):
            return None

        df = pd.read_csv(path, sep="\t")

        if "onset_sec" not in df.columns or "is_motif" not in df.columns:
            # no motif labels: treat as no supervision
            return None

        mask = df["is_motif"].astype(int).to_numpy() > 0
        if not mask.any():
            return None

        df_motif = df[mask].copy()

        onsets = df_motif["onset_sec"].astype(float).to_numpy()

        if "motif_id" in df_motif.columns:
            motif_ids = df_motif["motif_id"].astype(str).to_numpy()
        else:
            motif_ids = np.array([""] * len(df_motif), dtype=object)

        if "motif_class" in df_motif.columns:
            motif_classes = df_motif["motif_class"].astype(str).to_numpy()
        else:
            motif_classes = np.array([""] * len(df_motif), dtype=object)

        # sort by onset to enable two-pointer sweep
        order = np.argsort(onsets)
        onsets = onsets[order].astype(np.float32)
        motif_ids = motif_ids[order]
        motif_classes = motif_classes[order]

        return {
            "onsets": onsets,
            "motif_id": motif_ids,
            "motif_class": motif_classes,
        }

    def _ensure_entry(self, relkey: str) -> Optional[Dict[str, np.ndarray]]:
        if relkey not in self.cache:
            self.cache[relkey] = self._load_entry_for_relkey(relkey)
        return self.cache[relkey]

    def get_onset_labels(
        self,
        rel_id: str,
        onsets_sec: np.ndarray,
        tolerance: float = 0.03,
    ) -> Tuple[np.ndarray, List[str], List[str]]:
        """
        For a given performance (rel_id) and a sorted array of onset times (seconds),
        return:

            mask         : float32 [N]  ∈ {0,1}
            motif_ids    : list[str] [N]  ("" if not a motif note)
            motif_classes: list[str] [N]  ("" if not a motif note)

        Matching rule: for each query onset t, find a motif onset t_m with
        |t - t_m| <= tolerance using a two-pointer sweep. If none, mask[j] = 0.
        """
        onsets_sec = np.asarray(onsets_sec, dtype=np.float32)
        n = onsets_sec.shape[0]

        if n == 0:
            return (
                np.zeros((0,), dtype=np.float32),
                [],
                [],
            )

        relkey = self.relkey_from_subset_path(rel_id)
        entry = self._ensure_entry(relkey)
        if entry is None:
            return (
                np.zeros((n,), dtype=np.float32),
                ["" for _ in range(n)],
                ["" for _ in range(n)],
            )

        motif_onsets = entry["onsets"]
        motif_ids_arr = entry["motif_id"]
        motif_classes_arr = entry["motif_class"]

        mask = np.zeros((n,), dtype=np.float32)
        motif_ids: List[str] = ["" for _ in range(n)]
        motif_classes: List[str] = ["" for _ in range(n)]

        i = 0
        m = motif_onsets.shape[0]
        for j, t in enumerate(onsets_sec):
            # advance motif pointer while motif onset is too early
            while i < m and motif_onsets[i] < t - tolerance:
                i += 1
            if i < m and abs(float(motif_onsets[i]) - float(t)) <= tolerance:
                mask[j] = 1.0
                motif_ids[j] = str(motif_ids_arr[i])
                motif_classes[j] = str(motif_classes_arr[i])

        return mask, motif_ids, motif_classes

    def get_onset_mask(
        self,
        rel_id: str,
        onsets_sec: np.ndarray,
        tolerance: float = 0.03,
    ) -> np.ndarray:
        """
        Backwards-compatible wrapper: only return the binary motif mask.
        """
        mask, _, _ = self.get_onset_labels(rel_id, onsets_sec, tolerance=tolerance)
        return mask
