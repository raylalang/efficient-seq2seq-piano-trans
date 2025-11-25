import os
from typing import Dict

import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

from data.dataset_Audio2Midi import Audio2Midi_Dataset
from data.collate import collate_with_context


LABEL_NAMES = {
    0: "O",  # outside motif
    1: "B",  # begin
    2: "I",  # inside
    3: "E",  # end
}


def make_loader(cfg: DictConfig, subset: str) -> DataLoader:
    """
    Build a DataLoader over all configured dataset_dirs for the given subset.
    This mirrors the logic in MT3Trainer.{train,val,test}_dataloader but
    simplified to a single ConcatDataset (no CombinedLoader) since we only
    need motif labels.
    """
    assert subset in ("train", "validation", "test")

    datasets = []
    for dataset_index, dataset_dir in enumerate(cfg.data.dataset_dirs):
        if not os.path.exists(dataset_dir):
            raise ValueError(f"Dataset dir not found: {dataset_dir}")
        ds = Audio2Midi_Dataset(
            cfg,
            dataset_dir,
            dataset_index=dataset_index,
            subset=subset,
            random_clip=(subset == "train"),
        )
        datasets.append(ds)

    if not datasets:
        raise RuntimeError("No datasets constructed; check config.data.dataset_dirs")

    concat = ConcatDataset(datasets)

    # small-ish batch is fine; we don't care about speed that much
    bs = int(getattr(cfg.training, "batch", 32))

    loader = DataLoader(
        concat,
        batch_size=bs,
        num_workers=cfg.training.num_workers,
        shuffle=False,
        collate_fn=collate_with_context,
        pin_memory=False,
        persistent_workers=(cfg.training.num_workers > 0),
    )
    return loader


def accumulate_counts(loader: DataLoader) -> Dict[str, np.ndarray]:
    """
    Go through the loader and accumulate label counts for:
      - all valid positions
      - onset positions only (step_index % 3 == 0)
      - non-onset positions (step_index % 3 != 0)
    Returns dict with keys 'all', 'onset', 'non_onset', each a length-4 vector
    of counts for labels [0,1,2,3].
    """
    counts_all = np.zeros(4, dtype=np.int64)
    counts_onset = np.zeros(4, dtype=np.int64)
    counts_non = np.zeros(4, dtype=np.int64)

    for batch in tqdm(loader, desc="Accumulating BIOE stats"):
        # skip batches that don't have BIOE labels (e.g. non-motif datasets)
        if "decoder_targets_motif_bioe" not in batch:
            continue

        labels = batch["decoder_targets_motif_bioe"].cpu().numpy()  # [B,T]
        mask = batch["decoder_targets_mask"].cpu().numpy().astype(bool)  # [B,T]

        B, T = labels.shape
        # step index per position (broadcasted)
        step_idx = np.arange(T, dtype=np.int64)[None, :].repeat(B, axis=0)  # [B,T]
        onset_mask = step_idx % 3 == 0  # [B,T]
        non_onset_mask = ~onset_mask

        # only count valid (unmasked) positions
        valid = mask

        # flatten valid positions
        lab_valid = labels[valid]  # [N_valid]
        onset_valid = onset_mask[valid]  # [N_valid]
        non_onset_valid = non_onset_mask[valid]  # [N_valid]

        for lab in range(4):
            m_all = lab_valid == lab
            c_all = int(m_all.sum())
            counts_all[lab] += c_all

            m_on = m_all & onset_valid
            m_non = m_all & non_onset_valid
            counts_onset[lab] += int(m_on.sum())
            counts_non[lab] += int(m_non.sum())

    return {
        "all": counts_all,
        "onset": counts_onset,
        "non_onset": counts_non,
    }


def print_stats(title: str, counts: np.ndarray):
    total = int(counts.sum())
    print(f"\n[{title}]  total={total}")
    if total == 0:
        print("  (no valid positions)")
        return
    for lab, name in LABEL_NAMES.items():
        c = int(counts[lab])
        frac = c / total
        print(f"  {lab} ({name}): {c:8d}  ({frac:6.3%})")


@hydra.main(
    config_path="config", config_name="experiment_T5_V6_MNID", version_base=None
)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    for subset in ["train", "validation", "test"]:
        try:
            loader = make_loader(cfg, subset)
        except Exception as e:
            print(f"\n[{subset}] skipped: {e}")
            continue

        print(f"\n=== Subset: {subset} ===")
        stats = accumulate_counts(loader)
        print_stats(f"{subset} / ALL tokens", stats["all"])
        print_stats(f"{subset} / ONSET-only (≈ notes)", stats["onset"])
        print_stats(f"{subset} / NON-ONSET (pitch/vel)", stats["non_onset"])


if __name__ == "__main__":
    main()
