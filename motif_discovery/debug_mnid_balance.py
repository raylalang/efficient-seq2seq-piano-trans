import os
from collections import defaultdict

import torch
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset
from tqdm import tqdm

from data.dataset_Audio2Midi import Audio2Midi_Dataset


def main():
    # Load main config; run this from repo root
    config = OmegaConf.load(
        "runs/Transformer-T5/251113-150434_MNID_Binary/experiment_config.yaml"
    )

    # Build the same datasets you use for training (change subset if you want)
    datasets = []
    for dataset_idx, dataset_dir in enumerate(config.data.dataset_dirs):
        if not os.path.exists(dataset_dir):
            raise ValueError(f"Dataset dir {dataset_dir} not found")
        ds = Audio2Midi_Dataset(
            config,
            dataset_dir,
            dataset_index=dataset_idx,
            subset="train",  # or "all" / "validation" / "test"
            random_clip=False,
        )
        datasets.append(ds)

    dataset = ConcatDataset(datasets)

    per_piece = defaultdict(lambda: {"pos": 0, "total": 0, "clips": 0})
    global_pos = 0
    global_total = 0
    global_bioe = torch.zeros(4, dtype=torch.long)

    for row in tqdm(dataset, desc="MNID stats"):
        mask = row["decoder_targets_mask"].bool()  # [T]
        motif = row["decoder_targets_motif_mask"] > 0.5  # [T]
        bioe = row["decoder_targets_motif_bioe"]  # [T]

        total = mask.sum().item()
        pos = (motif & mask).sum().item()

        global_total += total
        global_pos += pos
        if total > 0:
            global_bioe += torch.bincount(bioe[mask], minlength=4)

        # Decode midi_path -> "<work>/<perf>"
        midi_chars = row["midi_path"].cpu().numpy().tolist()
        midi_path_str = "".join(chr(c) for c in midi_chars).strip()

        cache_tag = config.data.cache_dir_name + os.sep
        if cache_tag in midi_path_str:
            rel_mid = midi_path_str.split(cache_tag, 1)[1]
        else:
            rel_mid = os.path.basename(midi_path_str)
        # e.g. "Op002No1-01>AS35.mid" -> "Op002No1-01/AS35"
        work_perf = os.path.splitext(rel_mid)[0].replace(">", "/")

        s = per_piece[work_perf]
        s["pos"] += pos
        s["total"] += total
        s["clips"] += 1

    # === Per-piece stats ===
    print("piece\tclips\ttotal_tokens\tmotif_tokens\tmotif_frac")
    for k in sorted(per_piece.keys()):
        s = per_piece[k]
        frac = s["pos"] / max(1, s["total"])
        print(f"{k}\t{s['clips']}\t{s['total']}\t{s['pos']}\t{frac:.4f}")

    # === Global stats ===
    print("\n=== GLOBAL ===")
    g_frac = global_pos / max(1, global_total)
    print(f"total_tokens = {global_total}")
    print(f"motif_tokens = {global_pos}")
    print(f"motif_frac   = {g_frac:.4f}")
    print(f"BIOE counts (0,1,2,3) = {global_bioe.tolist()}")


if __name__ == "__main__":
    main()
