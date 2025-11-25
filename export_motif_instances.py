import os
import argparse
from typing import List, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from data.dataset_Audio2Midi import Audio2Midi_Dataset
from data.collate import collate_with_context
from data.constants import sm_tokenizer, DEFAULT_SAMPLE_RATE, DEFAULT_HOP_WIDTH
from model.T5 import Transformer
from model.HPPNet import HPPNet
from train import MT3Trainer
import torchaudio


def decode_char_tensor(t: torch.Tensor) -> str:
    """1D long tensor of char codes (with trailing spaces) -> python str."""
    t = t.cpu().numpy().tolist()
    return "".join(chr(int(x)) for x in t).rstrip()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=str,
        default="config/main_config.yaml",
        help="Path to main_config.yaml",
    )
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (.ckpt or .pt). "
        "If None, uses config.model.checkpoint_path",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for instances_X.npy, instances_idx.npy, instances_meta.csv",
    )
    ap.add_argument(
        "--min_tokens",
        type=int,
        default=4,
        help="Drop motif instances with fewer than this many onset tokens",
    )
    ap.add_argument(
        "--splits",
        type=str,
        default="train,validation",
        help="Comma-separated dataset splits to export from "
        "{train,validation,test}, e.g. 'train,validation' or 'test'",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- Load config ----------
    cfg = OmegaConf.load(args.config)

    if args.checkpoint is not None:
        cfg.model.checkpoint_path = args.checkpoint

    ckpt_path = cfg.model.checkpoint_path
    if ckpt_path is None or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # ---------- Build model ----------
    model = MT3Trainer(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    if getattr(cfg.model, "checkpoint_ignore_layers", None) is not None:
        for key in cfg.model.checkpoint_ignore_layers:
            if key in state_dict:
                del state_dict[key]
    model.model.load_state_dict(
        state_dict, strict=getattr(cfg.model, "strict_checkpoint", True)
    )

    device = torch.device("cuda")
    model = model.to(device)
    model.eval()
    model.features_extracter = model.features_extracter.to(device)

    # ---------- Build datasets with configurable splits, no random_clip ----------
    split_names = [s.strip() for s in args.splits.split(",") if s.strip()]
    valid_splits = {"train", "validation", "test"}
    for s in split_names:
        if s not in valid_splits:
            raise ValueError(f"Unknown split '{s}'. Must be in {valid_splits}")

    print(f"[export] using splits: {split_names}")

    from torch.utils.data import ConcatDataset, DataLoader

    datasets = []
    dataset_dirs = list(cfg.data.dataset_dirs)
    for ds_idx, ds_dir in enumerate(dataset_dirs):
        if not os.path.exists(ds_dir):
            raise ValueError(f"Dataset dir not found: {ds_dir}")

        for split in split_names:
            print(f"[export] adding dataset_dir={ds_dir}, split={split}")
            ds = Audio2Midi_Dataset(
                cfg,
                ds_dir,
                dataset_index=ds_idx,
                subset=split,
                random_clip=False,
            )
            datasets.append(ds)

    full_dataset = ConcatDataset(datasets)

    batch_size = int(getattr(cfg.training, "batch_test", 4))
    num_workers = int(getattr(cfg.training, "num_workers", 4))

    loader = DataLoader(
        full_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_with_context,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )

    print(f"[export] dataset size ({'+'.join(split_names)}): {len(full_dataset)} clips")

    # ---------- Collect instance-level sequences ----------
    all_seq_embs: List[np.ndarray] = []
    offsets: List[int] = [0]
    meta_rows: List[Dict] = []

    n_instances = 0
    n_tokens_total = 0

    for batch_idx, batch in tqdm(enumerate(loader), total=len(loader), desc="[export]"):
        # --- Move audio & metadata to device / CPU as needed ---
        inputs = batch["inputs"].to(device)  # [B, n_wave]
        dec_tgt = batch["decoder_targets"].to(device)  # [B, T]
        dec_mask = batch["decoder_targets_mask"].to(device)  # [B, T]
        dec_frame_idx = batch["decoder_targets_frame_index"].to(device)  # [B, T]
        enc_dec_mask = batch["encoder_decoder_mask"].to(device)  # [B, 1, T_dec, T_enc]

        bioe = batch["decoder_targets_motif_bioe"].to(device)  # [B, T]
        inst_id = batch["decoder_targets_motif_instance_id"].to(device)  # [B, T]
        class_id = batch["decoder_targets_motif_class_id"].to(device)  # [B, T]

        # audio_name, midi_path, dataset_index stay on CPU
        audio_name_np = batch["audio_name"].cpu().numpy()
        midi_path_np = batch["midi_path"].cpu().numpy()
        ds_idx_np = batch["dataset_index"].cpu().numpy()

        # --- Encoder features ---
        feats = model.features_extracter(inputs[:, :-1]).transpose(
            -1, -2
        )  # [B, T_enc, F]
        if cfg.data.amplitude_to_db:
            feats = torchaudio.transforms.AmplitudeToDB(top_db=80.0)(feats)

        # --- Context, if used ---
        additional_encoder_memory = None
        if getattr(model, "use_context", False) and ("context_audio" in batch):
            ctx = batch["context_audio"].to(device)  # [B, n_wave_ctx]
            ctx_feat = model.features_extracter(ctx[:, :-1]).transpose(-1, -2)
            if cfg.data.amplitude_to_db:
                ctx_feat = torchaudio.transforms.AmplitudeToDB(top_db=80.0)(ctx_feat)
            ctx_encoded = model.model.encode(ctx_feat, enable_dropout=False)

            cbt = batch["context_beat_times"]
            if isinstance(cbt, torch.Tensor):
                beats_list = [cbt[b][cbt[b] >= 0] for b in range(cbt.size(0))]
            else:
                beats_list = list(cbt)

            beat_mem, beat_mask = model.beat_pooler(ctx_encoded, beats_list)
            bar_mem, bar_mask = model.bar_pooler(
                beat_mem,
                beat_mask,
                beats_per_bar=int(getattr(cfg.model, "beats_per_bar", 4)),
            )

            mode = getattr(cfg.model, "context_mode", "beat_bar")
            add = {}
            if mode in ("beat", "beat_bar"):
                add["beat"] = beat_mem
                add["beat_mask"] = beat_mask
            if mode in ("bar", "beat_bar"):
                add["bar"] = bar_mem
                add["bar_mask"] = bar_mask
            if add:
                additional_encoder_memory = add

        # --- Forward to get decoder hidden states ---
        out = model.forward(
            encoder_input_tokens=feats,
            decoder_target_tokens=dec_tgt,
            decode=False,
            decoder_input_tokens=None,
            decoder_targets_frame_index=dec_frame_idx,
            encoder_decoder_mask=enc_dec_mask,
            additional_encoder_memory=additional_encoder_memory,
        )
        if "decoder_last_hidden_state" not in out:
            raise RuntimeError(
                "[export] decoder_last_hidden_state missing; check Decoder implementation."
            )

        hs = out["decoder_last_hidden_state"]  # [B, T_dec, D]
        B, T_dec, D = hs.shape

        hs_np = hs.detach().cpu().numpy()
        dec_mask_np = dec_mask.cpu().numpy().astype(bool)
        bioe_np = bioe.cpu().numpy()
        inst_np = inst_id.cpu().numpy()
        class_np = class_id.cpu().numpy()

        for b in range(B):
            valid = dec_mask_np[b]  # [T_dec] bool
            if not valid.any():
                continue

            audio_name = decode_char_tensor(batch["audio_name"][b])
            midi_path = decode_char_tensor(batch["midi_path"][b])
            dataset_index = int(ds_idx_np[b])

            labels_full = bioe_np[b][valid]  # [T_valid]
            inst_full = inst_np[b][valid]  # [T_valid]
            class_full = class_np[b][valid]  # [T_valid]
            H_full = hs_np[b][valid, :]  # [T_valid, D]

            # motif positions = BIOE > 0 and instance_id != -1
            motif_mask = labels_full > 0
            inst_valid = inst_full != -1
            motif_positions = np.nonzero(motif_mask & inst_valid)[0]
            if motif_positions.size == 0:
                continue

            # group by motif_instance_id within this clip
            uniq_inst_ids = np.unique(inst_full[motif_positions])
            for inst_val in uniq_inst_ids:
                if inst_val == -1:
                    continue
                pos = np.nonzero((inst_full == inst_val) & motif_mask)[0]
                if pos.size == 0:
                    continue
                pos = np.sort(pos)

                L = int(pos.size)
                if L < args.min_tokens:
                    continue

                seq_emb = H_full[pos, :]  # [L, D]

                start_offset = offsets[-1]
                end_offset = start_offset + L

                all_seq_embs.append(seq_emb.astype(np.float32))
                offsets.append(end_offset)

                # first class_id among tokens of this instance in this clip
                cls_vals = class_full[pos]
                if cls_vals.size > 0:
                    cls_val = int(cls_vals[0])
                else:
                    cls_val = -1

                meta_rows.append(
                    dict(
                        instance_index=n_instances,
                        audio_name=audio_name,
                        midi_path=midi_path,
                        dataset_index=dataset_index,
                        batch_index=int(batch_idx),
                        sample_index=int(b),
                        motif_instance_id=int(inst_val),
                        motif_class_id=cls_val,
                        num_tokens=L,
                        offset_start=start_offset,
                        offset_end=end_offset,
                    )
                )

                n_instances += 1
                n_tokens_total += L

    if not all_seq_embs:
        print("[export] No motif instances found. Nothing written.")
        return

    X = np.concatenate(all_seq_embs, axis=0).astype(np.float32)
    idx = np.asarray(offsets, dtype=np.int64)
    meta_df = pd.DataFrame(meta_rows)

    prefix = "_".join(split_names)
    np.save(os.path.join(args.out_dir, f"{prefix}_instances_X.npy"), X)
    np.save(os.path.join(args.out_dir, f"{prefix}_instances_idx.npy"), idx)
    meta_df.to_csv(
        os.path.join(args.out_dir, f"{prefix}_instances_meta.csv"), index=False
    )

    print(f"[export] wrote:")
    print(f"  {prefix}_instances_X.npy:    shape={X.shape} (tokens_total, D)")
    print(f"  {prefix}_instances_idx.npy:  shape={idx.shape} (N_instances+1)")
    print(f"  {prefix}_instances_meta.csv: rows={len(meta_df)}")
    print(f"  N_instances={n_instances}, N_tokens_total={n_tokens_total}")


if __name__ == "__main__":
    main()
