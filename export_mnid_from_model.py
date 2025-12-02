# export_mnid_from_model.py
#
# Teacher-forced MNID export:
#   - runs MT3Trainer.test_dataloader() once
#   - for each piece (MIDI file), exports:
#       * notes.npz           -> structured array with fields onset/pitch/duration/staff/measure
#       * mnid_scores.npy     -> float32 [N_notes], MNID probability per note
#       * meta.json           -> metadata (audio_name, midi_path, dataset_index, etc.)
#
# Note scores are derived from MNID logits at the *preceding onset token*
# for each note (we walk back from the pitch token to the last TokenOnset).

import os
import sys
import json
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import torch
import torchaudio
import pandas as pd
from tqdm import tqdm

import hydra
from omegaconf import OmegaConf, DictConfig

from train import MT3Trainer
from data.constants import (
    sm_tokenizer,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_HOP_WIDTH,
)
from data.symbolic_music_tokenizer import (
    TokenOnset,
    TokenPitch,
    ONSET_SEC_UP_SAMPLING,
)

from torch.utils.data import DataLoader, ConcatDataset
from data.dataset_Audio2Midi import Audio2Midi_Dataset
from data.collate import collate_with_context

# ---------- helpers for checkpoint loading ----------


def _resolve_state_dict(ckpt_obj: dict) -> dict:
    """Accept either raw state dict or {'state_dict': ...} style Lightning checkpoint."""
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        return ckpt_obj["state_dict"]
    return ckpt_obj


def _load_weights(model: MT3Trainer, cfg: DictConfig) -> Tuple[List[str], List[str]]:
    """Load weights into model.model using cfg.model.checkpoint_path."""
    ckpt_path = cfg.model.checkpoint_path
    if ckpt_path is None or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = _resolve_state_dict(ckpt)

    ignore = getattr(cfg.model, "checkpoint_ignore_layers", None)
    if ignore:
        for k in ignore:
            if k in state_dict:
                del state_dict[k]

    strict = bool(getattr(cfg.model, "strict_checkpoint", True))
    missing, unexpected = model.model.load_state_dict(state_dict, strict=strict)
    return missing, unexpected


def _make_export_dir(cfg: DictConfig, subset: str) -> str:
    """Choose an export root based on log_dir + ckpt name + subset."""
    ckpt_path = cfg.model.checkpoint_path
    ckpt_base = (
        os.path.splitext(os.path.basename(ckpt_path))[0] if ckpt_path else "no_ckpt"
    )

    log_dir = cfg.training.get("log_dir", None)
    ts = datetime.now().strftime("%y%m%d-%H%M%S")

    if log_dir:
        # keep old name for test so existing exports still match
        if subset == "test":
            export_root = os.path.join(log_dir, "mnid_export")
        else:
            export_root = os.path.join(log_dir, f"mnid_export_{subset}")
    else:
        export_root = os.path.join("mnid_export", f"{ckpt_base}_{subset}_{ts}")
    os.makedirs(export_root, exist_ok=True)
    return export_root


# ---------- tokenizer helpers (copied/extended from SymbolicMusicTokenizer) ----------


def detokenize_with_sources(tokens: np.ndarray, offsets_sec: float):
    """
    Almost the same as sm_tokenizer.detokenize, but also records which token index
    produced each MIDI event.

    Returns:
        events: List[dict]
        src_token_idx: List[int] (same length as events)
    """
    num_tokens = int(len(tokens))
    midi_event_list: List[Dict] = []
    src_token_idx: List[int] = []

    curr_onset_sec = float(offsets_sec)
    prev_velocity = 64

    for i in range(num_tokens):
        token = int(tokens[i])

        if TokenOnset.is_instance(token):
            curr_onset_sec = TokenOnset.get_value(token) / float(
                ONSET_SEC_UP_SAMPLING
            ) + float(offsets_sec)

        elif TokenPitch.is_instance(token):
            pitch = TokenPitch.get_value(token)
            curr_event_data = {
                "pitch": pitch,
                "time": curr_onset_sec,
                "type": "NoteOn",
                "type_id": 2,  # for sorting
                "velocity": prev_velocity,
            }
            midi_event_list.append(curr_event_data)
            src_token_idx.append(i)

        # NoteOff token
        elif (
            sm_tokenizer.token_type_list
            and sm_tokenizer.token_type_list[2].__name__ == "TokenNoteOff"
        ):
            # This branch is kept for clarity but we don't actually reference token_type_list
            pass

        # Generic NoteOff detection via TokenNoteOff
        from data.symbolic_music_tokenizer import TokenNoteOff, TokenPedal, TokenVel

        if TokenNoteOff.is_instance(token):
            pitch = TokenNoteOff.get_value(token)
            curr_event_data = {
                "pitch": pitch,
                "time": curr_onset_sec,
                "type": "NoteOff",
                "type_id": 1,  # for sorting
                "velocity": 0,
            }
            midi_event_list.append(curr_event_data)
            src_token_idx.append(i)

        elif TokenPedal.is_instance(token):
            pedal = TokenPedal.get_value(token)
            pedal_off_event = {
                "pitch": -1,
                "time": curr_onset_sec,
                "type": "PedalOff" if pedal == 0 else "PedalOn",
                "type_id": 0,
                "velocity": 0,
            }
            midi_event_list.append(pedal_off_event)
            src_token_idx.append(i)

        elif TokenVel.is_instance(token):
            velocity = TokenVel.get_value(token) * 2  # VELOCITY_DOWN_SAMPLING = 2
            if midi_event_list:
                if midi_event_list[-1]["velocity"] != 0:
                    midi_event_list[-1]["velocity"] = velocity
            prev_velocity = velocity

    return midi_event_list, src_token_idx


def midi_events_to_notes_with_sources(
    midi_event_list: List[Dict], event_src_token_idx: List[int]
):
    """
    Copy of sm_tokenizer.midi_events_to_notes, but also propagates source token idx
    (index into the decoder_targets sequence) for each note's NoteOn event.

    Returns:
        note_list: List[dict] with keys:
            'pitch', 'onset', 'duration', 'offset', 'velocity', 'staff', 'src_token'
    """
    assert len(midi_event_list) == len(event_src_token_idx)

    df = pd.DataFrame(midi_event_list)
    df["src_token"] = event_src_token_idx

    midi_note_list = []

    # Group by pitch
    grouped = df.groupby(["pitch"])
    for (pitch,), group in grouped:
        group = group.sort_values(
            by=["time", "type_id", "velocity"], ascending=[True, True, True]
        )
        for i in range(len(group)):
            event = group.iloc[i]
            if event["type"] != "NoteOn":
                continue
            onset_sec = float(event["time"])
            velocity = int(event["velocity"])
            if velocity == 0:
                continue

            if i + 1 < len(group):
                dur_sec = float(group.iloc[i + 1]["time"] - onset_sec)
            else:
                dur_sec = 0.05

            dur_sec = float(np.clip(dur_sec, 0.02, 20.0))
            midi_note_data = {
                "pitch": int(pitch),
                "onset": onset_sec,
                "duration": dur_sec,
                "offset": onset_sec + dur_sec,
                "velocity": int(velocity),
                "staff": 0,  # no staff info here
                "src_token": int(event["src_token"]),
            }
            midi_note_list.append(midi_note_data)

    midi_note_list.sort(key=lambda x: (x["onset"], x["pitch"]))
    return midi_note_list


# ---------- MNID scoring helpers ----------


def _mnid_logits_to_prob(
    logits_token: torch.Tensor,
    mnid_type: str,
) -> float:
    """
    Convert MNID logits for a single token to a scalar probability in [0,1]
    of 'inside a motif'.
    """
    if mnid_type == "binary":
        # logits_token: scalar
        l = float(logits_token.item())
        # sigmoid
        return 1.0 / (1.0 + np.exp(-l))

    elif mnid_type == "bioe":
        # logits_token: shape [4] (O, B, I, E)
        logits_np = logits_token.detach().cpu().numpy()
        logits_np = logits_np - logits_np.max()
        probs = np.exp(logits_np)
        s = probs.sum()
        if s <= 0:
            return 0.0
        probs = probs / s
        # motif = B+I+E
        return float(probs[1:].sum())

    else:
        raise ValueError(f"Unknown mnid_type={mnid_type}")


def _find_preceding_onset_index(tokens_1d: np.ndarray, pitch_idx: int) -> int:
    """
    Given a pitch token index, walk backward to the most recent TokenOnset;
    return -1 if none found.
    """
    i = int(pitch_idx)
    while i >= 0:
        if TokenOnset.is_instance(int(tokens_1d[i])):
            return i
        i -= 1
    return -1


# ---------- main export ----------


@hydra.main(config_path="config", config_name="main_config", version_base=None)
def main(config: OmegaConf):
    cfg: DictConfig = config  # type: ignore

    # Which split to export: "test" (default), "train", or "validation"
    export_subset = str(getattr(cfg, "export_subset", "test")).lower()
    if export_subset not in ("train", "validation", "test"):
        raise ValueError(
            f"export_subset must be train|validation|test, got {export_subset}"
        )

    # force test mode; disable online-testing
    cfg.training.mode = "test"
    if hasattr(cfg.training, "online_testing"):
        cfg.training.online_testing = False

    # reproducibility if seed exists
    if hasattr(cfg.training, "seed") and cfg.training.seed is not None:
        import pytorch_lightning as pl

        pl.seed_everything(int(cfg.training.seed), workers=True)

    # build model
    model = MT3Trainer(cfg)

    # load weights
    missing, unexpected = _load_weights(model, cfg)
    if missing:
        print(
            f"[export] missing keys (showing up to 20): {missing[:20]} ... total={len(missing)}",
            file=sys.stderr,
        )
    if unexpected:
        print(
            f"[export] unexpected keys (up to 20): {unexpected[:20]} ... total={len(unexpected)}",
            file=sys.stderr,
        )

    device = torch.device("cuda" if cfg.accelerator == "gpu" else "cpu")
    model = model.to(device)
    model.eval()

    export_root = _make_export_dir(cfg, export_subset)
    print(f"[export] writing MNID note export to: {export_root}")

    # MNID config
    mnid_enabled = bool(getattr(cfg.model.mnid, "enable", False))
    mnid_type = str(cfg.model.mnid.type)
    if not mnid_enabled:
        raise RuntimeError("MNID is disabled in config.model.mnid; nothing to export.")

    if export_subset == "test":
        dl = model.test_dataloader()

    elif export_subset == "validation":
        # same as MT3Trainer.val_dataloader, but we just need the DataLoader
        datasets = []
        for dataset_index, dataset_dir in enumerate(cfg.data.dataset_dirs):
            if not os.path.exists(dataset_dir):
                raise ValueError(f"Dataset dir {dataset_dir} does not exist!")
            datasets.append(
                Audio2Midi_Dataset(
                    cfg,
                    dataset_dir,
                    dataset_index=dataset_index,
                    subset="validation",
                    random_clip=False,
                )
            )
        val_data = ConcatDataset(datasets)
        dl = DataLoader(
            val_data,
            batch_size=cfg.training.batch_test,
            num_workers=cfg.training.num_workers,
            collate_fn=collate_with_context,
            persistent_workers=(cfg.training.num_workers > 0),
            pin_memory=True,
            prefetch_factor=4,
        )

    elif export_subset == "train":
        # copy of val/test dataloader logic but with subset="train" and random_clip=False
        datasets = []
        for dataset_index, dataset_dir in enumerate(cfg.data.dataset_dirs):
            if not os.path.exists(dataset_dir):
                raise ValueError(f"Dataset dir {dataset_dir} does not exist!")
            datasets.append(
                Audio2Midi_Dataset(
                    cfg,
                    dataset_dir,
                    dataset_index=dataset_index,
                    subset="train",
                    random_clip=False,  # IMPORTANT: full pieces, no random clips
                )
            )
        train_data = ConcatDataset(datasets)
        dl = DataLoader(
            train_data,
            batch_size=cfg.training.batch_test,
            num_workers=cfg.training.num_workers,
            collate_fn=collate_with_context,
            persistent_workers=(cfg.training.num_workers > 0),
            pin_memory=True,
            prefetch_factor=4,
        )

    else:
        raise RuntimeError(f"Unhandled export_subset={export_subset}")

    sec_per_frame = float(DEFAULT_HOP_WIDTH) / float(DEFAULT_SAMPLE_RATE)

    # piece_key -> dict with 'notes' (list of dict) and 'scores' (list[float]) and 'meta'
    per_piece: Dict[str, Dict] = {}

    from data.symbolic_music_tokenizer import (
        TokenNoteOff,
        TokenPedal,
        TokenVel,
    )  # ensure imported once

    with torch.no_grad():
        for batch in tqdm(dl, desc="[export] MNID teacher-forced"):
            inputs = batch["inputs"].to(device)
            feats = model.features_extracter(inputs[:, :-1]).transpose(-1, -2)
            if cfg.data.amplitude_to_db:
                feats = torchaudio.transforms.AmplitudeToDB(top_db=80.0)(feats)

            # optional context
            additional_encoder_memory = None
            if getattr(model, "use_context", False) and ("context_audio" in batch):
                ctx = batch["context_audio"].to(device)
                ctx_feat = model.features_extracter(ctx[:, :-1]).transpose(-1, -2)
                if cfg.data.amplitude_to_db:
                    ctx_feat = torchaudio.transforms.AmplitudeToDB(top_db=80.0)(
                        ctx_feat
                    )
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

            dec_tgt = batch["decoder_targets"].to(device)
            decoder_targets_frame_index = batch["decoder_targets_frame_index"].to(
                device
            )
            encoder_decoder_mask = batch["encoder_decoder_mask"].to(device)
            dec_mask = batch["decoder_targets_mask"].to(device).float()
            dec_len = batch["decoder_targets_len"].to(device)

            out = model.forward(
                encoder_input_tokens=feats,
                decoder_target_tokens=dec_tgt,
                decode=False,
                decoder_targets_frame_index=decoder_targets_frame_index,
                encoder_decoder_mask=encoder_decoder_mask,
                additional_encoder_memory=additional_encoder_memory,
            )
            if "mnid_logits" not in out:
                raise RuntimeError("[export] mnid_logits missing in model outputs.")

            logits = out["mnid_logits"]  # [B,T] or [B,T,4]
            B, T = dec_tgt.shape

            audio_name_np = batch["audio_name"].cpu().numpy()
            midi_path_np = batch["midi_path"].cpu().numpy()
            ds_idx_np = batch["dataset_index"].cpu().numpy()
            frame_offsets_np = batch["frame_offsets"].cpu().numpy()

            for b in range(B):
                # decode strings
                audio_name = "".join(chr(int(x)) for x in audio_name_np[b]).strip()
                midi_path = "".join(chr(int(x)) for x in midi_path_np[b]).strip()
                dataset_index = int(ds_idx_np[b])
                frame_off = int(frame_offsets_np[b])

                if not midi_path:
                    # fall back to audio_name-based key, but warn
                    piece_key = f"audio_{audio_name}"
                else:
                    piece_key = os.path.splitext(os.path.basename(midi_path))[0]

                # valid length for this sample
                L = int(dec_len[b].item())
                if L <= 0:
                    continue
                tokens_b = dec_tgt[b, :L].detach().cpu().numpy().astype(np.int64)

                # detokenize to events + NoteOn sources
                offsets_sec = frame_off * sec_per_frame
                events, src_token_idx = detokenize_with_sources(tokens_b, offsets_sec)
                if not events:
                    continue
                notes = midi_events_to_notes_with_sources(events, src_token_idx)
                if not notes:
                    continue

                # MNID logits for this sample
                logits_b = logits[b, :L]  # shape [L] or [L,4]

                # per-note scores
                scores = []
                for note in notes:
                    pitch_tok_idx = note["src_token"]
                    onset_tok_idx = _find_preceding_onset_index(tokens_b, pitch_tok_idx)
                    if onset_tok_idx < 0 or onset_tok_idx >= L:
                        # fallback: use pitch token directly
                        onset_tok_idx = pitch_tok_idx

                    if mnid_type == "binary":
                        logit_tok = logits_b[onset_tok_idx]
                    elif mnid_type == "bioe":
                        logit_tok = logits_b[onset_tok_idx]
                    else:
                        raise ValueError(f"Unknown mnid_type={mnid_type}")

                    prob = _mnid_logits_to_prob(logit_tok, mnid_type)
                    scores.append(float(prob))

                # aggregate into per_piece
                entry = per_piece.setdefault(
                    piece_key,
                    dict(
                        notes=[],
                        scores=[],
                        meta=dict(
                            audio_name=audio_name,
                            midi_path=midi_path,
                            dataset_index=dataset_index,
                        ),
                    ),
                )
                entry["notes"].extend(notes)
                entry["scores"].extend(scores)

    # ---------- write export to disk ----------
    print(f"[export] writing per-piece caches to {export_root}")

    DTYPE_NOTES = [
        ("onset", "<f4"),
        ("pitch", "<i4"),
        ("duration", "<f4"),
        ("staff", "<i4"),
        ("measure", "<i4"),
    ]

    for piece_key, data in per_piece.items():
        notes_list = data["notes"]
        scores_list = data["scores"]
        meta = data["meta"]

        if not notes_list:
            continue

        onset = np.array([n["onset"] for n in notes_list], dtype=np.float32)
        pitch = np.array([n["pitch"] for n in notes_list], dtype=np.int32)
        dur = np.array([n["duration"] for n in notes_list], dtype=np.float32)
        staff = np.array([n.get("staff", 0) for n in notes_list], dtype=np.int32)
        measure = np.zeros_like(staff, dtype=np.int32)

        rec = np.core.records.fromarrays(
            [onset, pitch, dur, staff, measure],
            names=[n for n, _ in DTYPE_NOTES],
            formats=[t for _, t in DTYPE_NOTES],
        )

        scores_arr = np.asarray(scores_list, dtype=np.float32)
        assert rec.shape[0] == scores_arr.shape[0]

        piece_dir = os.path.join(export_root, piece_key)
        os.makedirs(piece_dir, exist_ok=True)

        # notes.npz
        np.savez_compressed(os.path.join(piece_dir, "notes.npz"), notes=rec)
        # scores
        np.save(os.path.join(piece_dir, "mnid_scores.npy"), scores_arr)
        # meta.json
        with open(os.path.join(piece_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    # global manifest
    manifest = []
    for piece_key, data in per_piece.items():
        n_notes = len(data["notes"])
        manifest.append(
            dict(
                piece_key=piece_key,
                n_notes=int(n_notes),
                audio_name=data["meta"]["audio_name"],
                midi_path=data["meta"]["midi_path"],
                dataset_index=int(data["meta"]["dataset_index"]),
            )
        )
    with open(os.path.join(export_root, "manifest.json"), "w") as f:
        json.dump(dict(items=manifest), f, indent=2)

    print(f"[export] done. pieces={len(per_piece)}  export_root={export_root}")


if __name__ == "__main__":
    main()
