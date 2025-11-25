from train import MT3Trainer
import hydra
from omegaconf import OmegaConf, DictConfig
import torch
import torchaudio
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
import re, os
import sys
from typing import Tuple
from datetime import datetime
import json, numpy as np, pandas as pd
from glob import glob
from mir_eval.transcription import (
    precision_recall_f1_overlap as eval_notes,
    match_notes,
)
from mir_eval.transcription_velocity import (
    precision_recall_f1_overlap as eval_notes_vel,
)
from tqdm import tqdm
from data.constants import DEFAULT_SAMPLE_RATE, DEFAULT_HOP_WIDTH, sm_tokenizer
from mir_eval.util import midi_to_hz
from data.symbolic_music_tokenizer import TokenOnset, TokenPitch, ONSET_SEC_UP_SAMPLING
from data.motif_notes import MotifNoteDB


# --- DEBUG switch ---
DEBUG_MOTIF = True
MNID_DEBUG_REL_ID = "Beethoven_Op002No1-01_AS35.wav"


def _dbg_report(piece_stem, rel_key, intervals, tgt_notes, pred_notes, dataset_root):
    parts = rel_key[:-4].split("/")  # "<work>/<perf>.wav" -> ["<work>", "<perf>"]
    tsv_path = os.path.join(
        dataset_root, "motif_intervals", f"Beethoven_{parts[-2]}_{parts[-1]}.tsv"
    )

    # piece duration proxy = max end among target & pred
    t_end = 0.0
    if tgt_notes:
        t_end = max(t_end, max(n["offset"] for n in tgt_notes))
    if pred_notes:
        t_end = max(t_end, max(n["offset"] for n in pred_notes))
    t_end = float(t_end)

    # total motif coverage (union already merged in MotifIntervalDB)
    cov = (
        float(intervals[:, 1].sum() - intervals[:, 0].sum()) if len(intervals) else 0.0
    )

    print("\n[MOTIF-DBG]")
    print(f"  piece={piece_stem}")
    print(f"  rel_key={rel_key}")
    print(f"  tsv_path={tsv_path}  exists={os.path.exists(tsv_path)}")
    print(
        f"  #intervals={len(intervals)}   piece_dur≈{t_end:.3f}s   total_motif_cov≈{cov:.3f}s   cov_ratio={(cov/t_end if t_end>0 else 0):.3f}"
    )

    # counts: notes in/out by onset
    tgt_onsets = np.array([n["onset"] for n in tgt_notes], dtype=float)
    pred_onsets = np.array([n["onset"] for n in pred_notes], dtype=float)
    in_tgt = (
        np.array([inside_any(t, intervals) for t in tgt_onsets], dtype=bool)
        if len(tgt_onsets)
        else np.zeros((0,), bool)
    )
    in_pred = (
        np.array([inside_any(t, intervals) for t in pred_onsets], dtype=bool)
        if len(pred_onsets)
        else np.zeros((0,), bool)
    )
    print(
        f"  target notes: total={len(tgt_notes)}   in={int(in_tgt.sum())}   out={int((~in_tgt).sum())}"
    )
    print(
        f"  pred   notes: total={len(pred_notes)}   in={int(in_pred.sum())}   out={int((~in_pred).sum())}"
    )


def _load_outputs(test_dir: str):
    """Yield per-piece predictions rebuilt from *.output.json files written by on_test_epoch_end()."""
    for p in sorted(glob(os.path.join(test_dir, "*.output.json"))):
        with open(p, "r") as f:
            obj = json.load(f)
        # rebuild note lists (seconds) the same way as in on_test_epoch_end
        data_list = obj["data_list"]
        sec_per_frame = 1.0 * (
            DEFAULT_HOP_WIDTH / DEFAULT_SAMPLE_RATE
        )  # import from data.constants if needed
        output_events, target_events = [], []
        for row in data_list:
            offs = row["frame_offsets"] * sec_per_frame
            output_events += sm_tokenizer.detokenize(row["output_tokens"], offs)
            target_events += sm_tokenizer.detokenize(row["target_tokens"], offs)
        output_notes = sm_tokenizer.midi_events_to_notes(output_events)
        target_notes = sm_tokenizer.midi_events_to_notes(target_events)
        # Build rel_key from audio_name ONLY: "Beethoven_<work>_<perf>.wav" -> "<work>/<perf>.wav"
        audio_name = data_list[0]["audio_name"]  # e.g., Beethoven_Op002No1-01_WK64.wav
        m = re.match(
            r"Beethoven_(.+)_(AS35|FG58|FJ62|WK64)\.wav$",
            os.path.basename(audio_name),
            re.IGNORECASE,
        )
        assert m, f"Unrecognized audio_name format: {audio_name}"
        rel_key = f"{m.group(1)}/{m.group(2)}.wav"
        yield p, output_notes, target_notes, rel_key


@torch.no_grad()
def eval_mnid_teacher_forced(model: MT3Trainer, cfg: DictConfig, out_csv: str):
    """
    Teacher-forced MNID eval:
      - type='binary':  logits [B,T,1], targets = decoder_targets_motif_mask (0/1)
      - type='bioe':    logits [B,T,4], targets = decoder_targets_motif_bioe (0=B/I/E/O),
                        we collapse {B,I,E} vs O and evaluate inside-vs-outside.
    Outputs a CSV with precision/recall/F1 across thresholds.
    """
    device = torch.device("cuda" if cfg.accelerator == "gpu" else "cpu")
    model = model.to(device)
    model.eval()
    dl = model.test_dataloader()

    mnid_type = getattr(model, "mnid_type", "binary")

    all_logits = []
    all_targets = []
    all_valid_full = []  # original decoder_targets_mask (all valid tokens)
    all_valid_onset = []  # subset: valid & onset tokens

    # compound-word layout: we rely on tokenizer metadata
    cw = int(getattr(sm_tokenizer, "compound_word_size", 1))
    onset_pos = int(getattr(TokenOnset, "cp_index", 0))

    for batch in tqdm(dl, desc=f"MNID eval (teacher-forced, type={mnid_type})"):
        # audio -> features
        inputs = batch["inputs"].to(device)
        feats = model.features_extracter(inputs[:, :-1]).transpose(-1, -2)
        if cfg.data.amplitude_to_db:
            feats = torchaudio.transforms.AmplitudeToDB(top_db=80.0)(feats)

        # optional context (mirror test_step)
        additional_encoder_memory = None
        if getattr(model, "use_context", False) and ("context_audio" in batch):
            ctx = batch["context_audio"].to(device)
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

        dec_tgt = batch["decoder_targets"].to(device)
        valid_mask = batch["decoder_targets_mask"].to(device).float()  # [B,T]

        out = model.forward(
            encoder_input_tokens=feats,
            decoder_target_tokens=dec_tgt,
            decode=False,
            decoder_targets_frame_index=batch["decoder_targets_frame_index"].to(device),
            encoder_decoder_mask=batch["encoder_decoder_mask"].to(device),
            additional_encoder_memory=additional_encoder_memory,
        )
        if "mnid_logits" not in out:
            print("[mnid] enable_mnid was false or logits missing; skipping.")
            return {}

        logits = out["mnid_logits"]
        if mnid_type == "binary":
            logits = logits.squeeze(-1)  # [B,T]
            tgt = batch["decoder_targets_motif_mask"].to(device).float()  # [B,T]
        elif mnid_type == "bioe":
            tgt = batch["decoder_targets_motif_bioe"].to(device).long()  # [B,T]
        else:
            raise ValueError(f"Unknown mnid_type={mnid_type}")

        all_logits.append(logits.detach().cpu())
        all_targets.append(tgt.detach().cpu())
        all_valid_full.append(valid_mask.detach().cpu())

        # --- restrict to onset positions for metric, if requested ---
        if cw > 0:
            T = logits.shape[1]
            idx = torch.arange(T, device=logits.device)  # [T]
            onset_mask_1d = idx % cw == onset_pos  # [T], True at onset slots
            valid_onset = valid_mask.bool() & onset_mask_1d.unsqueeze(0)  # [B,T]
        else:
            valid_onset = valid_mask.bool()

        all_valid_onset.append(valid_onset.detach().cpu())

    # Flatten + apply validity mask
    valid_flat = torch.cat(all_valid_onset, dim=0).view(-1).numpy().astype(bool)

    if mnid_type == "binary":
        tgt_flat = torch.cat(all_targets, dim=0).view(-1).numpy()
        score_flat = torch.cat(all_logits, dim=0).view(-1).numpy()
        y = tgt_flat[valid_flat]  # 0/1 ground truth
        s = score_flat[valid_flat]  # logit
    else:  # bioe -> aggregate motif vs O
        logits4 = torch.cat(all_logits, dim=0)  # [Btot,T,4]
        tgt_bioe = torch.cat(all_targets, dim=0)  # [Btot,T]
        logits4 = logits4.view(-1, 4)[valid_flat]  # [N,4]
        tgt_bioe = tgt_bioe.view(-1)[valid_flat]  # [N]

        # binary label: 1 if inside motif (B/I/E), 0 if O
        y = (tgt_bioe > 0).numpy().astype(int)

        # log-odds of motif (B+I+E) vs O:
        #   neg = logit for class 0 (O)
        #   pos = logsumexp over classes 1,2,3
        neg = logits4[:, 0]
        pos = torch.logsumexp(logits4[:, 1:], dim=-1)
        s = (pos - neg).numpy()  # "logit" for motif vs non-motif

    # One-time onset vs non-onset positive rate check (first batch only)
    try:
        first_valid = all_valid_full[0].numpy().astype(bool)
        raw_first_tgt = all_targets[
            0
        ].numpy()  # [B0, T] or [B0, T, ...]; we only care about >0
        if mnid_type == "binary":
            first_targets = raw_first_tgt.astype(bool)
        else:
            first_targets = raw_first_tgt > 0

        T = raw_first_tgt.shape[1]
        idx = np.arange(T)
        # onset positions within each compound word
        onset_mask = (idx % cw) == onset_pos

        pos_onset = (
            first_targets[first_valid & onset_mask].mean()
            if (first_valid & onset_mask).any()
            else 0.0
        )
        pos_non = (
            first_targets[first_valid & ~onset_mask].mean()
            if (first_valid & ~onset_mask).any()
            else 0.0
        )
        print(
            f"[mnid] positive rate: onset-steps={pos_onset:.4f}  non-onset={pos_non:.4f}"
        )
    except Exception:
        pass

    pos_rate = float((y == 1).sum()) / max(1, len(y))
    print(
        f"[mnid] valid positions={len(y)}  positives={(y==1).sum()}  pos_rate={pos_rate:.4f}"
    )
    print(
        f"[mnid] scores: mean={s.mean():.4f}  std={s.std():.4f}  min={s.min():.3f}  max={s.max():.3f}"
    )

    # Sweep thresholds in score-space
    lo = float(np.percentile(s, 1)) - 1.0
    hi = float(np.percentile(s, 99)) + 1.0
    if not np.isfinite(lo):
        lo = float(np.min(s)) - 1.0
    if not np.isfinite(hi):
        hi = float(np.max(s)) + 1.0
    if lo >= hi:
        lo = float(np.min(s)) - 1.0
        hi = float(np.max(s)) + 1.0

    taus = np.linspace(lo, hi, 401)
    recs = []
    best = (0.0, lo)
    for t in taus:
        pred = s >= t
        tp = np.sum((pred == 1) & (y == 1))
        fp = np.sum((pred == 1) & (y == 0))
        fn = np.sum((pred == 0) & (y == 1))
        P = tp / max(1, (tp + fp))
        R = tp / max(1, (tp + fn))
        F = 0.0 if (P + R) == 0 else 2 * P * R / (P + R)
        recs.append(
            dict(tau=float(t), precision=float(P), recall=float(R), f1=float(F))
        )
        if F > best[0]:
            best = (F, t)

    df = pd.DataFrame(recs)
    df.to_csv(out_csv, index=False)
    print(
        f"[mnid] sweep range: [{lo:.3f}, {hi:.3f}]  score_min={s.min():.3f}  score_max={s.max():.3f}"
    )
    print(f"[mnid] positives={int((y==1).sum())}  negatives={int((y==0).sum())}")
    print(
        f"[mnid] PR sweep written to {out_csv} (best F1={best[0]:.3f} @ τ={best[1]:.2f})"
    )
    return {"best_f1": float(best[0]), "best_tau": float(best[1])}


@torch.no_grad()
def eval_mnid_non_teacher_forced(model: MT3Trainer, cfg: DictConfig, out_csv: str):
    """
    Non-teacher-forced MNID eval:

    - Autoregressively decodes sequences (model.model.generate).
    - Runs MNID head on those predicted tokens.
    - Uses MotifNoteDB (motif *notes*) to label predicted ONSET tokens
      as motif / non-motif, via exact onset-times + tolerance.
    - Sweeps a threshold over MNID scores to get PR / best F1.
    """

    device = torch.device("cuda" if cfg.accelerator == "gpu" else "cpu")
    model = model.to(device)
    model.eval()

    dl = model.test_dataloader()

    # One MotifNoteDB per dataset root (mirrors how SingleWavDataset is constructed)
    dataset_roots = list(cfg.data.dataset_dirs)
    cache_dir_name = cfg.data.cache_dir_name
    midbs = [MotifNoteDB(root, cache_dir_name=cache_dir_name) for root in dataset_roots]

    mnid_cfg = cfg.model.mnid
    mnid_type = str(mnid_cfg.type)
    if not bool(mnid_cfg.enable):
        print("[mnid-nonTF] MNID is disabled in config; skipping.")
        return {}

    sec_per_frame = float(DEFAULT_HOP_WIDTH) / float(DEFAULT_SAMPLE_RATE)
    cw = int(getattr(sm_tokenizer, "compound_word_size", 1))

    all_scores: list[float] = []
    all_labels: list[int] = []

    # Detailed debug rows for a single piece (MNID_DEBUG_REL_ID)
    debug_rows = []

    for batch in tqdm(dl, desc="MNID eval (non-teacher-forced)"):
        # 1) audio -> features (same as test_step / teacher-forced eval)
        inputs = batch["inputs"].to(device)
        feats = model.features_extracter(inputs[:, :-1]).transpose(-1, -2)
        if cfg.data.amplitude_to_db:
            feats = torchaudio.transforms.AmplitudeToDB(top_db=80.0)(feats)

        # 2) optional beat/bar context (same as in test_step)
        additional_encoder_memory = None
        if getattr(model, "use_context", False) and ("context_audio" in batch):
            ctx = batch["context_audio"].to(device)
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
            additional_encoder_memory = add or None

        # 3) autoregressive decode (predicted token sequences)
        target_tokens = batch["decoder_targets"].to(device)
        n_tokens = target_tokens.size(1)

        decoder_output_tokens = model.model.generate(
            feats,
            target_seq_length=n_tokens,
            break_on_eos=True,
            global_rank=model.global_rank,
            additional_encoder_memory=additional_encoder_memory,
        )  # [B, T_pred]

        # 4) MNID head on predicted tokens (teacher-forced on predictions)
        out = model.forward(
            encoder_input_tokens=feats,
            decoder_target_tokens=decoder_output_tokens,
            decode=False,
            decoder_targets_frame_index=batch["decoder_targets_frame_index"].to(device),
            encoder_decoder_mask=batch["encoder_decoder_mask"].to(device),
            additional_encoder_memory=additional_encoder_memory,
        )
        if "mnid_logits" not in out:
            print("[mnid-nonTF] mnid_logits missing; aborting.")
            return {}

        logits = out["mnid_logits"]  # [B,T] or [B,T,4]

        # Convert logits to per-token scores (for motif vs non-motif)
        if mnid_type == "binary":
            # logits: [B,T] or [B,T,1]
            logits_np = logits.squeeze(-1).detach().cpu().numpy()  # [B,T]
        elif mnid_type == "bioe":
            # logits: [B,T,4]
            logits_np = logits.detach().cpu().numpy()  # [B,T,4]
        else:
            raise ValueError(f"[mnid-nonTF] Unknown mnid_type={mnid_type}")

        tokens_np = decoder_output_tokens.detach().cpu().numpy()  # [B,T]
        frame_offsets = batch["frame_offsets"].cpu().numpy()  # [B]
        midi_paths = batch["midi_path"].cpu().numpy()  # [B,1024] char codes
        dataset_indices = batch["dataset_index"].cpu().numpy()  # [B]

        B, T_max = tokens_np.shape

        for b in range(B):
            tok_seq = tokens_np[b]
            # truncate at EOS if present
            eos_pos = np.where(tok_seq == sm_tokenizer.EOS)[0]
            if eos_pos.size > 0:
                Tmax_b = int(eos_pos[0] + 1)
                tok_seq = tok_seq[:Tmax_b]
            else:
                Tmax_b = T_max
                tok_seq = tok_seq[:Tmax_b]

            if Tmax_b == 0:
                continue

            ds_idx = int(dataset_indices[b])
            if ds_idx < 0 or ds_idx >= len(midbs):
                continue
            midb = midbs[ds_idx]

            # Recover midi_path string from char tensor
            midi_chars = [chr(int(x)) for x in midi_paths[b]]
            midi_path_str = "".join(midi_chars).strip()
            if not midi_path_str:
                continue

            # Build rel_id consistent with SingleWavDataset's MNID debug:
            # cache_root = dataset_root/cache_dir; rel_cache = relpath(midi_path, cache_root)
            # base = basename(rel_cache) w/o extension; rel_id = base + ".wav"
            cache_root = os.path.join(dataset_roots[ds_idx], cache_dir_name)
            try:
                rel_cache = os.path.relpath(midi_path_str, cache_root)
            except ValueError:
                # fallback: just use basename if relpath fails
                rel_cache = os.path.basename(midi_path_str)
            base = os.path.splitext(os.path.basename(rel_cache))[0]
            rel_id = base + ".wav"

            # per-token MNID scores for this sequence
            if mnid_type == "binary":
                scores_seq_all = logits_np[b][:Tmax_b]  # [T]
            else:
                logits_bt = logits_np[b][:Tmax_b]  # [T,4]
                # convert BIOE logits to P(motif) = P(B|I|E)
                logits_shift = logits_bt - logits_bt.max(axis=-1, keepdims=True)
                probs_bt = np.exp(logits_shift)
                probs_bt /= np.clip(probs_bt.sum(axis=-1, keepdims=True), 1e-8, None)
                scores_seq_all = probs_bt[:, 1:].sum(axis=-1)  # sum over B/I/E

            # map tokens -> onset times using compound-word layout
            if cw <= 0 or Tmax_b % cw != 0:
                # malformed sequence vs expected cw layout
                continue

            cp = tok_seq.reshape(-1, cw)  # [N_cw, cw]
            secs_for_tokens = np.full(Tmax_b, -1.0, dtype=np.float32)

            for w_idx in range(cp.shape[0]):
                cp_word = cp[w_idx]
                onset_raw = int(cp_word[TokenOnset.cp_index])
                onset_bucket = onset_raw - int(TokenOnset.begin_index)
                if onset_bucket < 0:
                    # no valid onset in this word
                    continue
                onset_sec_rel = onset_bucket / float(ONSET_SEC_UP_SAMPLING)
                j0 = w_idx * cw
                j1 = j0 + cw
                secs_for_tokens[j0:j1] = onset_sec_rel

            begin_sec = float(frame_offsets[b]) * sec_per_frame

            # collect ONSET positions and their absolute times
            onset_positions: list[int] = []
            onset_secs_abs: list[float] = []

            for t_idx in range(Tmax_b):
                tok = int(tok_seq[t_idx])
                if not TokenOnset.is_instance(tok):
                    continue
                sec_rel = float(secs_for_tokens[t_idx])
                if sec_rel < 0:
                    continue
                sec_abs = begin_sec + sec_rel
                onset_positions.append(t_idx)
                onset_secs_abs.append(sec_abs)

            if not onset_positions:
                continue

            onset_secs_abs = np.asarray(onset_secs_abs, dtype=np.float32)

            # label predicted onsets via MotifNoteDB (same matching rule as training)
            onset_mask, _, _ = midb.get_onset_labels(rel_id, onset_secs_abs)
            # onset_mask[j] == 1.0 if this onset hits a motif note (within tolerance)

            for j, pos in enumerate(onset_positions):
                lbl = 1 if (j < len(onset_mask) and onset_mask[j] > 0.5) else 0
                score = float(scores_seq_all[pos])
                all_labels.append(lbl)
                all_scores.append(score)

                # --- detailed dump for the debug piece only ---
                if rel_id == MNID_DEBUG_REL_ID:
                    # which compound word does this token belong to?
                    w_idx = pos // cw
                    if 0 <= w_idx < cp.shape[0]:
                        cp_word = cp[w_idx]
                        # MIDI pitch = raw - begin_index
                        raw_pitch = int(cp_word[TokenPitch.cp_index])
                        pitch = int(raw_pitch - TokenPitch.begin_index)
                    else:
                        pitch = -1  # safety fallback

                    debug_rows.append(
                        dict(
                            rel_id=rel_id,
                            clip_begin_sec=float(begin_sec),
                            onset_sec=float(onset_secs_abs[j]),
                            pitch=pitch,
                            is_motif=int(lbl),
                            mnid_score=score,
                        )
                    )

    if not all_labels:
        print("[mnid-nonTF] No valid onset positions collected; nothing to evaluate.")
        return {}

    y = np.asarray(all_labels, dtype=np.int32)
    s = np.asarray(all_scores, dtype=np.float32)

    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    pos_rate = pos / max(1, pos + neg)
    print(
        f"[mnid-nonTF] collected onset positions: total={len(y)}  pos={pos}  neg={neg}  pos_rate={pos_rate:.4f}"
    )
    print(
        f"[mnid-nonTF] score stats: mean={s.mean():.4f}  std={s.std():.4f}  "
        f"min={s.min():.3f}  max={s.max():.3f}"
    )

    # threshold sweep over a data-driven range
    lo = float(np.percentile(s, 1)) - 1.0
    hi = float(np.percentile(s, 99)) + 1.0
    if not np.isfinite(lo):
        lo = float(s.min()) - 1.0
    if not np.isfinite(hi):
        hi = float(s.max()) + 1.0
    if lo >= hi:
        lo = float(s.min()) - 1.0
        hi = float(s.max()) + 1.0

    taus = np.linspace(lo, hi, 401)
    recs = []
    best = (0.0, lo)
    for t in taus:
        pred = s >= t
        tp = np.sum((pred == 1) & (y == 1))
        fp = np.sum((pred == 1) & (y == 0))
        fn = np.sum((pred == 0) & (y == 1))
        P = tp / max(1, (tp + fp))
        R = tp / max(1, (tp + fn))
        F = 0.0 if (P + R) == 0.0 else 2.0 * P * R / (P + R)
        recs.append(
            dict(tau=float(t), precision=float(P), recall=float(R), f1=float(F))
        )
        if F > best[0]:
            best = (F, t)

    df = pd.DataFrame(recs)
    df.to_csv(out_csv, index=False)
    print(
        f"[mnid-nonTF] sweep range: [{lo:.3f}, {hi:.3f}]  "
        f"score_min={s.min():.3f}  score_max={s.max():.3f}"
    )
    print(
        f"[mnid-nonTF] positives={pos}  negatives={neg}  "
        f"best F1={best[0]:.3f} @ threshold={best[1]:.3f}"
    )

    # --- write debug dump for the selected piece, if we collected any rows ---
    if debug_rows:
        debug_df = pd.DataFrame(debug_rows)
        debug_path = os.path.join(
            os.path.dirname(out_csv),
            f"mnid_debug_{os.path.splitext(MNID_DEBUG_REL_ID)[0]}.csv",
        )
        debug_df.to_csv(debug_path, index=False)
        print(
            f"[mnid-nonTF] debug dump for {MNID_DEBUG_REL_ID}: "
            f"{len(debug_rows)} onsets -> {debug_path}"
        )

    return {"best_f1": float(best[0]), "best_tau": float(best[1])}


@torch.no_grad()
def export_motif_and_nonmotif_span_embeddings_bioe(
    model: MT3Trainer,
    cfg: DictConfig,
    out_dir: str,
    max_neg_per_pos: int = 1,
):
    """
    Post-hoc export of span embeddings for BIOE MNID:

    - Positive spans: contiguous runs where decoder_targets_motif_bioe > 0.
    - Negative spans: sampled contiguous runs where decoder_targets_motif_bioe == 0.
      We try to match span length to a positive span (within the same sequence).

    Writes:
      - spans_X.npy   -> float32 [N_spans, D]
      - spans_y.npy   -> int64   [N_spans] (1=motif, 0=non-motif)
      - spans_meta.csv
    """
    import os
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    import random

    os.makedirs(out_dir, exist_ok=True)

    if not getattr(model, "enable_mnid", False):
        print("[export-span] MNID not enabled; nothing to export.")
        return {}

    if getattr(model, "mnid_type", "binary") != "bioe":
        print("[export-span] MNID type is not 'bioe'; BIOE-only exporter.")
        return {}

    device = torch.device("cuda" if cfg.accelerator == "gpu" else "cpu")
    model = model.to(device)
    model.eval()

    dl = model.test_dataloader()

    all_embeds = []
    all_labels = []  # 1 = motif, 0 = non-motif
    meta_rows = []

    def _contiguous_runs(mask_1d: np.ndarray):
        """Return list of (start, end) inclusive for True runs in mask_1d."""
        idx = np.nonzero(mask_1d)[0]
        if idx.size == 0:
            return []
        starts = [idx[0]]
        ends = []
        for i in range(1, len(idx)):
            if idx[i] != idx[i - 1] + 1:
                ends.append(idx[i - 1])
                starts.append(idx[i])
        ends.append(idx[-1])
        return list(zip(starts, ends))

    for batch_idx, batch in tqdm(
        enumerate(dl), desc="[export-span] BIOE spans (pos+neg)"
    ):
        # 1) audio -> features
        inputs = batch["inputs"].to(device)
        feats = model.features_extracter(inputs[:, :-1]).transpose(-1, -2)
        if cfg.data.amplitude_to_db:
            feats = torchaudio.transforms.AmplitudeToDB(top_db=80.0)(feats)

        # 2) context (if any)
        additional_encoder_memory = None
        if getattr(model, "use_context", False) and ("context_audio" in batch):
            ctx = batch["context_audio"].to(device)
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

        # 3) teacher-forced forward to get decoder states
        dec_tgt = batch["decoder_targets"].to(device)
        decoder_targets_frame_index = batch["decoder_targets_frame_index"].to(device)
        encoder_decoder_mask = batch["encoder_decoder_mask"].to(device)

        out = model.forward(
            encoder_input_tokens=feats,
            decoder_target_tokens=dec_tgt,
            decode=False,
            decoder_input_tokens=None,
            decoder_targets_frame_index=decoder_targets_frame_index,
            encoder_decoder_mask=encoder_decoder_mask,
            additional_encoder_memory=additional_encoder_memory,
        )
        if "decoder_last_hidden_state" not in out:
            raise RuntimeError(
                "[export-span] decoder_last_hidden_state missing; check Decoder."
            )

        hs = out["decoder_last_hidden_state"]  # [B, T, D]
        bioe = batch["decoder_targets_motif_bioe"]  # [B, T]
        valid = batch["decoder_targets_mask"]  # [B, T]
        motif_inst = batch["decoder_targets_motif_instance_id"]  # [B, T]
        motif_cls = batch["decoder_targets_motif_class_id"]  # [B, T]

        B, T, D = hs.shape
        hs_np = hs.detach().cpu().numpy()
        bioe_np = bioe.cpu().numpy()
        valid_np = valid.cpu().numpy()
        inst_np = motif_inst.cpu().numpy()
        cls_np = motif_cls.cpu().numpy()

        audio_name_np = batch["audio_name"].cpu().numpy()
        midi_path_np = batch["midi_path"].cpu().numpy()
        ds_idx_np = batch["dataset_index"].cpu().numpy()

        def _span_id_majority(arr_seg: np.ndarray) -> int:
            """
            arr_seg: 1D array of per-token IDs for this span.
            Return a single ID if consistent & non-negative, else -1.
            """
            # filter out "no label" if you used -1 or 0 for non-motif tokens
            vals = np.unique(arr_seg)
            # assume -1 means no label; if you used something else, adjust here
            vals = vals[vals >= 0]
            if vals.size == 1:
                return int(vals[0])
            else:
                return -1

        for b in range(B):
            audio_name = "".join(chr(int(x)) for x in audio_name_np[b]).strip()
            midi_path = "".join(chr(int(x)) for x in midi_path_np[b]).strip()
            dataset_index = int(ds_idx_np[b])

            v = valid_np[b].astype(bool)
            if not v.any():
                continue

            labels_full = bioe_np[b][v]  # [T_valid]
            H_full = hs_np[b][v, :]  # [T_valid, D]
            inst_full = inst_np[b][v]  # [T_valid]
            cls_full = cls_np[b][v]  # [T_valid]

            inside = labels_full > 0  # motif positions
            outside = labels_full == 0  # non-motif positions

            pos_runs = _contiguous_runs(inside)
            neg_runs = _contiguous_runs(outside)

            if not pos_runs:
                continue

            # Indexable representation of neg positions for sampling
            neg_positions = np.nonzero(outside)[0]
            if neg_positions.size == 0:
                # no negatives in this sample; still export positives
                neg_positions = None

            # Positive spans
            for span_idx, (s_idx, e_idx) in enumerate(pos_runs):
                span_len = int(e_idx - s_idx + 1)
                if span_len <= 0:
                    continue

                span_H = H_full[s_idx : e_idx + 1, :]  # [span_len, D]
                span_inst_seg = inst_full[s_idx : e_idx + 1]  # [span_len]
                span_cls_seg = cls_full[s_idx : e_idx + 1]  # [span_len]

                embed_pos = span_H.mean(axis=0).astype(np.float32)

                # derive a single instance/class id for the span
                span_inst_id = _span_id_majority(span_inst_seg)
                span_cls_id = _span_id_majority(span_cls_seg)

                all_embeds.append(embed_pos)
                all_labels.append(1)
                meta_rows.append(
                    dict(
                        audio_name=audio_name,
                        midi_path=midi_path,
                        dataset_index=dataset_index,
                        batch_index=int(batch_idx),
                        sample_index=int(b),
                        span_index=int(span_idx),
                        token_start=int(s_idx),
                        token_end=int(e_idx),
                        span_len_tokens=span_len,
                        label=1,
                        motif_instance_id=span_inst_id,
                        motif_class_id=span_cls_id,
                    )
                )

                # Now sample negatives from outside, if possible
                if neg_positions is None or max_neg_per_pos <= 0:
                    continue

                # candidate starting indices in neg_positions such that we can fit span_len
                # in valid range and stay in 'outside'
                # naive way: try a few random starts
                tries = 0
                neg_added = 0
                max_tries = 10 * max_neg_per_pos
                while neg_added < max_neg_per_pos and tries < max_tries:
                    tries += 1
                    # pick a random neg center and expand around it
                    idx0 = int(random.choice(neg_positions))
                    start = max(0, idx0 - span_len // 2)
                    end = start + span_len - 1
                    if end >= H_full.shape[0]:
                        continue
                    # check that whole [start, end] is outside
                    if not outside[start : end + 1].all():
                        continue

                    neg_H = H_full[start : end + 1, :]
                    embed_neg = neg_H.mean(axis=0).astype(np.float32)
                    all_embeds.append(embed_neg)
                    all_labels.append(0)
                    meta_rows.append(
                        dict(
                            audio_name=audio_name,
                            midi_path=midi_path,
                            dataset_index=dataset_index,
                            batch_index=int(batch_idx),
                            sample_index=int(b),
                            span_index=int(span_idx),
                            token_start=int(start),
                            token_end=int(end),
                            span_len_tokens=int(end - start + 1),
                            label=0,
                            motif_instance_id=-1,
                            motif_class_id=-1,
                        )
                    )
                    neg_added += 1

    if not all_embeds:
        print("[export-span] No spans collected; nothing written.")
        return {}

    X = np.stack(all_embeds, axis=0).astype(np.float32)
    y = np.asarray(all_labels, dtype=np.int64)
    meta_df = pd.DataFrame(meta_rows)

    np.save(os.path.join(out_dir, "spans_X.npy"), X)
    np.save(os.path.join(out_dir, "spans_y.npy"), y)
    meta_df.to_csv(os.path.join(out_dir, "spans_meta.csv"), index=False)

    print(
        f"[export-span] wrote spans: N={X.shape[0]}, dim={X.shape[1]}, "
        f"pos={int(y.sum())}, neg={int((y==0).sum())} to {out_dir}"
    )
    return {
        "n_spans": int(X.shape[0]),
        "dim": int(X.shape[1]),
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "out_dir": out_dir,
    }


def _resolve_state_dict(ckpt_obj: dict) -> dict:
    """
    Accept either:
      - raw state dict (param_name -> tensor)
      - checkpoint dict containing {"state_dict": ...}
    """
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        return ckpt_obj["state_dict"]
    return ckpt_obj


def _load_weights(model: MT3Trainer, cfg: DictConfig) -> Tuple[list, list]:
    """
    Load weights into model.model using cfg.model.checkpoint_path,
    honoring cfg.model.checkpoint_ignore_layers and cfg.model.strict_checkpoint.
    Returns (missing_keys, unexpected_keys) for visibility.
    """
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


def _make_test_outdir(cfg: DictConfig, ckpt_path: str, dataset_dir: str) -> str:
    """
    Decide where to write test artifacts (CSVs, MIDIs, JSON).
    Prefer an explicit test_output_dir if already present on the model;
    otherwise, use training.log_dir or ./runs_eval/<ckpt_base>.
    """
    base = os.path.splitext(os.path.basename(ckpt_path))[0]
    log_dir = cfg.get("training", {}).get("log_dir", None)
    today = datetime.now().strftime("%y%m%d-%H%M%S")
    if dataset_dir:
        dataset_name = os.path.basename(os.path.normpath(dataset_dir))
        base = f"{base}_eval_{dataset_name}_{today}"
    else:
        base = f"{base}_eval_{today}"

    if log_dir:
        outdir = os.path.join(log_dir, base)
    else:
        outdir = os.path.join("./runs_eval", base)
    os.makedirs(outdir, exist_ok=True)
    return outdir


@hydra.main(config_path="config", config_name="main_config", version_base=None)
def main(config: OmegaConf):
    cfg: DictConfig = config  # type: ignore

    # ---- Force test mode & disable any train-time online testing path ----
    cfg.training.mode = "test"
    if hasattr(cfg.training, "online_testing"):
        cfg.training.online_testing = False

    # Optional: reproducibility if seed exists
    if hasattr(cfg.training, "seed") and cfg.training.seed is not None:
        pl.seed_everything(int(cfg.training.seed), workers=True)

    # ---- Build module ----
    model = MT3Trainer(cfg)

    # ---- Load weights (robust to raw or wrapped checkpoint) ----
    missing, unexpected = _load_weights(model, cfg)
    if missing:
        print(
            f"[evaluate] Missing keys (showing up to 20): {missing[:20]} ... total={len(missing)}",
            file=sys.stderr,
        )
    if unexpected:
        print(
            f"[evaluate] Unexpected keys (up to 20): {unexpected[:20]} ... total={len(unexpected)}",
            file=sys.stderr,
        )

    if not getattr(model, "test_output_dir", None):
        dataset_dir = cfg.get("data", {}).get("dataset_dir", None)
        model.test_output_dir = _make_test_outdir(
            cfg, cfg.model.checkpoint_path, dataset_dir
        )

    if int(cfg.devices) > 1:
        strategy = DDPStrategy(find_unused_parameters=False)
    else:
        strategy = "auto"

    precision = getattr(cfg, "precision", None) or "16-mixed"

    trainer = pl.Trainer(
        logger=[],  # no TB/W&B for test-only
        devices=cfg.devices,
        accelerator=cfg.accelerator,  # "gpu" or "cpu"
        strategy=strategy,
        precision=precision,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        log_every_n_steps=0,
        enable_progress_bar=True,
    )

    # ---- Run Lightning test loop ----
    trainer.test(model)

    # ---- Post-processing: motif splits & MNID scoring ----
    mnid_enabled = bool(getattr(cfg.model.mnid, "enable", False))

    if mnid_enabled:
        _ = eval_mnid_teacher_forced(
            model,
            cfg,
            out_csv=os.path.join(model.test_output_dir, "mnid_pr_sweep_tf.csv"),
        )
        _ = eval_mnid_non_teacher_forced(
            model,
            cfg,
            out_csv=os.path.join(model.test_output_dir, "mnid_pr_sweep_ntf.csv"),
        )

        # if cfg.model.mnid.type == "bioe":
        #     _ = export_motif_and_nonmotif_span_embeddings_bioe(
        #         model,
        #         cfg,
        #         out_dir=os.path.join(model.test_output_dir, "motif_span_embeddings"),
        #     )


if __name__ == "__main__":
    main()
