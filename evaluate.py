# evaluate.py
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
from data.motif_intervals import MotifIntervalDB, inside_any
from mir_eval.transcription import precision_recall_f1_overlap as eval_notes
from mir_eval.transcription_velocity import (
    precision_recall_f1_overlap as eval_notes_vel,
)
from tqdm import tqdm
from data.constants import DEFAULT_SAMPLE_RATE, DEFAULT_HOP_WIDTH, sm_tokenizer
from mir_eval.util import midi_to_hz


# --- DEBUG switch ---
DEBUG_MOTIF = True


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


def _eval_motif_splits(test_dir: str, dataset_root: str, out_csv: str):
    """
    Compute AMT metrics separately for onsets INSIDE any motif interval vs OUTSIDE.
    Writes a CSV summary with per-piece and average rows.
    """
    midb = MotifIntervalDB(dataset_root)  # expects dataset_root with motif tsvs
    rows = []
    for p, pred_notes, tgt_notes, rel_key in _load_outputs(test_dir):
        # build boolean masks by onset time
        tgt_onsets = np.array([n["onset"] for n in tgt_notes], dtype=float)
        pred_onsets = np.array([n["onset"] for n in pred_notes], dtype=float)
        stem = os.path.splitext(os.path.basename(p))[0]
        # MotifIntervalDB accepts "work/perf" or "work/perf.wav"
        intervals = midb.get(rel_key)
        if DEBUG_MOTIF:
            _dbg_report(stem, rel_key, intervals, tgt_notes, pred_notes, dataset_root)
        if DEBUG_MOTIF and len(intervals):
            preview = intervals[:3]
            print(
                f"  intervals[0:3] (s,e) = "
                + ", ".join([f"({s:.2f},{e:.2f})" for s, e in preview])
            )
        elif DEBUG_MOTIF:
            print("  intervals: EMPTY")

        in_tgt = np.array([inside_any(t, intervals) for t in tgt_onsets], dtype=bool)
        in_pred = np.array([inside_any(t, intervals) for t in pred_onsets], dtype=bool)

        def pack(notes, mask):
            if len(notes) == 0 or mask.sum() == 0:
                return (
                    np.zeros((0, 2), dtype=float),
                    np.zeros((0,), dtype=float),
                    np.zeros((0,), dtype=float),
                )
            sel = [notes[i] for i, m in enumerate(mask) if m]
            interval = np.array([(n["onset"], n["offset"]) for n in sel], dtype=float)
            pitch_hz = midi_to_hz(np.array([n["pitch"] for n in sel], dtype=float))
            vel = np.array([n["velocity"] for n in sel], dtype=float)
            return interval, pitch_hz, vel

        # overall
        tI = np.array([(n["onset"], n["offset"]) for n in tgt_notes], float)
        pI = np.array([(n["onset"], n["offset"]) for n in pred_notes], float)
        tF = midi_to_hz(np.array([n["pitch"] for n in tgt_notes], float))
        pF = midi_to_hz(np.array([n["pitch"] for n in pred_notes], float))
        tV = np.array([n["velocity"] for n in tgt_notes], float)
        pV = np.array([n["velocity"] for n in pred_notes], float)
        P, R, F, _ = eval_notes(tI, tF, pI, pF, offset_ratio=None)
        P2, R2, F2, _ = eval_notes(tI, tF, pI, pF)
        P3, R3, F3, _ = eval_notes_vel(tI, tF, tV, pI, pF, pV, velocity_tolerance=0.1)
        rows.append(
            dict(
                piece=stem,
                split="overall",
                note_P=P,
                note_R=R,
                note_F=F,
                note_off_P=P2,
                note_off_R=R2,
                note_off_F=F2,
                nov_P=P3,
                nov_R=R3,
                nov_F=F3,
            )
        )

        # inside
        tI_i, tF_i, tV_i = pack(tgt_notes, in_tgt)
        pI_i, pF_i, pV_i = pack(pred_notes, in_pred)
        if len(tI_i) or len(pI_i):
            P, R, F, _ = eval_notes(tI_i, tF_i, pI_i, pF_i, offset_ratio=None)
            P2, R2, F2, _ = eval_notes(tI_i, tF_i, pI_i, pF_i)
            P3, R3, F3, _ = eval_notes_vel(tI_i, tF_i, tV_i, pI_i, pF_i, pV_i, 0.1)
            rows.append(
                dict(
                    piece=stem,
                    split="motif_in",
                    note_P=P,
                    note_R=R,
                    note_F=F,
                    note_off_P=P2,
                    note_off_R=R2,
                    note_off_F=F2,
                    nov_P=P3,
                    nov_R=R3,
                    nov_F=F3,
                )
            )

        # outside
        tI_o, tF_o, tV_o = pack(tgt_notes, ~in_tgt)
        pI_o, pF_o, pV_o = pack(pred_notes, ~in_pred)
        if len(tI_o) or len(pI_o):
            P, R, F, _ = eval_notes(tI_o, tF_o, pI_o, pF_o, offset_ratio=None)
            P2, R2, F2, _ = eval_notes(tI_o, tF_o, pI_o, pF_o)
            P3, R3, F3, _ = eval_notes_vel(tI_o, tF_o, tV_o, pI_o, pF_o, pV_o, 0.1)
            rows.append(
                dict(
                    piece=stem,
                    split="motif_out",
                    note_P=P,
                    note_R=R,
                    note_F=F,
                    note_off_P=P2,
                    note_off_R=R2,
                    note_off_F=F2,
                    nov_P=P3,
                    nov_R=R3,
                    nov_F=F3,
                )
            )

    df = pd.DataFrame(rows)
    # add an averages section (per split)
    avg = df.groupby("split").mean(numeric_only=True).reset_index()
    avg.insert(0, "piece", "AVERAGE")
    df = pd.concat([avg, df], ignore_index=True)
    df.to_csv(out_csv, index=False)
    print(f"[motif-split] wrote {out_csv}")


@torch.no_grad()
def _eval_mnid_teacher_forced(model: MT3Trainer, cfg: DictConfig, out_csv: str):
    """
    One pass over test_dataloader with teacher forcing to score MNID logits vs ground-truth token-level mask.
    Writes CSV with PR@τ and AUC-like summaries; also returns dict with best-F1 τ.
    """
    device = torch.device("cuda" if cfg.accelerator == "gpu" else "cpu")
    model = model.to(device)
    model.eval()
    dl = model.test_dataloader()

    all_logits, all_targets, all_valid = [], [], []
    for batch in tqdm(dl, desc="MNID eval (teacher-forced)"):
        # send minimal tensors we need
        inputs = batch["inputs"].to(device)
        feats = model.features_extracter(inputs[:, :-1]).transpose(-1, -2)
        if cfg.data.amplitude_to_db:
            feats = torchaudio.transforms.AmplitudeToDB(top_db=80.0)(feats)
        dec_tgt = batch["decoder_targets"].to(device)
        mask = batch["decoder_targets_mask"].to(device).float()
        out = model.forward(
            encoder_input_tokens=feats,
            decoder_target_tokens=dec_tgt,
            decode=False,
            decoder_targets_frame_index=batch["decoder_targets_frame_index"].to(device),
            encoder_decoder_mask=batch["encoder_decoder_mask"].to(device),
        )
        if "mnid_logits" not in out:
            print("[mnid] enable_mnid was false or logits missing; skipping.")
            return {}
        logits = out["mnid_logits"].squeeze(-1)  # [B,T]
        tgt = batch["decoder_targets_motif_mask"].to(device).float()  # [B,T]
        all_logits.append(logits.detach().cpu())
        all_targets.append(tgt.detach().cpu())
        all_valid.append(mask.detach().cpu())

    y = torch.cat(all_targets, dim=0).numpy().ravel()
    s = torch.cat(all_logits, dim=0).numpy().ravel()
    v = torch.cat(all_valid, dim=0).numpy().ravel().astype(bool)

    y, s = y[v], s[v]
    # One-time onset vs non-onset positive rate check
    try:
        step_tags = np.arange(all_targets[0].shape[1]) % 3  # 0:onset,1:pitch,2:vel
        # apply valid mask from the first batch
        first_valid = all_valid[0].numpy().astype(bool)
        first_targets = all_targets[0].numpy().astype(bool)
        onset_mask = step_tags == 0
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
    except Exception as _e:
        pass

    pos_rate = float((y == 1).sum()) / max(1, len(y))
    print(
        f"[mnid] valid positions={len(y)}  positives={(y==1).sum()}  pos_rate={pos_rate:.4f}"
    )
    print(
        f"[mnid] logits: mean={s.mean():.4f}  std={s.std():.4f}  min={s.min():.3f}  max={s.max():.3f}"
    )

    # sweep thresholds (data-driven range so we actually cross positives)
    lo = float(np.percentile(s, 1)) - 1.0
    hi = float(np.percentile(s, 99)) + 1.0
    if not np.isfinite(lo):
        lo = float(np.min(s)) - 1.0
    if not np.isfinite(hi):
        hi = float(np.max(s)) + 1.0
    # guarantee lo < hi even in degenerate cases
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
        f"[mnid] PR sweep written to {out_csv} (best F1={best[0]:.3f} @ logit τ={best[1]:.2f})"
    )
    return {"best_f1": float(best[0]), "best_tau_logit": float(best[1])}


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
    if bool(getattr(cfg.model, "enable_mnid", False)):
        # 1) motif-in/out AMT
        _eval_motif_splits(
            test_dir=model.test_output_dir,
            dataset_root=cfg.data.dataset_dirs[0],  # assumes single BPSD root here
            out_csv=os.path.join(model.test_output_dir, "motif_split_metrics.csv"),
        )
        # 2) MNID head PR/F1 (teacher-forced)
        _ = _eval_mnid_teacher_forced(
            model, cfg, out_csv=os.path.join(model.test_output_dir, "mnid_pr_sweep.csv")
        )


if __name__ == "__main__":
    main()
