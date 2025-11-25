"""
Create MAESTRO-style audio.h5 for BPSD using torchaudio (matches MAESTRO builder):
  /<global_id> (group)
      audio        float32 1D (mono, range [-1,1])
      path         bytes
      sample_rate  int
      duration     float

Global ids = the row indices used in subset_{train,validation,test}.tsv
(we rebuild the same ordering from 2_Annotations/ann_audio_midi).
"""

import os, re, argparse, h5py, torch, torchaudio
from torchaudio.transforms import Resample
import numpy as np
from tqdm import tqdm

torchaudio.set_audio_backend("soundfile")

DEFAULT_SAMPLE_RATE = 16000  # or import from data.constants

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


def _parse_work_perf(basename):
    m = re.match(
        r"Beethoven_(.+)_(AS35|FG58|FJ62|WK64)\.[^.]+$", basename, re.IGNORECASE
    )
    if not m:
        return None, None
    return m.group(1), m.group(2)


def _list_ann_items(bpsd_root):
    """Order must match make_subsets_BPSD.py (sorted annotated MIDIs)."""
    ann_dir = os.path.join(bpsd_root, "2_Annotations", "ann_audio_midi")
    rels = []
    for f in sorted(os.listdir(ann_dir)):
        m = re.match(r"Beethoven_(.+)_(AS35|FG58|FJ62|WK64)\.mid$", f, re.IGNORECASE)
        if m:
            work, perf = m.group(1), m.group(2)
            rels.append(f"Beethoven_{work}_{perf}.wav")
    return rels  # index in this list == global id


def _index_audio_files(bpsd_root):
    """Map rel 'work/perf.wav' -> absolute audio path found under 1_Audio/."""
    audio_root = os.path.join(bpsd_root, "1_Audio")
    rel2path = {}
    for root, _, files in os.walk(audio_root):
        for f in files:
            if not f.lower().endswith(AUDIO_EXTS) or not f.startswith("Beethoven_"):
                continue
            work, perf = _parse_work_perf(f)
            if work is None:
                print(f"[WARN] Could not parse work/perf from {f}")
                continue
            # rel = f"{work}/{perf}.wav"
            rel = f
            rel2path[rel] = os.path.join(root, f)
    return rel2path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpsd_root", default="dataset/Beethoven_Piano_Sonata_Dataset_v2")
    ap.add_argument("--dataset_root", default="dataset/BPSD_v2")
    ap.add_argument("--sample_rate", type=int, default=DEFAULT_SAMPLE_RATE)
    args = ap.parse_args()

    rels = _list_ann_items(args.bpsd_root)
    rel2path = _index_audio_files(args.bpsd_root)

    out_h5 = os.path.join(args.dataset_root, "audio.h5")
    os.makedirs(os.path.dirname(out_h5), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = 0
    with h5py.File(out_h5, "w") as h5:
        for gid, rel in tqdm(list(enumerate(rels)), desc="Writing audio.h5"):
            if rel not in rel2path:
                # If only .flac exists, you can extend _index_audio_files to normalize to .wav key
                # or just keep ".wav" in rel but map to the actual extension here.
                print(f"[WARN] Missing audio for {rel}, skipping")
                continue
            path = rel2path[rel]

            # 1) load (N,C,T)->(C,T); torchaudio returns float32 in [-1,1] for most decoders
            wav, sr = torchaudio.load(path)  # [C, T]
            wav = wav.to(device)

            # 2) mono
            if wav.size(0) > 1:
                wav = wav.mean(dim=0, keepdim=True)
            else:
                wav = wav  # [1, T]

            # 3) resample if needed (like MAESTRO builder)
            if int(sr) != int(args.sample_rate):
                resamp = Resample(orig_freq=int(sr), new_freq=int(args.sample_rate)).to(
                    device
                )
                wav = resamp(wav)

            # 4) to 1D, clamp to [-1,1] (prevents spectrogram assert)
            wav = wav.squeeze(0)
            wav = torch.clamp(wav, -1.0, 1.0).contiguous()

            # 5) write group "<gid>" like MAESTRO
            grp = h5.create_group(str(gid))
            grp.create_dataset(
                "audio", data=wav.cpu().numpy(), dtype="float32"
            )  # no compression to match MAESTRO
            grp.create_dataset("path", data=path.encode("utf-8"))
            grp.create_dataset("sample_rate", data=int(args.sample_rate))
            grp.create_dataset(
                "duration", data=float(wav.numel() / float(args.sample_rate))
            )
            n += 1

    print(f"Done: Wrote {n} audio groups to {out_h5}")


if __name__ == "__main__":
    main()
