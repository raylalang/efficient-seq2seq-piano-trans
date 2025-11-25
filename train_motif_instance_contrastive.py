import os
import argparse
from typing import List, Tuple, Iterable

import numpy as np
import pandas as pd
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm


class MotifInstanceSequenceDataset(Dataset):
    """
    One item = one motif instance sequence:
        x : [L_i, D]
        y : label (instance or class)
    Ragged sequences encoded via (X_all, idx) where:
        X_all: [N_tokens_total, D]
        idx:   [N_instances+1], idx[i]: start, idx[i+1]: end
    """

    def __init__(
        self,
        emb_path: str,
        idx_path: str,
        meta_path: str,
        label_col: str = "motif_class_id",
        min_count: int = 2,
        min_len: int = 1,
        max_len: int = None,
    ):
        print(f"[dataset] loading emb from {emb_path}")
        print(f"[dataset] loading idx from  {idx_path}")
        print(f"[dataset] loading meta from {meta_path}")

        self.X_all = np.load(emb_path)  # [N_tokens_total, D]
        self.idx = np.load(idx_path)  # [N_instances+1]
        self.meta = pd.read_csv(meta_path)

        assert self.idx.ndim == 1
        assert (
            self.idx.size == len(self.meta) + 1
        ), "idx length must be N_instances+1, meta must have one row per instance"
        assert self.X_all.ndim == 2

        N_instances = self.idx.size - 1
        print(
            f"[dataset] N_instances(raw)={N_instances}, tokens_total={self.X_all.shape[0]}"
        )

        # Raw labels
        if label_col not in self.meta.columns:
            raise ValueError(f"{label_col} not in instances_meta.csv")
        labels_raw = self.meta[label_col].to_numpy()

        # Basic length filter
        lengths = self.idx[1:] - self.idx[:-1]
        valid_len = lengths >= min_len

        # Basic label validity filter (-1 means "no label")
        if np.issubdtype(labels_raw.dtype, np.number):
            valid_label = labels_raw != -1
        else:
            valid_label = labels_raw != "-1"

        basic_valid = valid_len & valid_label
        keep_indices = np.nonzero(basic_valid)[0]
        if keep_indices.size == 0:
            raise RuntimeError("[dataset] no instances after basic filtering.")

        # Rebuild once after basic filtering (length + label != -1)
        new_idx_list = [0]
        new_meta_rows = []
        new_labels_raw = []
        new_X_list: List[np.ndarray] = []
        for i in keep_indices:
            s = int(self.idx[i])
            e = int(self.idx[i + 1])
            seq = self.X_all[s:e, :]
            if max_len is not None and seq.shape[0] > max_len:
                seq = seq[:max_len, :]
            L = seq.shape[0]
            if L < min_len:
                continue
            new_X_list.append(seq.astype(np.float32))
            new_idx_list.append(new_idx_list[-1] + L)
            new_meta_rows.append(self.meta.iloc[i].to_dict())
            new_labels_raw.append(labels_raw[i])

        if not new_X_list:
            raise RuntimeError(
                "[dataset] all sequences discarded after length/max_len filtering."
            )

        self.X_all = np.concatenate(new_X_list, axis=0)
        self.idx = np.asarray(new_idx_list, dtype=np.int64)
        self.meta = pd.DataFrame(new_meta_rows)
        labels_raw = np.asarray(new_labels_raw)

        N_instances = self.idx.size - 1
        lengths = self.idx[1:] - self.idx[:-1]
        print(
            f"[dataset] after length filtering: N_instances={N_instances}, tokens_total={self.X_all.shape[0]}"
        )
        print(
            f"[dataset] length stats: min={lengths.min()}, max={lengths.max()}, mean={lengths.mean():.2f}"
        )

        # Label frequency filter (min_count)
        uniq = np.unique(labels_raw)
        counts = {u: (labels_raw == u).sum() for u in uniq}
        keep_labels = [u for u in uniq if counts[u] >= min_count]
        keep_set = set(keep_labels)

        print(f"[dataset] unique raw labels={len(uniq)}")
        print(f"[dataset] labels kept (>= {min_count} instances)={len(keep_labels)}")

        label_freq_mask = np.array([l in keep_set for l in labels_raw])
        if not label_freq_mask.any():
            raise RuntimeError(f"[dataset] no labels with >= {min_count} instances.")

        # Final rebuild after label frequency filter
        final_idx_list = [0]
        final_meta_rows = []
        final_labels_raw = []
        final_X_list: List[np.ndarray] = []
        for i, keep in enumerate(label_freq_mask):
            if not keep:
                continue
            s = int(self.idx[i])
            e = int(self.idx[i + 1])
            seq = self.X_all[s:e, :]
            final_X_list.append(seq)
            final_idx_list.append(final_idx_list[-1] + seq.shape[0])
            final_meta_rows.append(self.meta.iloc[i].to_dict())
            final_labels_raw.append(labels_raw[i])

        self.X_all = np.concatenate(final_X_list, axis=0)
        self.idx = np.asarray(final_idx_list, dtype=np.int64)
        self.meta = pd.DataFrame(final_meta_rows)
        labels_raw = np.asarray(final_labels_raw)

        uniq = np.unique(labels_raw)
        label_map = {u: i for i, u in enumerate(uniq)}
        self.labels = np.array([label_map[u] for u in labels_raw], dtype=np.int64)

        print(
            f"[dataset] final: N_instances={self.idx.size-1}, tokens_total={self.X_all.shape[0]}"
        )
        print(
            f"[dataset] label_col={label_col}, K={len(uniq)} labels (min_count={min_count})"
        )

        self.label_map = label_map

        # --------- piece_key for piece-aware batching ---------
        # Prefer explicit column if it exists; otherwise derive from midi_path or audio_name.
        if "piece_key" in self.meta.columns:
            self.piece_keys = self.meta["piece_key"].astype(str).tolist()
        elif "midi_path" in self.meta.columns:

            def piece_from_midi(p: str) -> str:
                base = os.path.basename(str(p))
                stem, _ = os.path.splitext(base)
                return stem.rsplit("_", 1)[0] if "_" in stem else stem

            self.piece_keys = [
                piece_from_midi(p) for p in self.meta["midi_path"].astype(str).tolist()
            ]
        elif "audio_name" in self.meta.columns:

            def piece_from_audio(a: str) -> str:
                stem, _ = os.path.splitext(str(a))
                return stem.rsplit("_", 1)[0] if "_" in stem else stem

            self.piece_keys = [
                piece_from_audio(a)
                for a in self.meta["audio_name"].astype(str).tolist()
            ]
        else:
            # Fallback: everything is one "piece"
            self.piece_keys = ["global"] * (self.idx.size - 1)

        # quick piece stats
        piece_counts = pd.Series(self.piece_keys).value_counts()
        print(f"[dataset] unique pieces={piece_counts.size}")
        print("[dataset] piece instance counts (top 10):")
        print(piece_counts.head(10))

    def __len__(self) -> int:
        return self.idx.size - 1

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = int(self.idx[i])
        e = int(self.idx[i + 1])
        x = torch.from_numpy(self.X_all[s:e, :]).float()  # [L_i, D]
        y = torch.tensor(self.labels[i], dtype=torch.long)
        return x, y


def collate_sequences(batch):
    """
    batch: list of (x_i, y_i)
        x_i: [L_i, D]
    Returns:
        X_padded: [B, L_max, D]
        lengths:  [B]
        y:        [B]
    """
    xs, ys = zip(*batch)
    lengths = torch.tensor([x.size(0) for x in xs], dtype=torch.long)
    B = len(xs)
    D = xs[0].size(1)
    L_max = int(lengths.max().item())

    X_padded = torch.zeros(B, L_max, D, dtype=torch.float32)
    for i, x in enumerate(xs):
        L = x.size(0)
        X_padded[i, :L, :] = x

    y = torch.stack(ys, dim=0)
    return X_padded, lengths, y


class MotifInstanceEncoder(nn.Module):
    """
    Order-preserving encoder for motif instance sequences.
    No mean/max pooling; final GRU state is used as embedding.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256, proj_dim: int = 128):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.proj = nn.Linear(hidden_dim, proj_dim)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L_max, D]
        lengths: [B]
        """
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, h_n = self.rnn(packed)  # h_n: [1, B, H]
        h = h_n[-1]  # [B, H]
        z = self.proj(h)
        z = nn.functional.normalize(z, dim=-1)
        return z


def supervised_nt_xent(z: torch.Tensor, y: torch.Tensor, temperature: float = 0.07):
    """
    Supervised InfoNCE (NT-Xent) using labels as identity.
    z: [B, D], already L2-normalized
    y: [B] int labels
    """
    B, D = z.shape
    sim = torch.matmul(z, z.T) / temperature  # [B, B]
    mask_eye = torch.eye(B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask_eye, -1e9)

    labels_eq = y.unsqueeze(0) == y.unsqueeze(1)  # [B, B]
    labels_eq = labels_eq & (~mask_eye)

    log_prob = torch.log_softmax(sim, dim=1)  # [B, B]

    pos_mask = labels_eq.float()
    pos_per_sample = pos_mask.sum(dim=1)  # [B]
    valid = pos_per_sample > 0
    if valid.sum() == 0:
        return torch.zeros((), device=z.device)

    log_prob_pos = (log_prob * pos_mask).sum(dim=1)
    log_prob_pos = log_prob_pos[valid]
    pos_per_sample = pos_per_sample[valid]

    loss = -(log_prob_pos / pos_per_sample).mean()
    return loss


class PieceBatchSampler(Sampler[List[int]]):
    """
    Batch sampler that ensures each batch contains instances from exactly one piece
    (but potentially multiple performances of that piece).
    """

    def __init__(
        self,
        piece_keys: List[str],
        batch_size: int,
        drop_last: bool = True,
    ):
        self.batch_size = batch_size
        self.drop_last = drop_last

        by_piece = {}
        for idx, pk in enumerate(piece_keys):
            by_piece.setdefault(pk, []).append(idx)
        self.by_piece = by_piece

        # precompute approx length
        n_batches = 0
        for pk, idxs in self.by_piece.items():
            n_full = len(idxs) // self.batch_size
            if n_full > 0:
                n_batches += n_full
            if (len(idxs) % self.batch_size != 0) and (not self.drop_last):
                n_batches += 1
        self._len = n_batches

        print(
            f"[sampler] pieces={len(self.by_piece)}, est_batches_per_epoch={self._len}"
        )

    def __len__(self) -> int:
        return self._len

    def __iter__(self) -> Iterable[List[int]]:
        pieces = list(self.by_piece.keys())
        random.shuffle(pieces)

        for pk in pieces:
            idxs = self.by_piece[pk][:]
            random.shuffle(idxs)
            for i in range(0, len(idxs), self.batch_size):
                batch = idxs[i : i + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch


@torch.no_grad()
def eval_retrieval(
    model,
    ds: MotifInstanceSequenceDataset,
    device: str = "cuda",
    k: int = 10,
    n_queries: int = 1000,
):
    print("[eval] computing instance embeddings for retrieval sanity check...")
    model.eval()
    X_all = torch.from_numpy(ds.X_all).float().to(device)
    idx = ds.idx
    labels = torch.from_numpy(ds.labels).long().to(device)

    N = idx.size - 1

    emb_list = []
    for i in tqdm(range(N), desc="[eval] encode instances", ncols=120):
        s = int(idx[i])
        e = int(idx[i + 1])
        seq = X_all[s:e, :].unsqueeze(0)  # [1, L_i, D]
        lengths = torch.tensor([e - s], dtype=torch.long, device=device)
        z = model(seq, lengths)  # [1, H]
        emb_list.append(z.cpu())
    Z = torch.cat(emb_list, dim=0).to(device)  # [N, H]
    Z = nn.functional.normalize(Z, dim=-1)

    n_queries = min(n_queries, N)
    perm = torch.randperm(N)[:n_queries]
    Z_q = Z[perm]  # [Q, H]
    y_q = labels[perm]

    sim = Z_q @ Z.T  # [Q, N]
    for i, gi in enumerate(perm):
        sim[i, gi] = -1e9  # exclude self

    topk_idx = sim.topk(k, dim=1).indices  # [Q, k]
    y_topk = labels[topk_idx]
    matches = y_topk == y_q.unsqueeze(1)

    top1_acc = matches[:, 0].float().mean().item()
    recall_k = matches.any(dim=1).float().mean().item()

    print(f"[retrieval] top-1 acc={top1_acc:.3f}, recall@{k}={recall_k:.3f}")
    return top1_acc, recall_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="instances_X.npy")
    ap.add_argument("--idx", required=True, help="instances_idx.npy")
    ap.add_argument("--meta", required=True, help="instances_meta.csv")
    ap.add_argument(
        "--label_col",
        default="motif_class_id",
        help="Which column to treat as identity label (e.g. motif_class_id)",
    )
    ap.add_argument("--min_count", type=int, default=2, help="Min sequences per label")
    ap.add_argument("--min_len", type=int, default=4, help="Min tokens per sequence")
    ap.add_argument(
        "--max_len", type=int, default=None, help="Optional max tokens per sequence"
    )
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for model checkpoint",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("[main] args:", args)

    ds = MotifInstanceSequenceDataset(
        emb_path=args.emb,
        idx_path=args.idx,
        meta_path=args.meta,
        label_col=args.label_col,
        min_count=args.min_count,
        min_len=args.min_len,
        max_len=args.max_len,
    )

    print(
        f"[main] dataset summary: N_instances={len(ds)}, "
        f"K_labels={len(ds.label_map)}, "
        f"unique_pieces={len(set(ds.piece_keys))}"
    )

    sampler = PieceBatchSampler(
        piece_keys=ds.piece_keys,
        batch_size=args.batch_size,
        drop_last=True,
    )

    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=collate_sequences,
    )

    in_dim = ds.X_all.shape[1]
    device = torch.device(args.device)
    print(f"[main] in_dim={in_dim}, device={device}")
    print(f"[main] batches_per_epoch≈{len(loader)} (piece-aware sampler)")

    model = MotifInstanceEncoder(in_dim=in_dim, hidden_dim=256, proj_dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        n_steps = 0

        pbar = tqdm(loader, desc=f"[epoch {epoch+1}/{args.epochs}]", ncols=120)
        for X, lengths, y in pbar:
            X = X.to(device)
            lengths = lengths.to(device)
            y = y.to(device)

            z = model(X, lengths)
            loss = supervised_nt_xent(z, y, temperature=args.temperature)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            n_steps += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / max(1, n_steps)
        print(f"[epoch {epoch+1:03d}] avg_loss={avg_loss:.4f}")

    eval_retrieval(model, ds, device=device, k=10, n_queries=1000)

    ckpt_path = os.path.join(args.out_dir, "motif_embedding.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": in_dim,
            "hidden_dim": 256,
            "proj_dim": 128,
            "label_map": ds.label_map,
        },
        ckpt_path,
    )
    print(f"[save] contrastive model saved to: {ckpt_path}")


if __name__ == "__main__":
    main()
