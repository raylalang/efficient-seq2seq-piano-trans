import os
import argparse
from typing import List, Tuple, Optional, Dict
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn


# ========= Dataset =========


class MotifInstanceSequenceDataset:
    """
    One item = one motif instance sequence:
        X_all: [N_tokens_total, D]
        idx:   [N_instances+1], idx[i]: start, idx[i+1]: end
        meta:  one row per instance

    We do not construct a PyTorch Dataset here; we just hold everything in memory
    and provide convenient access structures for evaluation.
    """

    def __init__(
        self,
        emb_path: str,
        idx_path: str,
        meta_path: str,
        label_col: str = "motif_class_id",
        min_count: int = 2,
        min_len: int = 1,
        max_len: Optional[int] = None,
    ):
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
            f"[dataset] (raw) N_instances={N_instances}, tokens_total={self.X_all.shape[0]}"
        )

        # ----- raw labels -----
        if label_col not in self.meta.columns:
            raise ValueError(f"{label_col} not in instances_meta.csv")
        labels_raw = self.meta[label_col].to_numpy()

        # ----- length filter -----
        lengths = self.idx[1:] - self.idx[:-1]
        valid_len = lengths >= min_len

        # ----- label validity filter (-1 means 'no label') -----
        if np.issubdtype(labels_raw.dtype, np.number):
            valid_label = labels_raw != -1
        else:
            valid_label = labels_raw != "-1"

        basic_valid = valid_len & valid_label
        keep_indices = np.nonzero(basic_valid)[0]
        if keep_indices.size == 0:
            raise RuntimeError("[dataset] no instances after basic filtering.")

        # Rebuild once (length + label != -1 + max_len)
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
            f"[dataset] after length filtering: N_instances={N_instances}, "
            f"tokens_total={self.X_all.shape[0]}"
        )
        print(
            f"[dataset] length stats: min={lengths.min()}, max={lengths.max()}, "
            f"mean={lengths.mean():.2f}"
        )

        # ----- label frequency filter (min_count) -----
        uniq = np.unique(labels_raw)
        counts = {u: (labels_raw == u).sum() for u in uniq}
        keep_labels = [u for u in uniq if counts[u] >= min_count]
        keep_set = set(keep_labels)

        label_freq_mask = np.array([l in keep_set for l in labels_raw])
        if not label_freq_mask.any():
            raise RuntimeError(f"[dataset] no labels with >= {min_count} instances.")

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
            f"[dataset] final: N_instances={self.idx.size-1}, "
            f"tokens_total={self.X_all.shape[0]}"
        )
        print(
            f"[dataset] label_col={label_col}, K={len(uniq)} labels (min_count={min_count})"
        )

        self.label_map = label_map

        # performance key for same-performance retrieval & grouping
        if "midi_path" in self.meta.columns:
            self.perf_keys = self.meta["midi_path"].astype(str).tolist()
        elif "audio_name" in self.meta.columns:
            self.perf_keys = self.meta["audio_name"].astype(str).tolist()
        else:
            self.perf_keys = ["global"] * (self.idx.size - 1)

        perf_counts = pd.Series(self.perf_keys).value_counts()
        print(f"[dataset] unique performances={perf_counts.size}")
        print("[dataset] performance instance counts (top 10):")
        print(perf_counts.head(10))


# ========= Model (must match training script) =========


class MotifInstanceEncoder(nn.Module):
    """
    Same as training: order-preserving GRU encoder.
    Uses final hidden state as sequence embedding.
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
        _, h_n = self.rnn(packed)  # [1, B, H]
        h = h_n[-1]  # [B, H]
        z = self.proj(h)
        z = nn.functional.normalize(z, dim=-1)
        return z


# ========= Helpers: encoding & indexing =========


@torch.no_grad()
def encode_all_instances(
    model: nn.Module,
    ds: MotifInstanceSequenceDataset,
    device: torch.device,
):
    """
    Encode all motif instance sequences into embeddings.
    Returns:
        Z: [N, D]
        labels: tensor [N]
        perf_keys: list[str]
        perf_to_indices: dict perf_key -> list of global indices
        perf_to_gt_motifs: dict perf_key -> list of ground-truth motif groups
                           (each group is list[global_idx], all with same label)
    """
    model.eval()
    X_all = torch.from_numpy(ds.X_all).float().to(device)
    idx = ds.idx
    labels = torch.from_numpy(ds.labels).long().to(device)
    perf_keys = ds.perf_keys

    N = idx.size - 1
    print(f"[encode] computing embeddings for {N} instances...")

    emb_list = []
    for i in tqdm(range(N), desc="[encode] instances"):
        s = int(idx[i])
        e = int(idx[i + 1])
        seq = X_all[s:e, :].unsqueeze(0)  # [1, L_i, D]
        lengths = torch.tensor([e - s], dtype=torch.long, device=device)
        z = model(seq, lengths)  # [1, H]
        emb_list.append(z.cpu())

    Z = torch.cat(emb_list, dim=0).to(device)  # [N, H]
    Z = nn.functional.normalize(Z, dim=-1)

    # perf -> indices
    perf_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, pk in enumerate(perf_keys):
        perf_to_indices[pk].append(i)

    # perf -> ground-truth motif groups (per label)
    perf_to_gt_motifs: Dict[str, List[List[int]]] = {}
    for pk, idxs in perf_to_indices.items():
        by_label: Dict[int, List[int]] = defaultdict(list)
        for i in idxs:
            lab = int(labels[i].item())
            by_label[lab].append(i)
        # each value in by_label is a GT motif group
        perf_to_gt_motifs[pk] = list(by_label.values())

    print(
        f"[encode] total GT motif groups: {sum(len(v) for v in perf_to_gt_motifs.values())}"
    )
    return Z, labels, perf_keys, perf_to_indices, perf_to_gt_motifs


# ========= Build predicted groups via thresholded graph =========


def build_predicted_groups(
    Z: torch.Tensor,
    perf_to_indices: Dict[str, List[int]],
    sim_threshold: float,
    device: torch.device,
) -> Dict[str, List[List[int]]]:
    """
    For each performance, build a similarity graph over its instances
    using cosine similarity on Z and threshold sim_threshold.
    Predicted motif groups = connected components in this graph.

    Returns:
        perf_to_clusters: dict perf_key -> list of clusters
                          each cluster is list[global_idx]
    """
    thr = float(sim_threshold)
    perf_to_clusters: Dict[str, List[List[int]]] = {}

    print(f"[clusters] building predicted groups at threshold={thr:.3f}")
    for pk, idxs in tqdm(perf_to_indices.items(), desc="[clusters] performances"):
        if len(idxs) == 0:
            perf_to_clusters[pk] = []
            continue
        if len(idxs) == 1:
            perf_to_clusters[pk] = [list(idxs)]
            continue

        idxs_tensor = torch.tensor(idxs, dtype=torch.long, device=device)
        emb = Z[idxs_tensor]  # [M, D]
        # similarity matrix
        sim = emb @ emb.T  # [M, M]
        sim.fill_diagonal_(-1.0)  # ignore self; everything else in [-1,1]

        adj = (sim >= thr).cpu().numpy().astype(bool)  # [M,M]
        M = adj.shape[0]
        visited = np.zeros(M, dtype=bool)
        clusters_local: List[List[int]] = []

        for i in range(M):
            if visited[i]:
                continue
            # BFS/DFS
            stack = [i]
            visited[i] = True
            comp = [i]
            while stack:
                u = stack.pop()
                neighbors = np.nonzero(adj[u])[0]
                for v in neighbors:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)
                        comp.append(v)
            # map local indices back to global
            clusters_local.append([idxs[j] for j in comp])

        perf_to_clusters[pk] = clusters_local

    total_clusters = sum(len(v) for v in perf_to_clusters.values())
    print(f"[clusters] total predicted groups: {total_clusters}")
    return perf_to_clusters


# ========= Establishment-style group metrics =========


def compute_establishment_metrics(
    perf_to_gt_motifs: Dict[str, List[List[int]]],
    perf_to_clusters: Dict[str, List[List[int]]],
) -> Tuple[float, float, float]:
    """
    Approximate establishment metrics in the style of P_est / R_est / F_est
    using overlap between:
        - GT motif groups (per performance, per class)
        - predicted groups (clusters from similarity graph)

    For motifs within a given performance pk:
        S_est(g, c) = |g ∩ c| / max(|g|, |c|)
    Then globally:
        P_est = mean over predicted groups of max_g S_est(g,c)
        R_est = mean over GT groups of max_c S_est(g,c)
    """
    sum_P = 0.0
    n_pred = 0
    sum_R = 0.0
    n_gt = 0

    for pk, gt_groups in perf_to_gt_motifs.items():
        clusters = perf_to_clusters.get(pk, [])

        # convert to sets for fast intersection
        gt_sets = [set(g) for g in gt_groups]
        cl_sets = [set(c) for c in clusters]

        # ----- P_est contribution: predicted groups -> GT -----
        for c_set in cl_sets:
            if not c_set:
                continue
            best = 0.0
            for g_set in gt_sets:
                if not g_set:
                    continue
                inter = len(c_set & g_set)
                if inter == 0:
                    continue
                denom = max(len(c_set), len(g_set))
                s = inter / float(denom)
                if s > best:
                    best = s
            sum_P += best
            n_pred += 1

        # ----- R_est contribution: GT groups -> predicted -----
        for g_set in gt_sets:
            if not g_set:
                continue
            best = 0.0
            for c_set in cl_sets:
                if not c_set:
                    continue
                inter = len(c_set & g_set)
                if inter == 0:
                    continue
                denom = max(len(c_set), len(g_set))
                s = inter / float(denom)
                if s > best:
                    best = s
            sum_R += best
            n_gt += 1

    P_est = sum_P / max(1, n_pred)
    R_est = sum_R / max(1, n_gt)
    if (P_est + R_est) > 0:
        F_est = 2 * P_est * R_est / (P_est + R_est)
    else:
        F_est = 0.0

    return P_est, R_est, F_est


# ========= Occurrence-level retrieval metrics =========


@torch.no_grad()
def eval_retrieval_same_performance_thresholded(
    Z: torch.Tensor,
    labels: torch.Tensor,
    perf_keys: List[str],
    perf_to_indices: Dict[str, List[int]],
    sim_threshold: float,
    k_candidates: int = 100,
    n_queries: int = 1000,
):
    """
    Retrieval on *occurrences*:
      - Candidate pool restricted to SAME PERFORMANCE as the query.
      - For each query:
          * compute similarity to all candidates in same performance
          * take top k_candidates
          * keep only neighbors with sim >= sim_threshold
      - Evaluate precision/recall/F1 w.r.t same-class neighbors in same performance.

    Returns dict with:
        any_hit_frac, macro_precision, macro_recall, macro_f1, top1_acc
    """
    thr = float(sim_threshold)
    N = Z.size(0)

    # group indices by performance
    # (perf_to_indices is already given)
    # build list of valid query indices: must have at least one same-class neighbor
    # in the same performance
    valid_queries: List[int] = []
    for pk, idxs in perf_to_indices.items():
        if len(idxs) < 2:
            continue
        # label -> indices within this performance
        perflab_to_indices: Dict[int, List[int]] = defaultdict(list)
        for i in idxs:
            lab = int(labels[i].item())
            perflab_to_indices[lab].append(i)
        for lab, lab_idxs in perflab_to_indices.items():
            if len(lab_idxs) < 2:
                continue
            valid_queries.extend(lab_idxs)

    if not valid_queries:
        print("[occ] no valid queries with same-performance positives; aborting.")
        return {
            "any_hit_frac": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "top1_acc": 0.0,
        }

    valid_queries = sorted(set(valid_queries))
    if len(valid_queries) > n_queries:
        perm = torch.randperm(len(valid_queries))
        valid_queries = [valid_queries[i] for i in perm[:n_queries].tolist()]
    n_queries = len(valid_queries)

    print(
        f"[occ] sim_threshold={thr:.3f}, k_candidates={k_candidates}, "
        f"n_queries={n_queries}"
    )

    sum_prec = 0.0
    sum_rec = 0.0
    n_prec = 0
    n_rec = 0
    num_queries_with_any_hit = 0
    num_retrieved_total = 0
    num_tp_total = 0
    num_gt_total = 0

    top1_correct = 0

    for qi in tqdm(valid_queries, desc="[occ] queries"):
        qi = int(qi)
        pk = perf_keys[qi]
        y_q = int(labels[qi].item())

        cand_all = perf_to_indices[pk]
        cand = [j for j in cand_all if j != qi]
        if not cand:
            continue

        z_q = Z[qi : qi + 1]  # [1, D]
        z_cand = Z[cand]  # [C, D]
        sims = (z_q @ z_cand.T).squeeze(0)  # [C]

        k_eff = min(k_candidates, sims.size(0))
        vals, idx_top = torch.topk(sims, k=k_eff)
        sims_top = vals.cpu().numpy()
        cand_top = [cand[int(i)] for i in idx_top.cpu().tolist()]

        # top-1 accuracy (ignoring threshold)
        if k_eff > 0:
            top1 = cand_top[0]
            if int(labels[top1].item()) == y_q:
                top1_correct += 1

        # apply threshold
        keep_mask = sims_top >= thr
        retrieved = [cand_top[i] for i, m in enumerate(keep_mask) if m]

        gt = [j for j in cand_all if (j != qi) and (int(labels[j].item()) == y_q)]

        gt_set = set(gt)
        ret_set = set(retrieved)
        tp_set = gt_set & ret_set

        num_gt = len(gt_set)
        num_ret = len(ret_set)
        num_tp = len(tp_set)

        num_gt_total += num_gt
        num_retrieved_total += num_ret
        num_tp_total += num_tp

        if num_ret > 0:
            prec_q = num_tp / num_ret
            sum_prec += prec_q
            n_prec += 1

        if num_gt > 0:
            rec_q = num_tp / num_gt
            sum_rec += rec_q
            n_rec += 1

        if num_tp > 0:
            num_queries_with_any_hit += 1

    avg_prec = sum_prec / max(1, n_prec)
    avg_rec = sum_rec / max(1, n_rec)
    if (avg_prec + avg_rec) > 0:
        f1 = 2 * avg_prec * avg_rec / (avg_prec + avg_rec)
    else:
        f1 = 0.0

    top1_acc = top1_correct / n_queries

    print("========== SAME-PERFORMANCE OCCURRENCE RETRIEVAL ==========")
    print(f"[occ] queries used:                {n_queries}")
    print(
        f"[occ] queries with any hit ≥thr:   {num_queries_with_any_hit} "
        f"({num_queries_with_any_hit / n_queries:.3f})"
    )
    print(f"[occ] total GT positives:          {num_gt_total}")
    print(f"[occ] total retrieved ≥thr:        {num_retrieved_total}")
    print(f"[occ] total true positives:        {num_tp_total}")
    print(f"[occ] macro-precision:             {avg_prec:.3f}")
    print(f"[occ] macro-recall:                {avg_rec:.3f}")
    print(f"[occ] macro-F1:                    {f1:.3f}")
    print(f"[occ] same-performance top-1 acc:  {top1_acc:.3f}")

    return {
        "any_hit_frac": num_queries_with_any_hit / n_queries,
        "macro_precision": avg_prec,
        "macro_recall": avg_rec,
        "macro_f1": f1,
        "top1_acc": top1_acc,
    }


# ========= Main: grid over thresholds =========


def parse_float_list(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    # test set
    ap.add_argument("--emb", required=True, help="instances_X_test.npy")
    ap.add_argument("--idx", required=True, help="instances_idx_test.npy")
    ap.add_argument("--meta", required=True, help="instances_meta_test.csv")

    # contrastive model ckpt
    ap.add_argument("--ckpt", required=True, help="motif_instance_contrastive.pt")

    # labels / filtering
    ap.add_argument(
        "--label_col",
        default="motif_class_id",
        help="Which column to treat as identity label",
    )
    ap.add_argument("--min_count", type=int, default=2, help="Min sequences per label")
    ap.add_argument("--min_len", type=int, default=4, help="Min tokens per sequence")
    ap.add_argument(
        "--max_len", type=int, default=None, help="Optional max tokens per sequence"
    )

    # retrieval params
    ap.add_argument(
        "--k_candidates",
        type=int,
        default=100,
        help="Number of nearest neighbors to consider before thresholding",
    )
    ap.add_argument("--n_queries", type=int, default=1000)

    # grid of thresholds
    ap.add_argument(
        "--thr_list",
        type=str,
        default="0.1,0.2,0.3,0.4,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9",
        help="Comma-separated list of similarity thresholds to evaluate, "
        "e.g. '0.6,0.7,0.8'",
    )

    ap.add_argument("--device", type=str, default="cuda")

    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("========== LOAD TEST DATASET ==========")
    ds_test = MotifInstanceSequenceDataset(
        emb_path=args.emb,
        idx_path=args.idx,
        meta_path=args.meta,
        label_col=args.label_col,
        min_count=args.min_count,
        min_len=args.min_len,
        max_len=args.max_len,
    )

    print("========== LOAD CONTRASTIVE MODEL ==========")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    in_dim = ckpt.get("in_dim")
    hidden_dim = ckpt.get("hidden_dim", 256)
    proj_dim = ckpt.get("proj_dim", 128)

    model = MotifInstanceEncoder(
        in_dim=in_dim, hidden_dim=hidden_dim, proj_dim=proj_dim
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"[ckpt] loaded from {args.ckpt}")

    print("========== ENCODE TEST INSTANCES ==========")
    Z, labels, perf_keys, perf_to_indices, perf_to_gt_motifs = encode_all_instances(
        model, ds_test, device
    )

    thresholds = parse_float_list(args.thr_list)
    results = []

    for thr in thresholds:
        print("\n==============================================")
        print(f"=== EVALUATING THRESHOLD {thr:.3f} ===")

        # predicted motif groups (clusters)
        perf_to_clusters = build_predicted_groups(
            Z, perf_to_indices, sim_threshold=thr, device=device
        )

        # establishment-style metrics
        P_est, R_est, F_est = compute_establishment_metrics(
            perf_to_gt_motifs, perf_to_clusters
        )
        print("========== ESTABLISHMENT-STYLE METRICS ==========")
        print(f"[est] P_est={P_est:.3f}, R_est={R_est:.3f}, F_est={F_est:.3f}")

        # occurrence-level retrieval metrics
        occ_metrics = eval_retrieval_same_performance_thresholded(
            Z,
            labels,
            perf_keys,
            perf_to_indices,
            sim_threshold=thr,
            k_candidates=args.k_candidates,
            n_queries=args.n_queries,
        )

        results.append(
            dict(
                thr=thr,
                P_est=P_est,
                R_est=R_est,
                F_est=F_est,
                any_hit=occ_metrics["any_hit_frac"],
                P_occ=occ_metrics["macro_precision"],
                R_occ=occ_metrics["macro_recall"],
                F_occ=occ_metrics["macro_f1"],
                top1=occ_metrics["top1_acc"],
            )
        )

    # summary table
    print("\n========== GRID SUMMARY TABLE ==========")
    print("  thr | P_est | R_est | F_est | any_hit | P_occ | R_occ | F_occ |  top1")
    print("-----------------------------------------------------------------------")
    for r in results:
        print(
            f"{r['thr']:4.3f} | "
            f"{r['P_est']:5.3f} | {r['R_est']:5.3f} | {r['F_est']:5.3f} | "
            f"{r['any_hit']:7.3f} | "
            f"{r['P_occ']:5.3f} | {r['R_occ']:5.3f} | {r['F_occ']:5.3f} | "
            f"{r['top1']:5.3f}"
        )


if __name__ == "__main__":
    main()
