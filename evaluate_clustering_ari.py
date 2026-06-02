#!/usr/bin/env python3
"""
F. Clustering ARI on frozen Qwen3-Embedding-0.6B node embeddings vs. labels.

Fills S8Lm D2(i):
    "Clustering ARI vs. ground-truth labels: [TODO]"

Loads the dataset's pre-computed feature file `{ds}_features.pt` (same one the
main pipeline uses for K-Means / anchor selection / diversity score), runs
K-Means with K = num_classes, and reports ARI + NMI + Acc against y.

Usage:
    python evaluate_clustering_ari.py --datasets citeseer
    python evaluate_clustering_ari.py --datasets citeseer texas wisconsin cora
"""

import argparse
import os

import torch
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
)


def cluster_accuracy(y_true, y_pred):
    """Hungarian-matched cluster accuracy (best label permutation)."""
    from scipy.optimize import linear_sum_assignment
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    D = max(y_pred.max(), y_true.max()) + 1
    cost = np.zeros((D, D), dtype=np.int64)
    for i in range(y_true.size):
        cost[y_pred[i], y_true[i]] += 1
    row, col = linear_sum_assignment(cost.max() - cost)
    return cost[row, col].sum() / y_true.size


def evaluate(dataset, data_root="datasets", n_init=10, seed=42, use_minibatch=False):
    ds_dir = os.path.join(data_root, dataset)

    d = torch.load(os.path.join(ds_dir, f"{dataset}.pt"), weights_only=False)
    labels = d["y"]
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    labels = labels.astype(int)
    K = int(labels.max()) + 1

    feat_path = os.path.join(ds_dir, f"{dataset}_features.pt")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(
            f"{feat_path} not found — generate via main_stage1 first."
        )
    features = torch.load(feat_path, weights_only=False)
    if torch.is_tensor(features):
        features = features.cpu().numpy()
    features = features.astype(np.float32)

    KM = MiniBatchKMeans if use_minibatch else KMeans
    km = KM(n_clusters=K, n_init=n_init, random_state=seed)
    pred = km.fit_predict(features)

    return {
        "n_nodes": int(features.shape[0]),
        "dim": int(features.shape[1]),
        "K": K,
        "ARI": float(adjusted_rand_score(labels, pred)),
        "NMI": float(normalized_mutual_info_score(labels, pred)),
        "ACC": float(cluster_accuracy(labels, pred)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["citeseer"])
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_init", type=int, default=10)
    ap.add_argument("--minibatch", action="store_true")
    args = ap.parse_args()

    print(f"{'dataset':>12s}  {'N':>6s}  {'D':>5s}  {'K':>3s}  {'ARI':>7s}  {'NMI':>7s}  {'ACC':>7s}")
    for ds in args.datasets:
        m = evaluate(ds, args.data_root, args.n_init, args.seed, args.minibatch)
        print(f"{ds:>12s}  {m['n_nodes']:>6d}  {m['dim']:>5d}  {m['K']:>3d}  "
              f"{m['ARI']:>7.4f}  {m['NMI']:>7.4f}  {m['ACC']:>7.4f}")


if __name__ == "__main__":
    main()
