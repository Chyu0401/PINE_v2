#!/usr/bin/env python3
"""
G. Diversity-score (Eq. 3) AUC against ground-truth label-transition.

Fills S8Lm D3(a):
    "Eq.~3 vs. ground-truth boundary crossings: AUC [TODO]"

For each sampled path, the JSON files already store both `labels` and
`diversity_score`. We build a per-path binary target:
    y = 1  iff path contains at least one label transition
        0  otherwise
and treat `diversity_score` as the score. AUC = how well Eq.3 ranks
boundary-crossing paths above coherent ones (chance = 0.5).

Optional secondary metric: # transitions in the path treated as a graded
target -> Spearman correlation (rank-based).

Usage:
    python evaluate_diversity_auc.py --dataset citeseer --anchors 53 --cuttoff 0.01
    python evaluate_diversity_auc.py --dataset citeseer --anchors 53 --cuttoff 0.01 \
        --extra_files datasets/citeseer/citeseer_low_diversity_paths_318_0.02.json
"""

import argparse
import json
import os

import torch
import numpy as np
from sklearn.metrics import roc_auc_score


def _load_paths(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["results"] if isinstance(data, dict) and "results" in data else data


def evaluate(records):
    y_bin, n_trans, scores = [], [], []
    for r in records:
        labels = r.get("labels") or []
        score = r.get("diversity_score")
        if len(labels) < 2 or score is None:
            continue
        t = sum(1 for i in range(len(labels) - 1) if labels[i] != labels[i + 1])
        scores.append(float(score))
        n_trans.append(t)
        y_bin.append(1 if t > 0 else 0)

    scores = np.array(scores)
    y_bin = np.array(y_bin)
    n_trans = np.array(n_trans)

    n_pos = int(y_bin.sum())
    n_neg = int(len(y_bin) - n_pos)
    auc = float(roc_auc_score(y_bin, scores)) if (n_pos > 0 and n_neg > 0) else float("nan")

    # Spearman: rank corr between diversity_score and transition count
    from scipy.stats import spearmanr
    if len(scores) > 1 and n_trans.std() > 0:
        sp = float(spearmanr(scores, n_trans).statistic)
    else:
        sp = float("nan")

    return {
        "n_paths": int(len(y_bin)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "AUC": auc,
        "Spearman_trans": sp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--anchors", type=int, required=True, help="anchors per class")
    ap.add_argument("--cuttoff", type=float, required=True)
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--extra_files", nargs="*", default=[],
                    help="extra path json files to pool in (e.g. another cuttoff)")
    args = ap.parse_args()

    ds_dir = os.path.join(args.data_root, args.dataset)
    d = torch.load(os.path.join(ds_dir, f"{args.dataset}.pt"), weights_only=False)
    num_classes = int(d["y"].max().item()) + 1
    num_anchors = args.anchors * num_classes

    high_p = os.path.join(ds_dir,
                          f"{args.dataset}_high_diversity_paths_{num_anchors}_{args.cuttoff}.json")
    low_p = os.path.join(ds_dir,
                         f"{args.dataset}_low_diversity_paths_{num_anchors}_{args.cuttoff}.json")
    files = [high_p, low_p] + list(args.extra_files)

    records = []
    for fp in files:
        if not os.path.exists(fp):
            print(f"[skip] missing: {fp}")
            continue
        recs = _load_paths(fp)
        print(f"[load] {fp}  paths={len(recs)}")
        records.extend(recs)

    if not records:
        raise RuntimeError("no records loaded")

    m = evaluate(records)
    print()
    print(f"dataset={args.dataset}  num_anchors={num_anchors}  cuttoff={args.cuttoff}")
    print(f"  paths used         : {m['n_paths']}")
    print(f"  with transition (+): {m['n_pos']}")
    print(f"  no transition  (-) : {m['n_neg']}")
    print(f"  AUC (binary)       : {m['AUC']:.4f}")
    print(f"  Spearman (graded)  : {m['Spearman_trans']:.4f}")


if __name__ == "__main__":
    main()
