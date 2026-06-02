#!/usr/bin/env python3
"""
S8Lm D3(c): % of mask-suppressed negatives that are inter-community.

Mask criterion (matches contrastive_train_single.ContrastiveLoss):
    a negative is SUPPRESSED iff
        cos_sim(query, negative) > cos_sim(query, primary_positive) + neg_margin

For each contrastive sample we:
  1. compute the segment embedding by mean-pooling frozen Qwen3-Embedding-0.6B
     node features (i.e. {ds}_features.pt) over the segment's node IDs;
  2. compute sim(query, d+_1)   == sim_pos;
  3. for every negative, compute sim(query, neg) and check the mask;
  4. for every suppressed negative, compare its node-majority label with the
     query's node-majority label;
  5. report aggregate: % suppressed, % of those that are inter-community.

This is a *proxy* analysis: it uses baseline (zero-shot) embeddings rather than
the trained PINE model. The reported number reflects what the mask would
suppress AT INITIALISATION. After training the geometry shifts but the
inter-community labels of the suppressed candidates do not, so this is a
defensible empirical lower bound on the "useful suppression" rate.

Usage:
    python analyze_mask_inter_community.py \
        --dataset citeseer --anchors 53 --cuttoff 0.01 \
        --neg_margin 0.1 \
        --save_json datasets/citeseer/mask_inter_community.json
"""

import argparse
import json
import os
from collections import Counter

import numpy as np
import torch


def majority_label(labels_arr):
    if len(labels_arr) == 0:
        return -1
    return Counter(labels_arr.tolist()).most_common(1)[0][0]


def seg_embedding(features, node_ids):
    """Mean-pool unit-normalised node features over a segment, then L2-normalise."""
    if not node_ids:
        return None
    embs = features[node_ids]
    if embs.size == 0:
        return None
    m = embs.mean(axis=0)
    n = np.linalg.norm(m)
    return m / (n + 1e-9)


def cos(a, b):
    return float(np.dot(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--anchors", type=int, required=True, help="anchors per class")
    ap.add_argument("--cuttoff", type=float, required=True)
    ap.add_argument("--neg_margin", type=float, default=0.1,
                    help="matches ContrastiveLoss.neg_margin (default 0.1)")
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--save_json", default="")
    args = ap.parse_args()

    ds_dir = os.path.join(args.data_root, args.dataset)

    # ---- labels ----
    d = torch.load(os.path.join(ds_dir, f"{args.dataset}.pt"), weights_only=False)
    y = d["y"]
    if torch.is_tensor(y):
        y = y.cpu().numpy()
    y = y.astype(int)
    num_classes = int(y.max()) + 1
    num_anchors = args.anchors * num_classes

    # ---- features (zero-shot Qwen3-Embedding-0.6B) ----
    feat_path = os.path.join(ds_dir, f"{args.dataset}_features.pt")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"{feat_path} missing")
    features = torch.load(feat_path, weights_only=False)
    if torch.is_tensor(features):
        features = features.cpu().numpy()
    features = features.astype(np.float32)
    # unit-norm each row
    features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-9)

    # ---- samples ----
    samples_path = os.path.join(
        ds_dir, f"{args.dataset}_contrastive_samples_{num_anchors}_{args.cuttoff}.json")
    if not os.path.exists(samples_path):
        raise FileNotFoundError(f"{samples_path} missing")
    with open(samples_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data["samples"]
    print(f"loaded {len(samples)} contrastive samples")

    # ---- aggregate counters ----
    n_negs_examined = 0
    n_suppressed = 0
    n_suppressed_inter = 0
    n_suppressed_intra = 0

    # break down by negative type
    by_type = {"d-_1": {"total": 0, "suppressed": 0, "suppressed_inter": 0},
               "d-_2": {"total": 0, "suppressed": 0, "suppressed_inter": 0}}

    samples_with_pos = 0
    samples_without_dplus1 = 0

    for s in samples:
        q_seg = s["query"]["segment"]
        q_emb = seg_embedding(features, q_seg)
        if q_emb is None:
            continue
        q_lab = majority_label(y[q_seg])

        # primary positive = d+_1; fall back to first positive if missing
        pos_main = next((p for p in s["positives"] if p.get("type") == "d+_1"), None)
        if pos_main is None:
            if not s["positives"]:
                continue
            pos_main = s["positives"][0]
            samples_without_dplus1 += 1
        p_emb = seg_embedding(features, pos_main["segment"])
        if p_emb is None:
            continue
        sim_pos = cos(q_emb, p_emb)
        threshold = sim_pos + args.neg_margin
        samples_with_pos += 1

        for neg in s["negatives"]:
            n_emb = seg_embedding(features, neg["segment"])
            if n_emb is None:
                continue
            sim_neg = cos(q_emb, n_emb)
            n_negs_examined += 1

            t = neg.get("type", "?")
            if t in by_type:
                by_type[t]["total"] += 1

            if sim_neg > threshold:
                n_suppressed += 1
                if t in by_type:
                    by_type[t]["suppressed"] += 1
                n_lab = majority_label(y[neg["segment"]])
                if n_lab != q_lab:
                    n_suppressed_inter += 1
                    if t in by_type:
                        by_type[t]["suppressed_inter"] += 1
                else:
                    n_suppressed_intra += 1

    # ---- report ----
    def pct(num, den):
        return 100.0 * num / den if den > 0 else 0.0

    print()
    print(f"samples processed with a primary positive: {samples_with_pos}")
    print(f"samples lacking d+_1 (fell back to first positive): {samples_without_dplus1}")
    print(f"negatives examined: {n_negs_examined}")
    print(f"suppressed by mask: {n_suppressed} ({pct(n_suppressed, n_negs_examined):.2f}% of all negatives)")
    print()
    print(f"of suppressed negatives:")
    print(f"  inter-community  (diff. majority label from query): "
          f"{n_suppressed_inter}  ({pct(n_suppressed_inter, n_suppressed):.2f}%)")
    print(f"  intra-community  (same  majority label as query):  "
          f"{n_suppressed_intra}  ({pct(n_suppressed_intra, n_suppressed):.2f}%)")
    print()
    print(f"by negative type:")
    for t, c in by_type.items():
        print(f"  {t}: total={c['total']}, suppressed={c['suppressed']} "
              f"({pct(c['suppressed'], c['total']):.2f}%), "
              f"inter-community among suppressed={pct(c['suppressed_inter'], c['suppressed']):.2f}%")

    print()
    print("NOTE: proxy analysis using frozen baseline embeddings.")
    print("      Labels are exact; the suppression decision approximates what")
    print("      the trained PINE model would do at initialisation.")

    if args.save_json:
        out = {
            "dataset": args.dataset,
            "num_anchors": num_anchors,
            "cuttoff": args.cuttoff,
            "neg_margin": args.neg_margin,
            "n_samples_processed": samples_with_pos,
            "n_negs_examined": n_negs_examined,
            "n_suppressed": n_suppressed,
            "pct_suppressed": pct(n_suppressed, n_negs_examined),
            "n_suppressed_inter": n_suppressed_inter,
            "n_suppressed_intra": n_suppressed_intra,
            "pct_suppressed_inter": pct(n_suppressed_inter, n_suppressed),
            "by_type": {
                t: {
                    "total": c["total"],
                    "suppressed": c["suppressed"],
                    "pct_suppressed_of_type": pct(c["suppressed"], c["total"]),
                    "pct_inter_of_suppressed": pct(c["suppressed_inter"], c["suppressed"]),
                }
                for t, c in by_type.items()
            },
            "note": "proxy using frozen Qwen3-Embedding-0.6B node features; labels exact",
        }
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"saved: {args.save_json}")


if __name__ == "__main__":
    main()
