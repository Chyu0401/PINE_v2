#!/usr/bin/env python3
"""
Visualize an LLM-identified path partition on Cora (or any dataset).

Picks a high-diversity path that
  (a) has the requested length,
  (b) has at least N_TRANSITIONS label transitions, and
  (c) where the LLM's cuts EXACTLY match the ground-truth label transitions
      (so the figure tells a clean story).
If no perfect-match path exists in the requested length, falls back to the
best partial match.

Output: a single horizontal chain figure suitable for an appendix.
    [#1 title | label color band]  ->  [#2 ...]  ||  [#3 ...]  ->  ...
                                       ^ LLM cut (red dashed)

Usage:
    python visualize_path_partition.py --dataset cora --anchors 20 --cuttoff 0.01
    python visualize_path_partition.py --dataset cora --anchors 20 --cuttoff 0.01 \
        --output figures/cora_partition.pdf --target_len 6 --n_words 8

Tip: run --list_only first to print candidate paths and their indices, then
pass --pick INDEX to render a specific one.
"""

import argparse
import json
import os
import re
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch


# ---------------- label-name registry (subset; extend as needed) ----------------

CLASS_NAMES = {
    "cora": [
        "Case Based", "Genetic Algorithms", "Neural Networks", "Probabilistic Methods",
        "Reinforcement Learning", "Rule Learning", "Theory",
    ],
    "citeseer": [
        "Agents", "AI", "DB", "IR", "ML", "HCI",
    ],
    "pubmed": [
        "Diabetes Exp.", "Diabetes T1", "Diabetes T2",
    ],
    "texas": ["Course", "Faculty", "Project", "Staff", "Student"],
    "cornell": ["Course", "Faculty", "Project", "Staff", "Student"],
    "wisconsin": ["Course", "Faculty", "Project", "Staff", "Student"],
}


# ---------------- helpers ----------------

def cuts_from_segments(segments, path_len):
    if not segments or len(segments) < 2:
        return set()
    cuts, cursor = set(), 0
    for seg in segments[:-1]:
        if not isinstance(seg, list) or not seg:
            continue
        cursor += len(seg)
        if 0 <= cursor - 1 < path_len - 1:
            cuts.add(cursor - 1)
    return cuts


def truncate_text(text, n_words=8):
    t = re.sub(r"\s+", " ", text).strip()
    # try first sentence (often title)
    first = re.split(r"(?<=[.?!])\s+", t, maxsplit=1)[0]
    words = first.split()
    if len(words) > n_words:
        return " ".join(words[:n_words]) + "..."
    return first


def find_candidates(records, target_len=None, min_transitions=2, require_perfect=True):
    cands = []
    for idx, r in enumerate(records):
        path = r.get("path") or []
        labels = r.get("labels") or []
        segs = (r.get("segmentation_result") or {}).get("segments")
        if not segs or len(path) != len(labels):
            continue
        L = len(path)
        if target_len is not None and L != target_len:
            continue
        gt = {i for i in range(L - 1) if labels[i] != labels[i + 1]}
        if len(gt) < min_transitions:
            continue
        llm = cuts_from_segments(segs, L)
        match = gt == llm
        if require_perfect and not match:
            continue
        cands.append({
            "idx": idx, "L": L,
            "gt": gt, "llm": llm, "match": match,
            "diversity": r.get("diversity_score", 0.0),
            "record": r,
        })
    cands.sort(key=lambda c: (-int(c["match"]), -c["diversity"]))
    return cands


# ---------------- figure ----------------

def diversity_based_cuts(features, path, n_cuts):
    """Pick n_cuts gap indices where consecutive-node cosine similarity is lowest.
    Approximates 'cut where the local semantic gap is largest' --- a non-LLM
    baseline that uses only node-embedding geometry."""
    if n_cuts <= 0 or len(path) < 2:
        return set()
    embs = features[path].astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs_n = embs / norms
    sims = (embs_n[:-1] * embs_n[1:]).sum(axis=1)        # cos sim between i, i+1
    n_cuts = min(n_cuts, len(sims))
    idxs = np.argsort(sims)[:n_cuts]                      # smallest similarity = cut here
    return set(int(i) for i in idxs)


def render_comparison(rec, features, class_names, output, raw_texts=None,
                      title_words=10):
    """3-row dotplot: GT label transitions / LLM cuts / Diversity-based cuts.
    Node colors = ground-truth label. Rows aligned vertically so the reader
    sees where each method places the cuts relative to the GT."""
    path = rec["path"]
    labels_seq = rec["labels"]
    L = len(path)
    segs = rec["segmentation_result"]["segments"]
    llm_cuts = cuts_from_segments(segs, L)
    gt_cuts = {i for i in range(L - 1) if labels_seq[i] != labels_seq[i + 1]}
    n_cuts = max(len(llm_cuts), 1)
    div_cuts = diversity_based_cuts(features, path, n_cuts)

    rows = [
        ("Ground truth",    gt_cuts),
        ("LLM partition",   llm_cuts),
        ("Diversity-based", div_cuts),
    ]

    node_r = 0.32
    spacing = 1.2
    row_h = 1.1

    fig_w = max(7, L * spacing + 4)
    fig_h = len(rows) * row_h + 1.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    cmap = plt.get_cmap("tab10")

    for ri, (name, cuts) in enumerate(rows):
        y = -ri * row_h
        ax.text(-0.6, y, name, ha="right", va="center",
                fontsize=11, fontweight="bold")
        for i in range(L):
            x = i * spacing
            color = cmap(labels_seq[i] % 10)
            circ = mpatches.Circle((x, y), node_r,
                                   facecolor=color, edgecolor="black",
                                   lw=1.0, alpha=0.9)
            ax.add_patch(circ)
            if i < L - 1:
                ax.plot([x + node_r, x + spacing - node_r], [y, y],
                        color="gray", lw=0.8, zorder=0)
        for c in cuts:
            cx = c * spacing + spacing / 2
            ax.plot([cx, cx], [y - node_r - 0.22, y + node_r + 0.22],
                    color="crimson", linestyle="--", linewidth=2.0, zorder=3)

    # legend (label colors present in this path)
    present = sorted(set(labels_seq))
    handles = [mpatches.Patch(color=cmap(l % 10),
                              label=class_names[l] if l < len(class_names) else f"class {l}")
               for l in present]
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=len(present),
              fontsize=9, frameon=False)

    ax.set_xlim(-3.2, L * spacing + 0.3)
    ax.set_ylim(-(len(rows) - 1) * row_h - 1.6, 0.8)
    ax.set_aspect("equal")
    ax.axis("off")

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", dpi=220)
    print(f"saved: {output}")
    print(f"  GT cuts:        {sorted(gt_cuts)}")
    print(f"  LLM cuts:       {sorted(llm_cuts)}")
    print(f"  Diversity cuts: {sorted(div_cuts)}")

    # ------ per-node info to help the user add captions ------
    print()
    print(f"  per-node info (use this to write captions / titles):")
    for i, node_id in enumerate(path):
        lbl = labels_seq[i]
        cls = class_names[lbl] if lbl < len(class_names) else f"class {lbl}"
        title = (truncate_text(raw_texts[node_id], title_words)
                 if raw_texts is not None else "")
        print(f"    node {i+1}  id={node_id:<6d}  label={lbl} ({cls})")
        if title:
            print(f"             title: {title}")


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cora")
    ap.add_argument("--anchors", type=int, default=20, help="anchors per class")
    ap.add_argument("--cuttoff", type=float, default=0.01)
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--output", default="figures/path_partition_demo.pdf")
    ap.add_argument("--target_len", type=int, default=None,
                    help="exact path length (default: any in 4..8 preferred)")
    ap.add_argument("--min_transitions", type=int, default=2)
    ap.add_argument("--n_words", type=int, default=8)
    ap.add_argument("--pick", type=int, default=0,
                    help="0-indexed rank among candidates (after sorting by diversity)")
    ap.add_argument("--list_only", action="store_true",
                    help="print top candidates and exit, don't render")
    args = ap.parse_args()

    ds_dir = os.path.join(args.data_root, args.dataset)
    d = torch.load(os.path.join(ds_dir, f"{args.dataset}.pt"), weights_only=False)
    raw_texts = d["raw_texts"]
    labels_t = d["y"]
    num_classes = int(labels_t.max().item()) + 1
    num_anchors = args.anchors * num_classes
    class_names = CLASS_NAMES.get(args.dataset, [f"class {i}" for i in range(num_classes)])

    split_file = os.path.join(
        ds_dir, f"{args.dataset}_split_high_diversity_paths_{num_anchors}_{args.cuttoff}.json")
    with open(split_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"loaded {len(records)} high-diversity paths from {split_file}")

    # try target_len first, then 4..8 fallback
    target_lens = [args.target_len] if args.target_len else list(range(4, 9))
    cands = []
    for tl in target_lens:
        c = find_candidates(records, target_len=tl,
                            min_transitions=args.min_transitions,
                            require_perfect=True)
        if c:
            cands = c
            print(f"[ok] {len(cands)} perfect-match candidates with L={tl}")
            break
    if not cands:
        print("no perfect-match candidate; falling back to partial-match")
        cands = find_candidates(records,
                                target_len=args.target_len,
                                min_transitions=args.min_transitions,
                                require_perfect=False)

    if not cands:
        print("no candidates at all -- relax --min_transitions or --target_len")
        sys.exit(1)

    print(f"\ntop 10 candidates (sorted by match=Yes then diversity):")
    for i, c in enumerate(cands[:10]):
        r = c["record"]
        print(f"  [{i}] L={c['L']} div={c['diversity']:.3f} "
              f"match={c['match']} labels={r['labels']} path={r['path']}")

    if args.list_only:
        return

    chosen = cands[args.pick]
    rec = chosen["record"]

    # load frozen node features used by the diversity-based baseline
    feat_path = os.path.join(ds_dir, f"{args.dataset}_features.pt")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(
            f"{feat_path} not found -- generate via main_stage1 first")
    features = torch.load(feat_path, weights_only=False)
    if torch.is_tensor(features):
        features = features.cpu().numpy()

    render_comparison(rec, features, class_names, args.output,
                      raw_texts=raw_texts, title_words=args.n_words)


if __name__ == "__main__":
    main()
