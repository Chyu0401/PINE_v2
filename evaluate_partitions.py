#!/usr/bin/env python3
"""
evaluate_partitions.py

For each LLM-placed segment boundary, check whether the corresponding gap in
the path is a true label transition (labels[i] != labels[i+1]).

Headline metric: Precision = (LLM cuts at true label transitions) / (all LLM cuts).
That is, "what fraction of the LLM's splits land at a real label boundary."

Usage:
  python evaluate_partitions.py datasets/citeseer/citeseer_split_high_diversity_paths_318_0.01.json
"""

import argparse
import json
import os
import sys


def cuts_from_segments(segments, path_len):
    """Gap indices where the LLM cut. Gap i is between path[i] and path[i+1]."""
    if not segments or len(segments) < 2:
        return set()
    cuts = set()
    cursor = 0
    for seg in segments[:-1]:
        if not isinstance(seg, list) or not seg:
            continue
        cursor += len(seg)
        if 0 <= cursor - 1 < path_len - 1:
            cuts.add(cursor - 1)
    return cuts


def evaluate(records):
    n_paths = 0
    n_llm_cuts = 0
    n_match = 0       # LLM cuts that hit a true label transition

    for rec in records:
        path = rec.get("path") or []
        labels = rec.get("labels") or []
        segs = (rec.get("segmentation_result") or {}).get("segments")
        if len(path) < 2 or len(labels) != len(path) or segs is None:
            continue
        n_paths += 1
        llm = cuts_from_segments(segs, len(path))
        for i in llm:
            n_llm_cuts += 1
            if labels[i] != labels[i + 1]:
                n_match += 1

    precision = n_match / n_llm_cuts if n_llm_cuts else 0.0
    return {
        "n_paths": n_paths,
        "n_llm_cuts": n_llm_cuts,
        "n_match": n_match,
        "precision": precision,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+",
                    help="*_split_high_diversity_paths_*.json file(s)")
    args = ap.parse_args()

    for f in args.files:
        if not os.path.exists(f):
            print(f"[skip] not found: {f}", file=sys.stderr)
            continue
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        records = data["results"] if isinstance(data, dict) and "results" in data else data

        m = evaluate(records)
        print("=" * 64)
        print(f"File: {f}")
        print(f"  Paths evaluated: {m['n_paths']}")
        print(f"  LLM cuts total : {m['n_llm_cuts']}")
        print(f"  hit label-transition: {m['n_match']}  ({m['precision']*100:.2f}%)")


if __name__ == "__main__":
    main()
