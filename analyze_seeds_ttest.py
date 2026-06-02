#!/usr/bin/env python3
"""
Paired t-test on per-seed (baseline, PINE) classification ACC, reading the
result_seeds.json that train_seeds.sh produced.

Fills NJXc.W5:
    Cornell/Texas/Wisconsin: p<[TODO] despite high variance.

Usage:
    python analyze_seeds_ttest.py datasets/cornell/result_seeds.json \
        datasets/texas/result_seeds.json datasets/wisconsin/result_seeds.json \
        --save_json paired_ttest.json
"""

import argparse
import json
import os
import re
import sys

import numpy as np
from scipy.stats import ttest_rel


def _parse_acc(s):
    """'75.86±1.01' -> 75.86. Also tolerates '75.86 +/- 1.01' or plain '75.86'."""
    if not isinstance(s, str):
        return float(s)
    m = re.match(r"\s*([-+]?\d*\.?\d+)", s)
    if not m:
        raise ValueError(f"cannot parse ACC: {s!r}")
    return float(m.group(1))


def _seed_from_tag(tag):
    m = re.search(r"seed(\d+)", tag or "")
    return int(m.group(1)) if m else None


def collect_pairs(results_file):
    """Return (seeds, baseline_accs, pine_accs)."""
    with open(results_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return [], [], []
    pairs = []
    for entry in data:
        if "baseline" not in entry or not entry.get("eval_results"):
            continue
        try:
            b = _parse_acc(entry["baseline"]["classification"]["acc"])
            p = _parse_acc(entry["eval_results"][-1]["classification"]["acc"])
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        s = _seed_from_tag(entry.get("config_tag", ""))
        pairs.append((s, b, p))
    # sort by seed if present
    pairs.sort(key=lambda t: (t[0] is None, t[0]))
    seeds = [s for s, _, _ in pairs]
    base = [b for _, b, _ in pairs]
    pine = [p for _, _, p in pairs]
    return seeds, base, pine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_files", nargs="+",
                    help="result_seeds.json files (one per dataset)")
    ap.add_argument("--save_json", default="",
                    help="optional aggregate output path")
    ap.add_argument("--alternative", default="greater",
                    choices=["greater", "two-sided", "less"],
                    help="paired t-test alternative hypothesis (default: PINE > baseline)")
    args = ap.parse_args()

    summary = {}
    print(f"{'dataset':>12s}  {'n':>3s}  {'base_mean':>9s}  {'pine_mean':>9s}  "
          f"{'diff':>+7s}  {'t':>8s}  {'p':>10s}")
    print("-" * 70)
    for rf in args.results_files:
        if not os.path.exists(rf):
            print(f"[skip] not found: {rf}", file=sys.stderr)
            continue
        seeds, base, pine = collect_pairs(rf)
        n = len(base)
        if n < 2:
            print(f"[skip] {rf}: only {n} pair(s)", file=sys.stderr)
            continue
        diffs = np.array(pine) - np.array(base)
        t, p = ttest_rel(pine, base, alternative=args.alternative)
        # dataset name from path: datasets/<ds>/result_seeds.json
        ds = os.path.basename(os.path.dirname(rf)) or os.path.basename(rf).split(".")[0]
        print(f"{ds:>12s}  {n:>3d}  {np.mean(base):>9.2f}  {np.mean(pine):>9.2f}  "
              f"{diffs.mean():>+7.2f}  {t:>8.4f}  {p:>10.6f}")
        summary[ds] = {
            "n": n,
            "seeds": seeds,
            "baseline_mean": float(np.mean(base)),
            "baseline_std": float(np.std(base, ddof=1)) if n > 1 else 0.0,
            "pine_mean": float(np.mean(pine)),
            "pine_std": float(np.std(pine, ddof=1)) if n > 1 else 0.0,
            "diff_mean": float(diffs.mean()),
            "diff_std": float(np.std(diffs, ddof=1)) if n > 1 else 0.0,
            "t_stat": float(t),
            "p_value": float(p),
            "alternative": args.alternative,
            "raw_baseline": base,
            "raw_pine": pine,
        }

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nsaved: {args.save_json}")


if __name__ == "__main__":
    main()
