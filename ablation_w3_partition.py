#!/usr/bin/env python3
"""
Generate W3 ablation variants of the high-diversity path segmentation, then
rebuild the natural-language paths and the contrastive samples file so the
downstream training script picks them up unchanged.

Variants:
  - whole              : every path stays as a single segment (no LLM split)
  - random_partition   : keep the SAME number of cuts the LLM produced for
                         each path, but place them at uniformly random gaps

Outputs land under  datasets/{ds}/ablation/{variant}/  with the same filenames
the main pipeline expects, so train_params_ablation.sh can just override
the search root.

Usage:
  python ablation_w3_partition.py --dataset citeseer --anchors 53 --cuttoff 0.01 \
      --variants whole random_partition --seed 42
"""

import argparse
import json
import os
import random
import shutil

import torch

from path_utils_ import build_natural_language_paths
from build_contrastive_data import build_contrastive_samples


# ---------- variant generators ----------

def make_whole(records):
    out = []
    for item in records:
        new = dict(item)
        path = item.get("path", [])
        new["segmentation_result"] = {
            "segments": [path] if path else [],
            "explanation": "[ablation: whole]",
        }
        out.append(new)
    return out


def make_random_partition(records, rng):
    """For each path, keep the LLM's number of cuts but reshuffle their positions."""
    out = []
    for item in records:
        path = item.get("path", [])
        orig_segs = (item.get("segmentation_result") or {}).get("segments") or []
        n_cuts = max(0, len(orig_segs) - 1)
        L = len(path)
        new = dict(item)
        if L < 2 or n_cuts == 0:
            new["segmentation_result"] = {
                "segments": [path] if path else [],
                "explanation": "[ablation: random_partition (no cut)]",
            }
        else:
            n_cuts = min(n_cuts, L - 1)
            cut_positions = sorted(rng.sample(range(1, L), n_cuts))
            segs, start = [], 0
            for cp in cut_positions:
                segs.append(path[start:cp])
                start = cp
            segs.append(path[start:])
            new["segmentation_result"] = {
                "segments": segs,
                "explanation": "[ablation: random_partition]",
            }
        out.append(new)
    return out


VARIANTS = {
    "whole": (make_whole, False),                # no rng
    "random_partition": (make_random_partition, True),
}


# ---------- pipeline ----------

def _path(ds_dir, ds, suffix, num_anchors, cuttoff):
    return os.path.join(ds_dir, f"{ds}_{suffix}_{num_anchors}_{cuttoff}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--anchors", type=int, required=True, help="anchors per class")
    ap.add_argument("--cuttoff", type=float, required=True)
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--variants", nargs="+",
                    choices=list(VARIANTS.keys()), default=list(VARIANTS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if variant files already exist.")
    args = ap.parse_args()

    ds = args.dataset
    ds_dir = os.path.join(args.data_root, ds)

    # ----- load original ground-truth structure -----
    data_dict = torch.load(os.path.join(ds_dir, f"{ds}.pt"), weights_only=False)
    raw_texts = data_dict["raw_texts"]
    labels = data_dict["y"]
    num_classes = int(labels.max().item()) + 1
    num_anchors = args.anchors * num_classes
    suffix_args = (num_anchors, args.cuttoff)

    # ----- shared input files (from main pipeline) -----
    orig_high_split = _path(ds_dir, ds, "split_high_diversity_paths", *suffix_args)
    orig_low_split = _path(ds_dir, ds, "split_low_diversity_paths", *suffix_args)
    orig_filtered_low = _path(ds_dir, ds, "filtered_low_diversity_paths", *suffix_args)
    orig_explanations = os.path.join(ds_dir, f"{ds}_edge_explanations.json")

    for p in (orig_high_split, orig_low_split, orig_filtered_low, orig_explanations):
        if not os.path.exists(p):
            raise FileNotFoundError(f"missing main-pipeline file: {p}")

    with open(orig_high_split, "r", encoding="utf-8") as f:
        orig_high = json.load(f)
    with open(orig_low_split, "r", encoding="utf-8") as f:
        orig_low_split_data = json.load(f)
    with open(orig_filtered_low, "r", encoding="utf-8") as f:
        orig_filtered_low_data = json.load(f)
    with open(orig_explanations, "r", encoding="utf-8") as f:
        orig_explanations_data = json.load(f)

    rng = random.Random(args.seed)

    for variant in args.variants:
        print(f"\n===== variant: {variant} =====")
        out_dir = os.path.join(ds_dir, "ablation", variant)
        os.makedirs(out_dir, exist_ok=True)

        # ----- (1) variant split file -----
        variant_high_split = _path(out_dir, ds, "split_high_diversity_paths", *suffix_args)
        if os.path.exists(variant_high_split) and not args.force:
            print(f"[skip] split exists: {variant_high_split}")
        else:
            fn, needs_rng = VARIANTS[variant]
            variant_high = fn(orig_high, rng) if needs_rng else fn(orig_high)
            with open(variant_high_split, "w", encoding="utf-8") as f:
                json.dump(variant_high, f, indent=4, ensure_ascii=False)
            print(f"[ok] wrote {variant_high_split}")

        # low_split / filtered_low / explanations are unchanged; mirror them for self-containment
        for orig, label in [
            (orig_low_split, "split_low_diversity_paths"),
            (orig_filtered_low, "filtered_low_diversity_paths"),
        ]:
            dst = _path(out_dir, ds, label, *suffix_args)
            if not os.path.exists(dst) or args.force:
                shutil.copyfile(orig, dst)

        explain_dst = os.path.join(out_dir, f"{ds}_edge_explanations.json")
        if not os.path.exists(explain_dst) or args.force:
            shutil.copyfile(orig_explanations, explain_dst)

        # ----- (2) rebuild NL paths from variant segments -----
        with open(variant_high_split, "r", encoding="utf-8") as f:
            variant_high = json.load(f)
        with open(_path(out_dir, ds, "split_low_diversity_paths", *suffix_args), "r", encoding="utf-8") as f:
            split_low = json.load(f)
        with open(_path(out_dir, ds, "filtered_low_diversity_paths", *suffix_args), "r", encoding="utf-8") as f:
            filtered_low = json.load(f)
        with open(explain_dst, "r", encoding="utf-8") as f:
            explanations = json.load(f)

        high_nl_path = _path(out_dir, ds, "high_nl_paths", *suffix_args)
        low_nl_path = _path(out_dir, ds, "low_nl_paths", *suffix_args)
        if (not os.path.exists(high_nl_path)) or args.force:
            build_natural_language_paths(
                high_diversity_split_results=variant_high,
                low_diversity_split_results=split_low,
                filtered_low_diversity_paths=filtered_low,
                edge_explanations=explanations,
                raw_texts=raw_texts,
                high_output_path=high_nl_path,
                low_output_path=low_nl_path,
                dataset_name=ds,
            )
            print(f"[ok] NL paths -> {high_nl_path}")

        # ----- (3) build contrastive samples for the variant -----
        samples_file = _path(out_dir, ds, "contrastive_samples", *suffix_args)
        if (not os.path.exists(samples_file)) or args.force:
            build_contrastive_samples(
                high_split_path=variant_high_split,
                low_split_path=_path(out_dir, ds, "split_low_diversity_paths", *suffix_args),
                high_nl_path=high_nl_path,
                low_nl_path=low_nl_path,
                filtered_low_path=_path(out_dir, ds, "filtered_low_diversity_paths", *suffix_args),
                output_path=samples_file,
            )
            print(f"[ok] samples -> {samples_file}")

        print(f"variant '{variant}' ready under {out_dir}")


if __name__ == "__main__":
    main()
