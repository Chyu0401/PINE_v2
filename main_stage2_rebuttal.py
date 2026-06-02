"""
Rebuttal driver. Mirrors main_stage2_.py but:
  - All artefacts written to ./datasets/{ds}/rebuttal/{prompt_variant}/
    so the original cached files in ./datasets/{ds}/ are untouched.
  - --prompt_variant in {full, topic_k, no_list} controls FILTER / SEG prompts
    (P_explain is unaffected -- its prompt contains no class names).
  - Per-stage LLM cost stats are written to llm_stats.json (and merged when
    re-running individual stages).

Usage (single variant on one dataset):
  python main_stage2_rebuttal.py --dataset citeseer --prompt_variant topic_k

Outputs:
  ./datasets/{ds}/rebuttal/{variant}/filtered_low_diversity_paths_{A}_{C}.json
  ./datasets/{ds}/rebuttal/{variant}/edge_explanations.json          (shared, see note)
  ./datasets/{ds}/rebuttal/{variant}/split_high_diversity_paths_{A}_{C}.json
  ./datasets/{ds}/rebuttal/{variant}/split_low_diversity_paths_{A}_{C}.json
  ./datasets/{ds}/rebuttal/{variant}/high_nl_paths_{A}_{C}.json
  ./datasets/{ds}/rebuttal/{variant}/low_nl_paths_{A}_{C}.json
  ./datasets/{ds}/rebuttal/{variant}/llm_stats_{A}_{C}.json

Note on edge explanations: P_explain prompts do not depend on the variant. To
avoid re-running explain across variants, --reuse_explain_path lets you point
to an existing edge_explanations.json (e.g., from the main pipeline) and copy
its stats into the run's llm_stats.json without re-invoking the LLM.
"""

import os
import json
import time
import argparse
import logging

import torch
import torch.multiprocessing as mp

from path_utils_ import (
    split_low_diversity_paths,
    build_natural_language_paths,
)
from path_utils_rebuttal import (
    low_diversity_filter_rb,
    generate_edge_explanations_rb,
    split_high_diversity_paths_rb,
)

logger = logging.getLogger(__name__)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)


def _merge_stats(stats_path, stage_stats: dict):
    existing = {}
    if os.path.exists(stats_path):
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except json.JSONDecodeError:
            existing = {}
    existing[stage_stats["stage"]] = stage_stats
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)


def process(args):
    # ---------------- resolve roots ----------------
    ds_root = os.path.join(args.data_root, args.dataset)

    # ---------------- load dataset ----------------
    dataset_path = os.path.join(ds_root, f"{args.dataset}.pt")
    data_dict = torch.load(dataset_path, weights_only=False)
    raw_texts = data_dict["raw_texts"]
    labels = data_dict["y"]
    edge_index = data_dict["edge_index"]

    num_classes = int(labels.max().item()) + 1
    args.num_anchors = args.anchors * num_classes

    # ---------------- load high/low diversity paths (from main pipeline) ----------------
    high_paths_path = os.path.join(ds_root, f"{args.dataset}_high_diversity_paths_{args.num_anchors}_{args.cuttoff}.json")
    low_paths_path = os.path.join(ds_root, f"{args.dataset}_low_diversity_paths_{args.num_anchors}_{args.cuttoff}.json")
    if not (os.path.exists(high_paths_path) and os.path.exists(low_paths_path)):
        raise FileNotFoundError(
            f"Stage-1 path files missing. Expected:\n  {high_paths_path}\n  {low_paths_path}"
        )
    with open(high_paths_path, "r", encoding="utf-8") as f:
        high_diversity_paths = json.load(f)
    with open(low_paths_path, "r", encoding="utf-8") as f:
        low_diversity_paths = json.load(f)
    logger.info(f"loaded paths: high={len(high_diversity_paths)} low={len(low_diversity_paths)}")

    # ---------------- output dir ----------------
    out_dir = os.path.join(ds_root, "rebuttal", args.prompt_variant)
    os.makedirs(out_dir, exist_ok=True)
    stats_path = os.path.join(out_dir, f"llm_stats_{args.num_anchors}_{args.cuttoff}.json")
    suffix = f"{args.num_anchors}_{args.cuttoff}"

    # ---------------- P_filter ----------------
    filt_path = os.path.join(out_dir, f"filtered_low_diversity_paths_{suffix}.json")
    if os.path.exists(filt_path) and not args.force:
        logger.info(f"[skip] filter exists: {filt_path}")
        with open(filt_path, "r", encoding="utf-8") as f:
            filtered_low = json.load(f)
    else:
        filtered_low, filt_stats = low_diversity_filter_rb(
            args.instruct_model_name,
            low_diversity_paths,
            raw_texts,
            args.dataset,
            num_classes=num_classes,
            prompt_variant=args.prompt_variant,
        )
        with open(filt_path, "w", encoding="utf-8") as f:
            json.dump(filtered_low, f, indent=4, ensure_ascii=False)
        _merge_stats(stats_path, filt_stats)

    true_n = sum(1 for it in filtered_low if it.get("llm_filter_result", {}).get("answer", "false") == "true")
    logger.info(f"filter[{args.prompt_variant}]: true={true_n} false={len(filtered_low)-true_n}")

    # ---------------- P_explain ----------------
    explain_path = os.path.join(out_dir, "edge_explanations.json")
    if args.reuse_explain_path and os.path.exists(args.reuse_explain_path):
        logger.info(f"[reuse] edge explanations from {args.reuse_explain_path}")
        with open(args.reuse_explain_path, "r", encoding="utf-8") as f:
            all_explanations = json.load(f)
        # write a thin stats record so the cost table is complete
        _merge_stats(stats_path, {
            "stage": "P_explain",
            "prompt_variant": "full",
            "num_calls": len(all_explanations),
            "reused_from": args.reuse_explain_path,
            "note": "reused; tokens/time not re-measured",
        })
        # mirror the file inside rebuttal/<variant>/ for self-contained outputs
        if not os.path.exists(explain_path):
            with open(explain_path, "w", encoding="utf-8") as f:
                json.dump(all_explanations, f, indent=4, ensure_ascii=False)
    elif os.path.exists(explain_path) and not args.force:
        logger.info(f"[skip] explain exists: {explain_path}")
        with open(explain_path, "r", encoding="utf-8") as f:
            all_explanations = json.load(f)
    else:
        all_explanations, exp_stats = generate_edge_explanations_rb(
            edge_index, raw_texts, args.instruct_model_name, args.dataset
        )
        with open(explain_path, "w", encoding="utf-8") as f:
            json.dump(all_explanations, f, indent=4, ensure_ascii=False)
        _merge_stats(stats_path, exp_stats)

    # ---------------- P_seg (high diversity) ----------------
    split_high_path = os.path.join(out_dir, f"split_high_diversity_paths_{suffix}.json")
    if os.path.exists(split_high_path) and not args.force:
        logger.info(f"[skip] seg exists: {split_high_path}")
        with open(split_high_path, "r", encoding="utf-8") as f:
            split_high = json.load(f)
    else:
        split_high, seg_stats = split_high_diversity_paths_rb(
            args.instruct_model_name,
            high_diversity_paths,
            raw_texts,
            args.dataset,
            num_classes=num_classes,
            prompt_variant=args.prompt_variant,
        )
        with open(split_high_path, "w", encoding="utf-8") as f:
            json.dump(split_high, f, indent=4, ensure_ascii=False)
        _merge_stats(stats_path, seg_stats)

    # ---------------- low diversity halving (no LLM) ----------------
    split_low_path = os.path.join(out_dir, f"split_low_diversity_paths_{suffix}.json")
    if os.path.exists(split_low_path) and not args.force:
        with open(split_low_path, "r", encoding="utf-8") as f:
            split_low = json.load(f)
    else:
        split_low = split_low_diversity_paths(filtered_low)
        with open(split_low_path, "w", encoding="utf-8") as f:
            json.dump(split_low, f, indent=4, ensure_ascii=False)

    # ---------------- natural language paths ----------------
    high_nl_path = os.path.join(out_dir, f"high_nl_paths_{suffix}.json")
    low_nl_path = os.path.join(out_dir, f"low_nl_paths_{suffix}.json")
    build_natural_language_paths(
        high_diversity_split_results=split_high,
        low_diversity_split_results=split_low,
        filtered_low_diversity_paths=filtered_low,
        edge_explanations=all_explanations,
        raw_texts=raw_texts,
        high_output_path=high_nl_path,
        low_output_path=low_nl_path,
        dataset_name=args.dataset,
    )

    # ---------------- aggregate header ----------------
    # append a small summary at top-level for quick reading
    final = {}
    if os.path.exists(stats_path):
        with open(stats_path, "r", encoding="utf-8") as f:
            final = json.load(f)
    final["_meta"] = {
        "dataset": args.dataset,
        "prompt_variant": args.prompt_variant,
        "num_classes": num_classes,
        "anchors_per_class": args.anchors,
        "num_anchors": args.num_anchors,
        "cuttoff": args.cuttoff,
        "instruct_model": args.instruct_model_name,
        "high_diversity_paths": len(high_diversity_paths),
        "low_diversity_paths": len(low_diversity_paths),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    # ---------------- also merge into the global cost file ----------------
    # one file under data_root collects every (dataset, variant) run so all
    # rebuttal C1 numbers live in one place.
    aggregate_path = args.aggregate_stats_path or os.path.join(args.data_root, "rebuttal_llm_costs.json")
    global_key = f"{args.dataset}/{args.prompt_variant}/{args.num_anchors}_{args.cuttoff}"
    global_doc = {}
    if os.path.exists(aggregate_path):
        try:
            with open(aggregate_path, "r", encoding="utf-8") as f:
                global_doc = json.load(f)
        except json.JSONDecodeError:
            global_doc = {}
    global_doc[global_key] = final
    os.makedirs(os.path.dirname(aggregate_path) or ".", exist_ok=True)
    with open(aggregate_path, "w", encoding="utf-8") as f:
        json.dump(global_doc, f, indent=2, ensure_ascii=False)

    logger.info(f"done. outputs under {out_dir}")
    logger.info(f"llm_stats:        {stats_path}")
    logger.info(f"aggregated stats: {aggregate_path} (key={global_key})")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description="PathContrast - LLM stage (rebuttal variants)")
    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument(
        "--data_root",
        type=str,
        default="datasets",
        help="root dir containing per-dataset folders (input .pt + stage-1 paths) and where rebuttal/ outputs are written.",
    )
    parser.add_argument("--anchors", type=int, default=20, help="anchors per class")
    parser.add_argument("--cuttoff", type=float, default=0.02, help="cutoff for path selection")
    parser.add_argument(
        "--prompt_variant",
        type=str,
        default="full",
        choices=["full", "topic_k", "no_list"],
        help="full=original; topic_k=replace dataset class names with [Topic 1..K]; no_list=drop the label-list sentence entirely",
    )
    parser.add_argument(
        "--reuse_explain_path",
        type=str,
        default="",
        help="Optional path to an existing edge_explanations.json to skip re-running P_explain (it does not depend on variant).",
    )
    parser.add_argument("--force", action="store_true", help="ignore existing files in the variant dir")
    parser.add_argument(
        "--aggregate_stats_path",
        type=str,
        default="",
        help="single JSON that collects llm_stats across every (dataset, variant) run; merged on each run. defaults to {data_root}/rebuttal_llm_costs.json.",
    )
    parser.add_argument(
        "--instruct_model_name",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="HuggingFace model id (vLLM will download to HF cache) or absolute local path.",
    )
    args = parser.parse_args()
    process(args)
