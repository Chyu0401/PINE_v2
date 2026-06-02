"""
Rebuttal-only utilities. Mirrors low_diversity_filter / generate_edge_explanations
/ split_high_diversity_paths from path_utils_.py with two additions:

  (A) Per-stage cost stats (calls, input/output tokens, wall time) returned alongside
      results so we can fill the C1 [TODO]s in rebuttal.tex.
  (B) prompt_variant in {"full", "topic_k", "no_list"} for FILTER / SEG prompts to
      answer the P_seg label-leakage controls (Reviewer iS9r W2 / NJXc W1).
        - "full"    : original prompt (baseline reference)
        - "topic_k" : replace dataset class names with [Topic 1, ..., Topic K]
        - "no_list" : drop the entire "Each X belongs to one of ..." block

Outputs from this module are intended to live under datasets/{ds}/rebuttal/{variant}/
to avoid contaminating the main pipeline's cached artefacts.
"""

import re
import json
import time
import logging

import torch
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from path_utils_ import (
    FILTER_PROMPT,
    SEGMENTATION_PROMPT,
    EXPLAINATION_COT_PROMPT,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt variant construction
# ---------------------------------------------------------------------------

# Matches "Each <noun> belongs to one of the following predefined <noun>: \n[ ... ]"
# (also handles ".\n[...]" with optional trailing period inside the bracket).
_LABEL_BLOCK_RE = re.compile(
    r"Each [\w ]+ belongs to one of the following predefined [\w ]+:\s*\[[^\]]*\]\s*",
    re.IGNORECASE,
)

# Matches just the bracket list (used by topic_k to keep surrounding sentence).
_BRACKET_LIST_RE = re.compile(r"\[[^\]]*\]")


def _generic_topic_list(num_classes: int) -> str:
    return "[" + ", ".join(f"Topic {i + 1}" for i in range(num_classes)) + "]"


def _apply_variant(system_content: str, variant: str, num_classes: int) -> str:
    if variant == "full":
        return system_content
    if variant == "topic_k":
        # Only the first bracket list in the system message is the label list.
        return _BRACKET_LIST_RE.sub(_generic_topic_list(num_classes), system_content, count=1)
    if variant == "no_list":
        return _LABEL_BLOCK_RE.sub("", system_content, count=1)
    raise ValueError(f"unknown prompt_variant: {variant}")


def build_variant_prompt(base_prompt, variant: str, num_classes: int):
    """base_prompt is the per-dataset list-of-dicts from FILTER_PROMPT / SEGMENTATION_PROMPT."""
    if variant == "full":
        return base_prompt
    new_prompt = []
    for msg in base_prompt:
        if msg.get("role") == "system":
            new_prompt.append({**msg, "content": _apply_variant(msg["content"], variant, num_classes)})
        else:
            new_prompt.append(msg)
    return new_prompt


# ---------------------------------------------------------------------------
# Cost stats helpers
# ---------------------------------------------------------------------------

def _stats_from_outputs(outputs, t_start: float, t_end: float, stage: str, variant: str) -> dict:
    n_calls = len(outputs)
    in_toks = 0
    out_toks = 0
    in_lens = []
    out_lens = []
    for o in outputs:
        # vllm RequestOutput
        if getattr(o, "prompt_token_ids", None) is not None:
            l = len(o.prompt_token_ids)
            in_toks += l
            in_lens.append(l)
        if o.outputs:
            tids = getattr(o.outputs[0], "token_ids", None)
            if tids is not None:
                l = len(tids)
                out_toks += l
                out_lens.append(l)

    def _avg(xs):
        return float(sum(xs) / len(xs)) if xs else 0.0

    return {
        "stage": stage,
        "prompt_variant": variant,
        "num_calls": n_calls,
        "input_tokens_total": in_toks,
        "output_tokens_total": out_toks,
        "input_tokens_avg": _avg(in_lens),
        "output_tokens_avg": _avg(out_lens),
        "input_tokens_max": max(in_lens) if in_lens else 0,
        "output_tokens_max": max(out_lens) if out_lens else 0,
        "wall_time_sec": float(t_end - t_start),
        "throughput_calls_per_sec": float(n_calls / (t_end - t_start)) if t_end > t_start else 0.0,
    }


def _node_name(dataset_name: str) -> str:
    if dataset_name in ("cora", "citeseer", "pubmed", "arxiv"):
        return "paper"
    if dataset_name == "wikics":
        return "article"
    if dataset_name == "actor":
        return "actor"
    if dataset_name in ("wisconsin", "washington", "texas", "cornell"):
        return "webpage"
    return "paper"


# ---------------------------------------------------------------------------
# Instrumented stages
# ---------------------------------------------------------------------------

def low_diversity_filter_rb(
    llm_model_path,
    low_diversity_paths,
    raw_texts,
    dataset_name,
    num_classes,
    prompt_variant="full",
):
    tokenizer = AutoTokenizer.from_pretrained(llm_model_path, use_fast=False, padding_side="left")
    sampling_params = SamplingParams(temperature=0, top_p=0.8, repetition_penalty=1.05, max_tokens=20000)
    llm = LLM(model=llm_model_path, trust_remote_code=True, dtype=torch.bfloat16, max_model_len=50000)

    base_prompt = FILTER_PROMPT[dataset_name]
    prompt = build_variant_prompt(base_prompt, prompt_variant, num_classes)

    node_name = _node_name(dataset_name)

    inputs, processed = [], []
    for i, path_item in enumerate(tqdm(low_diversity_paths, desc=f"filter[{prompt_variant}] prep")):
        nodes_dict = {}
        for j, node_id in enumerate(path_item["path"]):
            node_text = raw_texts[node_id] if node_id < len(raw_texts) else f"Node {node_id} text not found"
            nodes_dict[f"{node_name} id_{j+1}"] = node_text
        user_content = json.dumps(nodes_dict, ensure_ascii=False, indent=2)
        full = prompt + [{"role": "user", "content": user_content}]
        inputs.append(tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=True))
        processed.append(path_item)
        if i == 0:
            logger.info(f"[filter/{prompt_variant}] system: {prompt[0]['content'][:400]}...")

    t0 = time.time()
    outputs = llm.generate(inputs, sampling_params=sampling_params)
    t1 = time.time()

    filtered = []
    parse_fail = 0
    for i, output in enumerate(tqdm(outputs, desc=f"filter[{prompt_variant}] parse")):
        text = output.outputs[0].text
        item = processed[i]
        try:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                item["llm_filter_result"] = json.loads(m.group())
            else:
                parse_fail += 1
                item["llm_filter_result"] = {"explanation": "no json found", "answer": "false", "raw_output": text}
        except json.JSONDecodeError:
            parse_fail += 1
            item["llm_filter_result"] = {"explanation": "json decode error", "answer": "false", "raw_output": text}
        filtered.append(item)

    stats = _stats_from_outputs(outputs, t0, t1, stage="P_filter", variant=prompt_variant)
    stats["parse_fail"] = parse_fail
    stats["parse_fail_rate"] = parse_fail / max(1, len(outputs))
    return filtered, stats


def generate_edge_explanations_rb(edge_index, raw_texts, llm_model_path, dataset_name):
    """No prompt variant here: P_explain prompts contain no class labels."""
    tokenizer = AutoTokenizer.from_pretrained(llm_model_path, use_fast=False, padding_side="left")
    sampling_params = SamplingParams(temperature=0, top_p=0.8, repetition_penalty=1.05, max_tokens=25000)
    llm = LLM(model=llm_model_path, trust_remote_code=True, dtype=torch.bfloat16, max_model_len=50000)

    edge_list = edge_index.t().tolist()
    inputs = []
    for i, (src, dst) in enumerate(tqdm(edge_list, desc="explain prep")):
        t1 = raw_texts[src] if 0 <= src < len(raw_texts) else f"Text for node {src} not available."
        t2 = raw_texts[dst] if 0 <= dst < len(raw_texts) else f"Text for node {dst} not available."
        user_content = json.dumps([t1, t2], ensure_ascii=False, indent=2)
        full = EXPLAINATION_COT_PROMPT[dataset_name] + [{"role": "user", "content": user_content}]
        inputs.append(tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=True))
        if i == 0:
            logger.info(f"[explain] system: {EXPLAINATION_COT_PROMPT[dataset_name][0]['content'][:200]}...")

    t0 = time.time()
    outputs = llm.generate(inputs, sampling_params=sampling_params)
    t1 = time.time()

    results = []
    parse_fail = 0
    for (src, dst), output in zip(edge_list, outputs):
        text = output.outputs[0].text.strip()
        reasoning = "Failed to parse LLM response"
        ok = False
        try:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                parsed = json.loads(m.group())
                if isinstance(parsed.get("reasoning"), str):
                    reasoning = parsed["reasoning"].strip()
                    ok = True
        except (json.JSONDecodeError, ValueError, AttributeError):
            pass
        if not ok:
            parse_fail += 1
        item = {"edge": [src, dst], "reasoning": reasoning}
        if not ok:
            item["raw_response"] = text
        results.append(item)

    stats = _stats_from_outputs(outputs, t0, t1, stage="P_explain", variant="full")
    stats["parse_fail"] = parse_fail
    stats["parse_fail_rate"] = parse_fail / max(1, len(outputs))
    return results, stats


def split_high_diversity_paths_rb(
    llm_model_path,
    high_diversity_paths,
    raw_texts,
    dataset_name,
    num_classes,
    prompt_variant="full",
):
    tokenizer = AutoTokenizer.from_pretrained(llm_model_path, use_fast=False, padding_side="left")
    sampling_params = SamplingParams(temperature=0, top_p=0.8, repetition_penalty=1.05, max_tokens=25000)
    llm = LLM(model=llm_model_path, trust_remote_code=True, dtype=torch.bfloat16, max_model_len=42000)

    base_prompt = SEGMENTATION_PROMPT[dataset_name]
    prompt = build_variant_prompt(base_prompt, prompt_variant, num_classes)

    node_name = _node_name(dataset_name)

    inputs, processed = [], []
    for i, path_item in enumerate(tqdm(high_diversity_paths, desc=f"seg[{prompt_variant}] prep")):
        nodes_dict = {}
        for j, node_id in enumerate(path_item["path"]):
            if 0 <= node_id < len(raw_texts):
                nodes_dict[f"{node_name} {j+1}"] = raw_texts[node_id]
            else:
                nodes_dict[f"{node_name} {j+1}"] = f"Text for node {node_id} not available."
        user_content = json.dumps(nodes_dict, ensure_ascii=False, indent=2)
        full = prompt + [{"role": "user", "content": user_content}]
        inputs.append(tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=True))
        processed.append(path_item)
        if i < 2:
            logger.info(f"[seg/{prompt_variant}] system: {prompt[0]['content'][:400]}...")

    t0 = time.time()
    outputs = llm.generate(inputs, sampling_params=sampling_params)
    t1 = time.time()

    results = []
    parse_fail = 0
    for i, output in enumerate(outputs):
        path_item = processed[i]
        text = output.outputs[0].text.strip()
        seg_result = {"segments": None, "explanation": "Failed to parse LLM response", "raw_output": text}
        try:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                parsed = json.loads(m.group())
                seg_result["explanation"] = parsed.get("explanation", "")
                segs_raw = parsed.get("segments", [])
                if isinstance(segs_raw, list) and segs_raw:
                    new_segs = []
                    for seg in segs_raw:
                        nids = []
                        if isinstance(seg, dict):
                            # Try common id field names across datasets.
                            id_list = (
                                seg.get("paper_ids")
                                or seg.get("article_ids")
                                or seg.get("webpage_ids")
                                or seg.get("actor_ids")
                                or []
                            )
                            for pid in id_list:
                                try:
                                    idx = int(pid.split()[1]) - 1
                                    if 0 <= idx < len(path_item["path"]):
                                        nids.append(path_item["path"][idx])
                                except (ValueError, IndexError, AttributeError):
                                    continue
                        elif isinstance(seg, list):
                            for node_id in seg:
                                if node_id in path_item["path"]:
                                    nids.append(node_id)
                        if nids:
                            new_segs.append(nids)
                    seg_result["segments"] = new_segs if new_segs else [[n] for n in path_item["path"]]
                else:
                    seg_result["segments"] = [path_item["path"]]
            else:
                parse_fail += 1
        except (json.JSONDecodeError, ValueError, KeyError, IndexError) as e:
            parse_fail += 1
            seg_result["explanation"] = f"Parsing error: {str(e)}"

        path_item["segmentation_result"] = seg_result
        results.append(path_item)

    stats = _stats_from_outputs(outputs, t0, t1, stage="P_seg", variant=prompt_variant)
    stats["parse_fail"] = parse_fail
    stats["parse_fail_rate"] = parse_fail / max(1, len(outputs))
    return results, stats
