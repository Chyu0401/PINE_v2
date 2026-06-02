#!/usr/bin/env python3
"""
A. Length-stratified node-classification ACC.

Fills 3B4n W2/Q2:
    Length-stratified ACC: +[X]% at L=3 -> +[Y]% at L=8, evidencing long-range
    modeling.

What 'L' means here:
    For each test node t, L = shortest-path hop distance from t to the
    NEAREST training node (multi-source BFS from train_set). PINE is
    expected to outperform the baseline more on larger L (long-range
    test nodes), because contrastive paths supervise multi-hop structure.

What we report:
    For each L in {1, 2, ..., max}: ACC_PINE, ACC_base, delta.
    Headline numbers for the rebuttal: delta at L=3 and L=8.

Usage:
    python evaluate_length_stratified.py \
        --dataset citeseer \
        --checkpoint datasets/citeseer/checkpoints/citeseer-temp0.1-lr2e-6/final \
        --model_path Qwen/Qwen3-Embedding-0.6B \
        --max_length 2000 \
        --batch_size 8
"""

import argparse
import os
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


# ----------------- encoding -----------------

def _last_token_pool(last_hidden, attention_mask):
    """Right-padded -> take token at sequence_length - 1.
       Left-padded   -> take token at -1.
       Matches path_utils_.last_token_pool."""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    bsz = last_hidden.shape[0]
    return last_hidden[torch.arange(bsz, device=last_hidden.device), seq_lens]


@torch.no_grad()
def encode_nodes(model, tokenizer, texts, device, batch_size=8, max_length=2000,
                 prompt=""):
    model.eval()
    embs = []
    for start in tqdm(range(0, len(texts), batch_size), desc="encode"):
        batch = texts[start:start + batch_size]
        if prompt:
            batch = [prompt + t for t in batch]
        enc = tokenizer(batch, truncation=True, max_length=max_length,
                        padding=False, return_attention_mask=True)
        ids = [torch.tensor(x, dtype=torch.long) for x in enc["input_ids"]]
        mask = [torch.tensor(x, dtype=torch.long) for x in enc["attention_mask"]]
        ids = pad_sequence(ids, batch_first=True, padding_value=0).to(device)
        mask = pad_sequence(mask, batch_first=True, padding_value=0).to(device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = model(input_ids=ids, attention_mask=mask)
        pooled = _last_token_pool(out.last_hidden_state, mask).float()
        pooled = F.normalize(pooled, p=2, dim=1)
        embs.append(pooled.cpu())
    return torch.cat(embs, dim=0).numpy()


def _strip_prefix(sd, prefixes=("module.", "base_model.model.")):
    """Strip common wrapper prefixes from state_dict keys."""
    out = {}
    for k, v in sd.items():
        kk = k
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if kk.startswith(p):
                    kk = kk[len(p):]
                    changed = True
        out[kk] = v
    return out


def _load_pine_model(model_path, checkpoint, device,
                     lora_r=4, lora_alpha=8, lora_dropout=0.1,
                     lora_target_modules=None):
    """Auto-detects PEFT / DeepSpeed-Zero / plain state_dict checkpoint."""
    base = AutoModel.from_pretrained(model_path, trust_remote_code=True)

    # ---- format 1: PEFT save_pretrained ----
    if os.path.exists(os.path.join(checkpoint, "adapter_config.json")):
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, checkpoint)
        print(f"[load] PEFT adapter from {checkpoint}")
        return model.to(device)

    # ---- format 2: plain pytorch_model.bin ----
    plain = os.path.join(checkpoint, "pytorch_model.bin")
    if os.path.exists(plain):
        sd = torch.load(plain, map_location="cpu", weights_only=False)
        sd = _strip_prefix(sd)
        base.load_state_dict(sd, strict=False)
        print(f"[load] full state_dict from {plain}")
        return base.to(device)

    # ---- format 3: DeepSpeed Zero (mp_rank_00_model_states.pt) ----
    ds_model = os.path.join(checkpoint, "mp_rank_00_model_states.pt")
    if os.path.exists(ds_model):
        ds = torch.load(ds_model, map_location="cpu", weights_only=False)
        if isinstance(ds, dict):
            sd = ds.get("module") or ds.get("model") or ds.get("state_dict") or ds
        else:
            sd = ds
        sd = _strip_prefix(sd)

        # detect LoRA params (have "lora_A" / "lora_B" in name)
        has_lora = any("lora_" in k for k in sd.keys())
        if has_lora:
            from peft import LoraConfig, get_peft_model, TaskType
            if lora_target_modules is None:
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
            cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                target_modules=lora_target_modules, bias="none",
            )
            model = get_peft_model(base, cfg)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f"[load] DeepSpeed-Zero LoRA checkpoint from {ds_model}")
            print(f"       missing={len(missing)} unexpected={len(unexpected)}")
            return model.to(device)
        else:
            missing, unexpected = base.load_state_dict(sd, strict=False)
            print(f"[load] DeepSpeed-Zero full state_dict from {ds_model}")
            print(f"       missing={len(missing)} unexpected={len(unexpected)}")
            return base.to(device)

    raise FileNotFoundError(
        f"no recognized checkpoint format in {checkpoint}\n"
        f"  expected one of: adapter_config.json, pytorch_model.bin, "
        f"mp_rank_00_model_states.pt"
    )


# ----------------- graph utils -----------------

def hop_distances(edge_index, n_nodes, src_set):
    """Multi-source BFS. Returns int array of length n_nodes; -1 if unreachable."""
    adj = [[] for _ in range(n_nodes)]
    for u, v in edge_index.t().tolist():
        adj[u].append(v)
        adj[v].append(u)
    dist = np.full(n_nodes, -1, dtype=np.int64)
    q = deque()
    for s in src_set:
        if dist[s] == -1:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


# ----------------- main -----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--checkpoint", required=True,
                    help="path to PINE checkpoint folder (e.g. .../final)")
    ap.add_argument("--model_path", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--data_root", default="datasets")
    ap.add_argument("--max_length", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--lr_max_iter", type=int, default=2000)
    ap.add_argument("--max_L_report", type=int, default=8,
                    help="max hop distance to report per-bin ACC")
    ap.add_argument("--save_json", type=str, default="",
                    help="optional output path for per-bin metrics")
    ap.add_argument("--lora_r", type=int, default=4)
    ap.add_argument("--lora_alpha", type=int, default=8)
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # ---------- 1. load dataset ----------
    pt = os.path.join(args.data_root, args.dataset, f"{args.dataset}.pt")
    d = torch.load(pt, weights_only=False)
    texts = d["raw_texts"]
    labels = d["y"]
    edge_index = d["edge_index"]
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    labels = labels.astype(int)
    n_nodes = len(texts)

    # ---------- 2. deterministic split ----------
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n_nodes)
    n_test = int(round(n_nodes * args.test_ratio))
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    print(f"split: train={len(train_idx)}  test={len(test_idx)}")

    # ---------- 3. hop distances test -> nearest train ----------
    dist = hop_distances(edge_index, n_nodes, src_set=train_idx)
    test_L = dist[test_idx]
    print(f"hop-distance distribution (test nodes):")
    for L in range(1, args.max_L_report + 1):
        print(f"  L={L}: {int((test_L == L).sum())}")
    print(f"  L>{args.max_L_report}: {int((test_L > args.max_L_report).sum())}")
    print(f"  unreachable: {int((test_L < 0).sum())}")

    # ---------- 4. encode (baseline + PINE) ----------
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True,
                                              padding_side="left")
    print("[base] encoding nodes with zero-shot backbone ...")
    base_model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True).to(device)
    emb_base = encode_nodes(base_model, tokenizer, texts, device,
                            args.batch_size, args.max_length)
    del base_model
    torch.cuda.empty_cache()

    print("[pine] encoding nodes with trained checkpoint ...")
    pine_model = _load_pine_model(
        args.model_path, args.checkpoint, device,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    emb_pine = encode_nodes(pine_model, tokenizer, texts, device,
                            args.batch_size, args.max_length)
    del pine_model
    torch.cuda.empty_cache()

    # ---------- 5. LR predict & per-L ACC ----------
    def lr_acc(emb):
        clf = LogisticRegression(max_iter=args.lr_max_iter, n_jobs=-1)
        clf.fit(emb[train_idx], labels[train_idx])
        return clf.predict(emb[test_idx])

    pred_base = lr_acc(emb_base)
    pred_pine = lr_acc(emb_pine)

    print()
    print(f"{'L':>3s} {'#nodes':>7s} {'ACC_base':>9s} {'ACC_PINE':>9s} {'Δ':>7s}")
    print("-" * 40)
    bins = {}
    for L in range(1, args.max_L_report + 1):
        sel = test_L == L
        n = int(sel.sum())
        if n == 0:
            bins[L] = None
            print(f"{L:>3d} {n:>7d}     -        -        -")
            continue
        ab = accuracy_score(labels[test_idx][sel], pred_base[sel]) * 100
        ap = accuracy_score(labels[test_idx][sel], pred_pine[sel]) * 100
        bins[L] = {"n": n, "acc_base": ab, "acc_pine": ap, "delta": ap - ab}
        print(f"{L:>3d} {n:>7d} {ab:>8.2f}% {ap:>8.2f}% {(ap - ab):>+6.2f}%")

    # overall
    ab_all = accuracy_score(labels[test_idx], pred_base) * 100
    ap_all = accuracy_score(labels[test_idx], pred_pine) * 100
    print("-" * 40)
    print(f"all {len(test_idx):>7d} {ab_all:>8.2f}% {ap_all:>8.2f}% {(ap_all - ab_all):>+6.2f}%")

    # ---------- 6. save ----------
    if args.save_json:
        import json
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump({
                "dataset": args.dataset,
                "checkpoint": args.checkpoint,
                "overall": {"acc_base": ab_all, "acc_pine": ap_all, "delta": ap_all - ab_all},
                "by_L": bins,
            }, f, indent=2)
        print(f"\nsaved {args.save_json}")


if __name__ == "__main__":
    main()
