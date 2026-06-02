#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-GPU (e.g. 1x A100-80G) variant of contrastive_train.py.

Differences vs. the original:
  - No DeepSpeed: model lives on a single device; uses bf16 autocast.
  - No torch.distributed / DistributedSampler / barrier / broadcast.
  - Checkpoints are saved with plain torch.save / PEFT save_pretrained
    (no DeepSpeed-format shards).
Everything else (model, loss, data, eval) is unchanged.
"""

import argparse
import json
import gc
import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import random
import numpy as np

from clustering_head import KMeansClusteringHead
from build_contrastive_data import build_contrastive_samples
from classification_head import evaluate_embeddings_with_classification, load_text_data
from link_prediction_head import load_graph_for_link_pred, generate_embeddings, evaluate_link_prediction_with_variance

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ===== Tokenizer cache helpers =====
def _build_token_cache(tokenizer, texts, max_length, desc="cache"):
    logger.info(f"开始构建 token cache ({desc})，文本数={len(texts)}")
    cache = []
    bs = 1024
    for start in range(0, len(texts), bs):
        end = min(start + bs, len(texts))
        batch_texts = texts[start:end]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
        )
        for ids, mask in zip(enc["input_ids"], enc["attention_mask"]):
            cache.append({
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            })
    logger.info(f"token cache 构建完成 ({desc})")
    return cache


def _pad_batch_from_cache(samples, device):
    input_ids = pad_sequence([s["input_ids"] for s in samples], batch_first=True, padding_value=0)
    attention_mask = pad_sequence([s["attention_mask"] for s in samples], batch_first=True, padding_value=0)
    return {
        "input_ids": input_ids.to(device, non_blocking=True),
        "attention_mask": attention_mask.to(device, non_blocking=True),
    }


class PathEncoder:
    def __init__(self, model_path, max_length=512, use_gradient_checkpointing=False,
                 use_lora=False, lora_r=8, lora_alpha=16, lora_dropout=0.1, lora_target_modules=None):
        self.max_length = max_length
        self.use_lora = use_lora

        if os.path.exists(model_path):
            logger.info(f"从本地路径加载tokenizer: {model_path}")
        else:
            logger.info(f"从远程仓库下载tokenizer: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        if os.path.exists(model_path):
            logger.info(f"从本地路径加载模型: {model_path}")
        else:
            logger.info(f"从远程仓库下载模型: {model_path}")
        base_model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

        if self.use_lora:
            if lora_target_modules is None:
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                bias="none",
            )
            self.model = get_peft_model(base_model, lora_config)
            self.model.print_trainable_parameters()
            self.model.enable_input_require_grads()
        else:
            self.model = base_model

        if use_gradient_checkpointing and hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, pos_margin=0.1, neg_margin=0.1, no_mask=False):
        super().__init__()
        self.temperature = temperature
        self.pos_margin = pos_margin
        self.neg_margin = neg_margin
        self.no_mask = no_mask   # W3 ablation: disable false-pos / false-neg masking

    def forward(self, query_embeds, pos_main_list, pos_hard_list,
                neg_main_list, neg_hard_list):
        batch_size = query_embeds.size(0)
        losses = []

        for i in range(batch_size):
            query = query_embeds[i:i+1]

            if len(pos_main_list[i]) == 0:
                raise ValueError(f"Sample {i} has no positive main samples! Loss cannot be computed.")

            # ========== 正样本得分 pos ==========
            all_pos_scores = []

            pos_main_tensor = torch.cat(pos_main_list[i], dim=0)
            pos_main_sims = F.cosine_similarity(query, pos_main_tensor, dim=1)
            pos_main_scores = torch.exp(pos_main_sims / self.temperature)
            all_pos_scores.append(pos_main_scores)
            pos_main_sim = pos_main_sims[0]

            if len(pos_hard_list[i]) > 0:
                pos_hard_tensor = torch.cat(pos_hard_list[i], dim=0)
                pos_hard_sims = F.cosine_similarity(query, pos_hard_tensor, dim=1)
                if self.no_mask:
                    p_masks = torch.ones_like(pos_hard_sims)
                else:
                    p_masks = (pos_hard_sims >= pos_main_sim - self.pos_margin).float()
                pos_hard_scores = p_masks * torch.exp(pos_hard_sims / self.temperature)
                all_pos_scores.append(pos_hard_scores)

            if all_pos_scores:
                pos_score = torch.cat(all_pos_scores, dim=0).sum()
            else:
                pos_score = query.sum() * 0.0

            # ========== 负样本得分 neg ==========
            all_neg_scores = []

            def _neg_mask(sims_or_sim):
                if self.no_mask:
                    return torch.ones_like(sims_or_sim)
                return (sims_or_sim <= pos_main_sim + self.neg_margin).float()

            if len(neg_main_list[i]) > 0:
                neg_main_tensor = torch.cat(neg_main_list[i], dim=0)
                neg_main_sims = F.cosine_similarity(query, neg_main_tensor, dim=1)
                n_masks = _neg_mask(neg_main_sims)
                neg_main_scores = n_masks * torch.exp(neg_main_sims / self.temperature)
                all_neg_scores.append(neg_main_scores)

            if len(neg_hard_list[i]) > 0:
                neg_hard_tensor = torch.cat(neg_hard_list[i], dim=0)
                neg_hard_sims = F.cosine_similarity(query, neg_hard_tensor, dim=1)
                n_masks = _neg_mask(neg_hard_sims)
                neg_hard_scores = n_masks * torch.exp(neg_hard_sims / self.temperature)
                all_neg_scores.append(neg_hard_scores)

            for j in range(batch_size):
                if j != i:
                    other_query = query_embeds[j:j+1]
                    sim = F.cosine_similarity(query, other_query, dim=1).squeeze()
                    mask = _neg_mask(sim)
                    all_neg_scores.append((mask * torch.exp(sim / self.temperature)).unsqueeze(0))

            if len(pos_main_list[i]) > 0:
                curr_pos_tensor = torch.cat(pos_main_list[i], dim=0)
                curr_pos = curr_pos_tensor[0:1]
                for j in range(batch_size):
                    if j != i and len(pos_main_list[j]) > 0:
                        other_pos_tensor = torch.cat(pos_main_list[j], dim=0)
                        other_pos = other_pos_tensor[0:1]
                        sim = F.cosine_similarity(curr_pos, other_pos, dim=1).squeeze()
                        mask = _neg_mask(sim)
                        all_neg_scores.append((mask * torch.exp(sim / self.temperature)).unsqueeze(0))

            for j in range(batch_size):
                if j != i and len(pos_main_list[j]) > 0:
                    other_pos_tensor = torch.cat(pos_main_list[j], dim=0)
                    other_pos = other_pos_tensor[0:1]
                    sim = F.cosine_similarity(query, other_pos, dim=1).squeeze()
                    mask = _neg_mask(sim)
                    all_neg_scores.append((mask * torch.exp(sim / self.temperature)).unsqueeze(0))

            if all_neg_scores:
                neg_score = torch.cat(all_neg_scores, dim=0).sum()
            else:
                neg_score = query.sum() * 0.0

            loss = -torch.log(pos_score / (pos_score + neg_score + 1e-8))
            losses.append(loss)

        return torch.stack(losses).mean()


class ContrastiveDataset(Dataset):
    def __init__(self, data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.nl_text_pool = data['nl_text_pool']
        self.samples = data['samples']

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'query_segment': sample['query']['segment'],
            'query_nl_idx': sample['query']['nl_idx'],
            'positives': sample['positives'],
            'negatives': sample['negatives']
        }


def train_epoch(model, dataloader, nl_text_pool, token_cache_query, token_cache_other,
                criterion, optimizer, device, epoch, total_epochs, max_length,
                grad_clip=1.0, amp_dtype=torch.bfloat16, other_chunk_size=8):
    model.train()
    total_loss = 0
    num_batches = len(dataloader)

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}/{total_epochs}", ncols=100, leave=True)

    for batch_idx, batch in enumerate(progress_bar, 1):
        query_nl_indices = []
        other_nl_indices = []
        other_meta = []

        for sample_idx, sample in enumerate(batch):
            nl_idx = sample['query_nl_idx']
            query_nl_indices.append(nl_idx)
            for pos in sample['positives']:
                other_nl_indices.append(pos['nl_idx'])
                other_meta.append(('pos', pos['type'], sample_idx))
            for neg in sample['negatives']:
                other_nl_indices.append(neg['nl_idx'])
                other_meta.append(('neg', neg['type'], sample_idx))

        batch_size = len(batch)
        max_count = len(other_nl_indices)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda', dtype=amp_dtype):
            # Query encode (via cache)
            query_cache_items = [token_cache_query[i] for i in query_nl_indices]
            inputs_q = _pad_batch_from_cache(query_cache_items, device)
            outputs_q = model(**inputs_q)
            q_last_hidden = outputs_q.last_hidden_state
            q_mask = inputs_q["attention_mask"].unsqueeze(-1).float()
            query_embeds = (q_last_hidden * q_mask).sum(dim=1) / torch.clamp(q_mask.sum(dim=1), min=1e-9)

            if max_count > 0:
                chunks = []
                with torch.no_grad():
                    for start in range(0, len(other_nl_indices), other_chunk_size):
                        end = min(start + other_chunk_size, len(other_nl_indices))
                        batch_ids = other_nl_indices[start:end]
                        cache_items = [token_cache_other[i] for i in batch_ids]
                        batch_inputs = _pad_batch_from_cache(cache_items, device)
                        batch_outputs = model(**batch_inputs, use_cache=False)
                        n_last_hidden = batch_outputs.last_hidden_state
                        n_mask = batch_inputs["attention_mask"].unsqueeze(-1).float()
                        n_embeds = (n_last_hidden * n_mask).sum(dim=1) / torch.clamp(n_mask.sum(dim=1), min=1e-9)
                        chunks.append(n_embeds.detach())
                other_embeds = torch.cat(chunks, dim=0)
            else:
                other_embeds = torch.empty((0, query_embeds.size(1)), device=device)

            pos_main_indices = {i: [] for i in range(batch_size)}
            pos_hard_indices = {i: [] for i in range(batch_size)}
            neg_main_indices = {i: [] for i in range(batch_size)}
            neg_hard_indices = {i: [] for i in range(batch_size)}

            for idx_o in range(len(other_nl_indices)):
                kind, subtype, sample_idx = other_meta[idx_o]
                if kind == 'pos':
                    if subtype == 'd+_1':
                        pos_main_indices[sample_idx].append(idx_o)
                    else:
                        pos_hard_indices[sample_idx].append(idx_o)
                else:
                    if subtype == 'd-_1':
                        neg_main_indices[sample_idx].append(idx_o)
                    else:
                        neg_hard_indices[sample_idx].append(idx_o)

            def build_lists_from_other(indices_dict):
                res = []
                for i in range(batch_size):
                    idxs = indices_dict.get(i, [])
                    if len(idxs) > 0:
                        tensors = [other_embeds[k:k+1] for k in idxs]
                        res.append(tensors)
                    else:
                        res.append([])
                return res

            pos_main_list = build_lists_from_other(pos_main_indices)
            pos_hard_list = build_lists_from_other(pos_hard_indices)
            neg_main_list = build_lists_from_other(neg_main_indices)
            neg_hard_list = build_lists_from_other(neg_hard_indices)

            loss = criterion(query_embeds, pos_main_list, pos_hard_list, neg_main_list, neg_hard_list)

        loss.backward()
        if grad_clip and grad_clip > 0:
            trainable = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()

        total_loss += loss.item()

        try:
            del query_nl_indices, other_nl_indices, other_meta
            del pos_main_list, pos_hard_list, neg_main_list, neg_hard_list
            del pos_main_indices, pos_hard_indices, neg_main_indices, neg_hard_indices
        except Exception:
            pass

        if batch_idx % 10 == 0 or batch_idx == num_batches:
            avg_loss = total_loss / batch_idx
            progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})

    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return total_loss / num_batches


def evaluate_downstream_tasks(model, tokenizer, dataset_path, device, max_length=512, batch_size=8):
    model_to_eval = model.module if hasattr(model, 'module') else model
    model_to_eval.eval()

    texts, labels = load_text_data(dataset_path, logger=None)
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels, dtype=torch.long)
    texts_for_link, edge_index, num_nodes = load_graph_for_link_pred(dataset_path, logger=None)

    with torch.no_grad():
        embeddings = generate_embeddings(
            model_to_eval, tokenizer, texts_for_link,
            max_length, batch_size, device,
            logger=None, prompt=""
        )

    logger.info("评估分类任务...")
    cls_results = evaluate_embeddings_with_classification(
        embeddings.cpu().numpy(),
        labels,
        test_repeat=5
    )

    logger.info("评估链路预测任务...")
    link_results = evaluate_link_prediction_with_variance(
        embeddings, edge_index, num_nodes,
        test_ratio=0.2, n_runs=5, device=device,
        mlp_epochs=1000, logger=None
    )

    logger.info("评估聚类任务...")
    num_clusters = int(labels.max().item() + 1)
    cluster_head = KMeansClusteringHead(num_clusters=num_clusters, use_minibatch=True)
    cluster_results = cluster_head.evaluate(
        embeddings=embeddings,
        labels=torch.from_numpy(labels) if not torch.is_tensor(labels) else labels
    )

    results = {
        'classification': cls_results,
        'link_prediction': link_results,
        'clustering': cluster_results
    }

    logger.info(f"  分类 - Acc: {cls_results['test_acc_mean']:.2f}±{cls_results['test_acc_std']:.2f}, "
                f"Micro-F1: {cls_results['test_micro_f1_mean']:.2f}±{cls_results['test_micro_f1_std']:.2f}, "
                f"Macro-F1: {cls_results['test_macro_f1_mean']:.2f}±{cls_results['test_macro_f1_std']:.2f}")
    logger.info(f"  链路 - AUC: {link_results['test_auc']:.2f}±{link_results['test_auc_std']:.2f}, "
                f"AP: {link_results['test_ap']:.2f}±{link_results['test_ap_std']:.2f}")
    logger.info(
        f"  聚类 - "
        f"NMI: {cluster_results['NMI_mean']:.4f}±{cluster_results['NMI_std']:.4f}, "
        f"ARI: {cluster_results['ARI_mean']:.4f}±{cluster_results['ARI_std']:.4f}, "
        f"F1: {cluster_results['F1_mean']:.4f}±{cluster_results['F1_std']:.4f}, "
        f"ACC: {cluster_results['ACC_mean']:.4f}±{cluster_results['ACC_std']:.4f}"
    )

    model.train()
    return results


def _append_to_results_file(results_file, training_results, config_tag):
    import copy
    frozen_results = copy.deepcopy(training_results)
    if config_tag:
        frozen_results['config_tag'] = config_tag

    all_results = []
    if os.path.exists(results_file):
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                all_results = json.load(f)
                if not isinstance(all_results, list):
                    all_results = []
        except (json.JSONDecodeError, ValueError):
            all_results = []

    updated = False
    for i, item in enumerate(all_results):
        if isinstance(item, dict) and item.get('config_tag') == config_tag:
            all_results[i] = frozen_results
            updated = True
            break
    if not updated:
        all_results.append(frozen_results)

    results_dir = os.path.dirname(results_file)
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logger.info(f"结果已写入: {results_file} (配置: {config_tag})")


def _save_checkpoint(model, output_dir, tag, use_lora):
    """Plain torch / PEFT checkpoint. Replaces DeepSpeed model.save_checkpoint()."""
    ckpt_dir = os.path.join(output_dir, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    underlying = model.module if hasattr(model, 'module') else model
    if use_lora and hasattr(underlying, 'save_pretrained'):
        underlying.save_pretrained(ckpt_dir)
    else:
        torch.save(underlying.state_dict(), os.path.join(ckpt_dir, 'pytorch_model.bin'))
    logger.info(f"checkpoint saved: {ckpt_dir}")


def prepare_contrastive_samples(args):
    # base dir holds the original .pt; data dir holds the stage-1/2 jsons
    # (different only when --data_subdir points to an ablation variant).
    base_dir = f'datasets/{args.dataset}'
    data_dir = os.path.join(base_dir, args.data_subdir) if args.data_subdir else base_dir
    dataset_path = f'{base_dir}/{args.dataset}.pt'
    data_dict = torch.load(dataset_path, weights_only=False)
    labels = data_dict['y']
    num_classes = labels.max().item() + 1
    num_anchors = args.anchors * num_classes

    high_split = f'{data_dir}/{args.dataset}_split_high_diversity_paths_{num_anchors}_{args.cuttoff}.json'
    low_split = f'{data_dir}/{args.dataset}_split_low_diversity_paths_{num_anchors}_{args.cuttoff}.json'
    filtered_low = f'{data_dir}/{args.dataset}_filtered_low_diversity_paths_{num_anchors}_{args.cuttoff}.json'
    high_nl = f'{data_dir}/{args.dataset}_high_nl_paths_{num_anchors}_{args.cuttoff}.json'
    low_nl = f'{data_dir}/{args.dataset}_low_nl_paths_{num_anchors}_{args.cuttoff}.json'
    samples_file = f'{data_dir}/{args.dataset}_contrastive_samples_{num_anchors}_{args.cuttoff}.json'

    if os.path.exists(samples_file):
        logger.info(f"使用已存在的对比学习样本文件: {samples_file}")
    else:
        logger.info("构建对比学习样本...")
        build_contrastive_samples(
            high_split_path=high_split,
            low_split_path=low_split,
            high_nl_path=high_nl,
            low_nl_path=low_nl,
            filtered_low_path=filtered_low,
            output_path=samples_file
        )
        logger.info(f"样本构建完成: {samples_file}")
    return samples_file


def main():
    parser = argparse.ArgumentParser(description='对比学习训练 (单卡)')
    parser.add_argument('--dataset', type=str, default='cora')
    parser.add_argument('--anchors', type=int, default=20)
    parser.add_argument('--cuttoff', type=float, default=0.02)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--temperature', type=float, default=0.07)
    parser.add_argument('--pos_margin', type=float, default=0.1)
    parser.add_argument('--neg_margin', type=float, default=0.1)
    parser.add_argument('--model_path', type=str, default='Qwen/Qwen3-Embedding-0.6B')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    parser.add_argument('--eval_epochs', type=int, default=1)
    parser.add_argument('--skip_baseline_eval', action='store_true')
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--use_lora', action='store_true')
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.1)
    parser.add_argument('--lora_target_modules', type=str, nargs='+', default=None)
    parser.add_argument('--results_file', type=str, default=None)
    parser.add_argument('--config_tag', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='gradient clipping max-norm; set <=0 to disable.')
    parser.add_argument('--other_chunk_size', type=int, default=8,
                        help='chunk size for encoding non-query samples; raise for 80G card.')
    parser.add_argument('--amp_dtype', type=str, default='bf16', choices=['bf16', 'fp16', 'fp32'])
    parser.add_argument('--no_mask', action='store_true',
                        help='W3 ablation: disable false-pos/false-neg masking in ContrastiveLoss.')
    parser.add_argument('--data_subdir', type=str, default='',
                        help='optional subdir under datasets/{ds}/ to load stage-1/2 jsons from '
                             '(e.g. "ablation/whole"). The .pt file is always read from datasets/{ds}/.')
    args = parser.parse_args()

    # ----- seeding -----
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ----- device -----
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"using device: {device} (count={torch.cuda.device_count()})")

    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.amp_dtype]

    # ----- data -----
    samples_file = prepare_contrastive_samples(args)
    with open(samples_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    nl_text_pool = data['nl_text_pool']

    dataset = ContrastiveDataset(samples_file)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda x: x,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    # ----- tokenizer + token cache -----
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    token_cache_query = _build_token_cache(tokenizer, nl_text_pool, max_length=args.max_length, desc="query")
    token_cache_other = _build_token_cache(tokenizer, nl_text_pool, max_length=256, desc="other")

    # ----- model -----
    encoder = PathEncoder(
        args.model_path,
        max_length=args.max_length,
        use_gradient_checkpointing=False,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules
    )
    model = encoder.model.to(device)

    criterion = ContrastiveLoss(
        temperature=args.temperature,
        pos_margin=args.pos_margin,
        neg_margin=args.neg_margin,
        no_mask=args.no_mask,
    )
    if args.no_mask:
        logger.info("[ablation] mask DISABLED (no_mask=True)")
    if args.data_subdir:
        logger.info(f"[ablation] data_subdir = {args.data_subdir}")

    # ----- optimizer -----
    if args.use_lora:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    logger.info(f"开始训练 - 数据集: {args.dataset}")

    # ----- output paths -----
    training_results = {
        'config': {
            'dataset': args.dataset,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'temperature': args.temperature,
            'seed': args.seed,
        },
        'eval_results': []
    }

    dataset_path = f'datasets/{args.dataset}/{args.dataset}.pt'
    dataset_dir = f'datasets/{args.dataset}'

    if not args.config_tag:
        lora_suffix = f"-lora{args.lora_r}" if args.use_lora else ""
        args.config_tag = f"{args.dataset}-temp{args.temperature}-lr{args.lr}-bs{args.batch_size}{lora_suffix}"
    if not args.results_file:
        args.results_file = f"{dataset_dir}/contrastive_training_results.json"
    args.output_dir = f"{dataset_dir}/checkpoints/{args.config_tag}"

    # ----- optional baseline eval -----
    if not args.skip_baseline_eval:
        logger.info("训练前评估（Baseline）")
        baseline_results = evaluate_downstream_tasks(
            model, tokenizer, dataset_path, args.device,
            max_length=args.max_length, batch_size=8
        )
        logger.info("=" * 70)

        if baseline_results:
            baseline_summary = {
                'classification': {
                    'acc': f"{baseline_results['classification']['test_acc_mean']:.2f}±{baseline_results['classification']['test_acc_std']:.2f}",
                    'micro_f1': f"{baseline_results['classification']['test_micro_f1_mean']:.2f}±{baseline_results['classification']['test_micro_f1_std']:.2f}",
                    'macro_f1': f"{baseline_results['classification']['test_macro_f1_mean']:.2f}±{baseline_results['classification']['test_macro_f1_std']:.2f}"
                },
                'link_prediction': {
                    'auc': f"{baseline_results['link_prediction']['test_auc']:.2f}±{baseline_results['link_prediction']['test_auc_std']:.2f}",
                    'ap': f"{baseline_results['link_prediction']['test_ap']:.2f}±{baseline_results['link_prediction']['test_ap_std']:.2f}"
                },
                'clustering': {
                    'nmi': f"{baseline_results['clustering']['NMI_mean']:.4f}±{baseline_results['clustering']['NMI_std']:.4f}",
                    'ari': f"{baseline_results['clustering']['ARI_mean']:.4f}±{baseline_results['clustering']['ARI_std']:.4f}",
                    'f1': f"{baseline_results['clustering']['F1_mean']:.4f}±{baseline_results['clustering']['F1_std']:.4f}",
                    'acc': f"{baseline_results['clustering']['ACC_mean']:.4f}±{baseline_results['clustering']['ACC_std']:.4f}"
                }
            }
            training_results['baseline'] = baseline_summary
            _append_to_results_file(args.results_file, training_results, args.config_tag)

    logger.info("=" * 70)
    logger.info("开始训练...")

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_epoch(
            model,
            dataloader,
            nl_text_pool,
            token_cache_query,
            token_cache_other,
            criterion,
            optimizer,
            args.device,
            epoch,
            args.epochs,
            args.max_length,
            grad_clip=args.grad_clip,
            amp_dtype=amp_dtype,
            other_chunk_size=args.other_chunk_size,
        )
        logger.info(f"Epoch {epoch}/{args.epochs} - 平均损失: {avg_loss:.4f}")

        need_eval = (epoch % args.eval_epochs == 0) or (epoch == args.epochs)
        if need_eval:
            logger.info("-" * 70)
            logger.info(f"Epoch {epoch} 评估开始")
            epoch_results = evaluate_downstream_tasks(
                model, tokenizer, dataset_path, args.device,
                max_length=args.max_length, batch_size=8
            )
            if epoch_results:
                logger.info(
                    f"Epoch {epoch} 评估完成 | "
                    f"Acc={epoch_results['classification']['test_acc_mean']:.2f}, "
                    f"AUC={epoch_results['link_prediction']['test_auc']:.2f}"
                )
                epoch_summary = {
                    'epoch': epoch,
                    'classification': {
                        'acc': f"{epoch_results['classification']['test_acc_mean']:.2f}±{epoch_results['classification']['test_acc_std']:.2f}",
                        'micro_f1': f"{epoch_results['classification']['test_micro_f1_mean']:.2f}±{epoch_results['classification']['test_micro_f1_std']:.2f}",
                        'macro_f1': f"{epoch_results['classification']['test_macro_f1_mean']:.2f}±{epoch_results['classification']['test_macro_f1_std']:.2f}"
                    },
                    'link_prediction': {
                        'auc': f"{epoch_results['link_prediction']['test_auc']:.2f}±{epoch_results['link_prediction']['test_auc_std']:.2f}",
                        'ap': f"{epoch_results['link_prediction']['test_ap']:.2f}±{epoch_results['link_prediction']['test_ap_std']:.2f}"
                    },
                    'clustering': {
                        'nmi': f"{epoch_results['clustering']['NMI_mean']:.4f}±{epoch_results['clustering']['NMI_std']:.4f}",
                        'ari': f"{epoch_results['clustering']['ARI_mean']:.4f}±{epoch_results['clustering']['ARI_std']:.4f}",
                        'f1': f"{epoch_results['clustering']['F1_mean']:.4f}±{epoch_results['clustering']['F1_std']:.4f}",
                        'acc': f"{epoch_results['clustering']['ACC_mean']:.4f}±{epoch_results['clustering']['ACC_std']:.4f}"
                    }
                }
                training_results['eval_results'].append(epoch_summary)
                logger.info(f"Epoch {epoch} 评估结果已写入文件")
                _append_to_results_file(args.results_file, training_results, args.config_tag)

        os.makedirs(args.output_dir, exist_ok=True)
        _save_checkpoint(model, args.output_dir, tag=f"epoch_{epoch}", use_lora=args.use_lora)

    _save_checkpoint(model, args.output_dir, tag="final", use_lora=args.use_lora)
    _append_to_results_file(args.results_file, training_results, args.config_tag)
    logger.info("=" * 70)
    logger.info("训练完成！")


if __name__ == "__main__":
    main()
