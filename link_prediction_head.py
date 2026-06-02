import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
from pathlib import Path
project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import json
import math
import random
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold

# 复用分类头的数据管道
from classification_head import TextDataset


class MLP_Decoder(nn.Module):
    """MLP解码器，用于链路预测"""
    def __init__(self, hdim, nclass=1):
        super(MLP_Decoder, self).__init__()
        self.hidden_layer = nn.Linear(hdim, 128)
        self.relu = nn.ReLU()
        self.final_layer = nn.Linear(128, nclass)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, h):
        h = self.relu(self.hidden_layer(h))
        output = self.sigmoid(self.final_layer(h))
        return output


class LinkPredictor(nn.Module):
    """链路预测器"""
    def __init__(self, embedding_dim, n_class=1):
        super(LinkPredictor, self).__init__()
        self.decoder = MLP_Decoder(embedding_dim, n_class)
    
    def forward(self, edge_emb):
        pred = self.decoder(edge_emb)
        return pred


def simple_collate_fn(batch):
    """简单的collate函数，用于链路预测"""
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask
    }


@dataclass
class LinkPredictionArguments:
    model_path: str = field(default=None)
    dataset_path: str = field(default="datasets/citeseer.pt")
    output_dir: str = field(default="link_prediction_results")
    batch_size: int = field(default=32)
    max_length: int = field(default=720)
    device_id: int = field(default=0)
    test_ratio: float = field(default=0.2)  # 8:2 划分
    random_state: int = field(default=42)
    n_runs: int = field(default=5)  # 多次运行次数
    confidence_level: float = field(default=0.95)  # 置信水平


def load_graph_for_link_pred(dataset_path: str, logger) -> Tuple[List[str], torch.Tensor, int]:
    if logger:
        logger.info(f"加载图数据集（用于链路预测）: {dataset_path}")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")

    data = torch.load(dataset_path, weights_only=False)
    edge_index = data['edge_index']  # [2, E]

    # 原始文本
    raw_texts = data['raw_texts']
    if isinstance(raw_texts, list):
        texts = raw_texts
    elif isinstance(raw_texts, dict):
        texts = [raw_texts[i] for i in sorted(raw_texts.keys())]
    else:
        raise ValueError(f"不支持的raw_texts格式: {type(raw_texts)}")

    num_nodes = int(edge_index.max().item()) + 1
    if logger:
        logger.info(f"图统计: 节点数={num_nodes}, 边数={edge_index.shape[1]}, 文本数={len(texts)}")
    return texts, edge_index, num_nodes


@torch.no_grad()
def generate_embeddings(model, tokenizer, texts: List[str], max_length: int, batch_size: int, device: torch.device, logger, prompt: str = "Description: ") -> torch.Tensor:
    dataset = TextDataset(texts, [0]*len(texts), tokenizer, max_length, prompt=prompt)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=simple_collate_fn)

    model.eval()
    all_embs: List[torch.Tensor] = []
    for batch in loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state

        # last token pooling（考虑左填充）
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            emb = last_hidden[:, -1]
        else:
            seq_len = attention_mask.sum(dim=1) - 1
            idx = torch.arange(last_hidden.size(0), device=last_hidden.device)
            emb = last_hidden[idx, seq_len]

        emb = F.normalize(emb, p=2, dim=1)
        all_embs.append(emb.to(torch.float32).cpu())

    embs = torch.cat(all_embs, dim=0).to(torch.float32)  # [N, H]
    if logger:
        logger.info(f"生成的节点嵌入: {embs.shape}")
    return embs


def _sample_negative_edges(num_nodes: int, num_neg: int, existing_edges_set: set, seed: int) -> List[Tuple[int, int]]:
    rnd = random.Random(seed)
    neg_edges = []
    tried = 0
    while len(neg_edges) < num_neg and tried < num_neg * 20:
        u = rnd.randrange(0, num_nodes)
        v = rnd.randrange(0, num_nodes)
        if u == v:
            tried += 1
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in existing_edges_set:
            tried += 1
            continue
        existing_edges_set.add((a, b))  # 防重复
        neg_edges.append((a, b))
        tried += 1
    return neg_edges


def evaluate_link_prediction(embeddings: torch.Tensor, edge_index: torch.Tensor, num_nodes: int, 
                            test_ratio: float = 0.2, seed: int = 42, device: torch.device = None,
                            mlp_epochs: int = 1000, logger=None):
    """
    使用MLP解码器进行链路预测评估
    
    Args:
        embeddings: 节点嵌入 [N, D]
        edge_index: 边索引 [2, E]
        num_nodes: 节点数
        test_ratio: 测试集比例
        seed: 随机种子
        device: 计算设备
        mlp_epochs: MLP训练轮数
        logger: 日志记录器
    """
    if device is None:
        device = embeddings.device
    
    # 无向边去重（将(u,v)统一为(u<v)）
    edges = edge_index.t().tolist()
    undirected = set()
    for u, v in edges:
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        undirected.add((a, b))
    edges = list(undirected)

    rnd = random.Random(seed)
    rnd.shuffle(edges)
    test_size = max(1, int(len(edges) * test_ratio))
    test_edges = edges[:test_size]
    train_edges = edges[test_size:]

    # 负样本与正样本同数
    existing = set(edges)
    train_neg_edges = _sample_negative_edges(num_nodes, len(train_edges), existing, seed+1)
    test_neg_edges = _sample_negative_edges(num_nodes, len(test_edges), existing, seed+2)

    # 构造边嵌入（节点嵌入逐元素乘积）
    def get_edge_embeddings(edge_list):
        edge_embs = []
        for u, v in edge_list:
            emb = embeddings[u] * embeddings[v]  # 逐元素乘积
            edge_embs.append(emb)
        return torch.stack(edge_embs) if edge_embs else torch.empty(0, embeddings.shape[1])
    
    # 训练集
    train_pos_embs = get_edge_embeddings(train_edges)
    train_neg_embs = get_edge_embeddings(train_neg_edges)
    train_embs = torch.cat([train_pos_embs, train_neg_embs], dim=0)
    train_labels = torch.cat([
        torch.ones(len(train_edges)),
        torch.zeros(len(train_neg_edges))
    ], dim=0)
    
    # 测试集
    test_pos_embs = get_edge_embeddings(test_edges)
    test_neg_embs = get_edge_embeddings(test_neg_edges)
    test_embs = torch.cat([test_pos_embs, test_neg_embs], dim=0)
    test_labels = torch.cat([
        torch.ones(len(test_edges)),
        torch.zeros(len(test_edges))
    ], dim=0)
    
    # 训练MLP分类器
    embedding_dim = embeddings.shape[1]
    model = LinkPredictor(embedding_dim, n_class=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    best_test_auc = 0
    best_test_ap = 0
    best_train_auc = 0
    best_train_ap = 0
    
    train_embs = train_embs.to(device)
    train_labels = train_labels.to(device)
    test_embs = test_embs.to(device)
    test_labels_cpu = test_labels.cpu().numpy()
    
    for epoch in range(mlp_epochs):
        model.train()
        optimizer.zero_grad()
        
        pred = model(train_embs).squeeze()
        loss = criterion(pred, train_labels)
        
        loss.backward()
        optimizer.step()
        
        # 评估
        if (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                # 测试集
                test_pred = model(test_embs).squeeze().cpu().numpy()
                test_auc = roc_auc_score(test_labels_cpu, test_pred)
                test_ap = average_precision_score(test_labels_cpu, test_pred)
                
                # 训练集
                train_pred = model(train_embs).squeeze().cpu().numpy()
                train_labels_cpu = train_labels.cpu().numpy()
                train_auc = roc_auc_score(train_labels_cpu, train_pred)
                train_ap = average_precision_score(train_labels_cpu, train_pred)
                
                if test_auc > best_test_auc:
                    best_test_auc = test_auc
                    best_test_ap = test_ap
                    best_train_auc = train_auc
                    best_train_ap = train_ap
                
                if logger and (epoch + 1) % 500 == 0:
                    logger.info(f"  MLP Epoch {epoch+1}/{mlp_epochs} - Loss: {loss.item():.4f}, "
                              f"Test AUC: {test_auc:.4f}, Test AP: {test_ap:.4f}")
    
    return {
        'train_auc': best_train_auc * 100,
        'train_ap': best_train_ap * 100,
        'test_auc': best_test_auc * 100,
        'test_ap': best_test_ap * 100,
        'num_train_pos': len(train_edges),
        'num_train_neg': len(train_neg_edges),
        'num_test_pos': len(test_edges),
        'num_test_neg': len(test_neg_edges)
    }


def evaluate_link_prediction_with_variance(embeddings: torch.Tensor, edge_index: torch.Tensor, num_nodes: int, 
                                         test_ratio: float = 0.2, n_runs: int = 5, base_seed: int = 42, 
                                         device: torch.device = None, mlp_epochs: int = 1000,
                                         logger=None) -> Dict:
    """
    多次运行链路预测评估，计算均值和标准差
    
    Args:
        embeddings: 节点嵌入
        edge_index: 边索引
        num_nodes: 节点数
        test_ratio: 测试集比例
        n_runs: 运行次数
        base_seed: 基础随机种子
        device: 计算设备
        mlp_epochs: MLP训练轮数
        logger: 日志记录器
    
    Returns:
        包含均值和标准差的字典
    """
    if device is None:
        device = embeddings.device
    
    if logger:
        logger.info(f"开始 {n_runs} 次链路预测评估（使用MLP解码器）...")
    
    all_results = []
    
    for run in range(n_runs):
        seed = base_seed + run
        if logger:
            logger.info(f"运行 {run + 1}/{n_runs} (种子: {seed})")
        
        result = evaluate_link_prediction(
            embeddings, edge_index, num_nodes, 
            test_ratio=test_ratio, seed=seed, device=device,
            mlp_epochs=mlp_epochs, logger=logger
        )
        all_results.append(result)
    
    # 计算统计量
    train_aucs = [r['train_auc'] for r in all_results]
    train_aps = [r['train_ap'] for r in all_results]
    test_aucs = [r['test_auc'] for r in all_results]
    test_aps = [r['test_ap'] for r in all_results]
    
    # 计算均值和标准差
    result = {
        'train_auc': float(np.mean(train_aucs)),
        'train_ap': float(np.mean(train_aps)),
        'test_auc': float(np.mean(test_aucs)),
        'test_ap': float(np.mean(test_aps)),
        'train_auc_std': float(np.std(train_aucs)),
        'train_ap_std': float(np.std(train_aps)),
        'test_auc_std': float(np.std(test_aucs)),
        'test_ap_std': float(np.std(test_aps)),
        'num_train_pos': all_results[0]['num_train_pos'],
        'num_train_neg': all_results[0]['num_train_neg'],
        'num_test_pos': all_results[0]['num_test_pos'],
        'num_test_neg': all_results[0]['num_test_neg']
    }
    
    if logger:
        logger.info(f"评估完成! 运行次数: {n_runs}")
        logger.info(f"训练AUC: {result['train_auc']:.2f} ± {result['train_auc_std']:.2f}")
        logger.info(f"训练AP: {result['train_ap']:.2f} ± {result['train_ap_std']:.2f}")
        logger.info(f"测试AUC: {result['test_auc']:.2f} ± {result['test_auc_std']:.2f}")
        logger.info(f"测试AP: {result['test_ap']:.2f} ± {result['test_ap_std']:.2f}")
    
    return result



