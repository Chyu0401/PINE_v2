#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
import re
import torch
from collections import defaultdict
from typing import Dict, List, Tuple
from tqdm import tqdm

SEED = 42
random.seed(SEED)

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def extract_segments_and_nl(rec: Dict, nl_rec: Dict) -> Tuple[List[List[int]], List[str]]:
    # 从 segmentation_result 中提取 segments
    segmentation_result = rec.get("segmentation_result", {})
    if segmentation_result is None:
        segmentation_result = {}
    
    segments = segmentation_result.get("segments", [])
    if segments is None:
        segments = []
    
    # 提取自然语言 segments
    nl_segments = nl_rec.get("natural_language_segments", [])
    if nl_segments is None:
        nl_segments = []
    
    cleaned_nl = [clean_text(desc) for desc in nl_segments]
    
    return segments, cleaned_nl

def build_contrastive_samples(
    high_split_path: str,
    low_split_path: str,
    high_nl_path: str,
    low_nl_path: str,
    filtered_low_path: str,
    output_path: str
):
    # 加载路径划分结果文件（列表格式）
    with open(high_split_path, 'r', encoding='utf-8') as f:
        high_results = json.load(f)
    
    with open(low_split_path, 'r', encoding='utf-8') as f:
        low_results = json.load(f)
    
    # 加载LLM过滤结果
    with open(filtered_low_path, 'r', encoding='utf-8') as f:
        filtered_low_results = json.load(f)

    with open(high_nl_path, 'r', encoding='utf-8') as f:
        high_nl_data = json.load(f)
        high_nl_results = high_nl_data.get("results", high_nl_data) if isinstance(high_nl_data, dict) else high_nl_data
    
    with open(low_nl_path, 'r', encoding='utf-8') as f:
        low_nl_data = json.load(f)
        low_nl_results = low_nl_data.get("results", low_nl_data) if isinstance(low_nl_data, dict) else low_nl_data
    
    # 构建LLM过滤结果映射 (path -> 是否通过过滤)
    filter_result_dict = {}
    for filtered_item in filtered_low_results:
        path_tuple = tuple(filtered_item['path'])
        llm_result = filtered_item.get('llm_filter_result', {})
        answer = llm_result.get('answer', 'false')
        filter_result_dict[path_tuple] = (answer == 'true')
    
    # 构建自然语言文本池和索引映射
    nl_text_pool = []
    nl_text_to_idx = {}
    
    def get_nl_idx(nl_text: str) -> int:
        """获取自然语言文本的索引，如果不存在则添加到池中"""
        if nl_text not in nl_text_to_idx:
            idx = len(nl_text_pool)
            nl_text_pool.append(nl_text)
            nl_text_to_idx[nl_text] = idx
        return nl_text_to_idx[nl_text]
    
    low_path_info = []
    start_node_to_low_segments = defaultdict(list)
    end_node_to_low_segments = defaultdict(list)
    

    segment_count_stats = defaultdict(int)
    skipped_not_filtered = 0
    skipped_not_two_segments = 0
    
    for path_idx, (rec, nl_rec) in enumerate(tqdm(zip(low_results, low_nl_results), desc="处理低多样性路径")):
        # 检查该路径是否通过LLM过滤
        path_tuple = tuple(rec.get('path', []))
        if not filter_result_dict.get(path_tuple, False):
            skipped_not_filtered += 1
            continue  # 只处理LLM过滤结果为true的路径
        
        result = extract_segments_and_nl(rec, nl_rec)
        segments, nl_descriptions = result
        segment_count_stats[len(segments)] += 1
        
        if len(segments) != 2:
            skipped_not_two_segments += 1
            continue
        
        low_path_info.append((path_idx, segments, nl_descriptions))
        for seg_idx, segment in enumerate(segments):
            if segment:
                start_node = segment[0]
                end_node = segment[-1]
                nl_text = nl_descriptions[seg_idx] if seg_idx < len(nl_descriptions) else ""
                nl_idx = get_nl_idx(nl_text)
                
                start_node_to_low_segments[start_node].append((path_idx, seg_idx, segment, nl_idx))
                end_node_to_low_segments[end_node].append((path_idx, seg_idx, segment, nl_idx))
    
    
    high_path_info = []
    start_node_to_high_paths = defaultdict(list)
    
    high_segment_stats = defaultdict(int)

    for path_idx, (rec, nl_rec) in enumerate(tqdm(zip(high_results, high_nl_results), desc="处理高多样性路径")):
        result = extract_segments_and_nl(rec, nl_rec)
        segments, nl_descriptions = result
        high_segment_stats[len(segments)] += 1
        
        if len(segments) < 2:
            continue
        high_path_info.append((path_idx, segments, nl_descriptions))
        for segment in segments:
            if segment:
                start_node = segment[0]
                start_node_to_high_paths[start_node].append((path_idx, segments, nl_descriptions))
    
    training_samples = []
    skipped_no_positive = 0
    skipped_no_negative = 0
    
    for path_idx, segments, nl_descriptions in tqdm(low_path_info, desc="遍历低多样性路径"):
        # query: 第一段segment
        query_segment = segments[0]
        query_nl = nl_descriptions[0] if len(nl_descriptions) > 0 else ""
        
        if not query_segment or not query_nl:
            continue
        
        query_start = query_segment[0]
        query_end = query_segment[-1]
        
        # ==================== 构建正样本 ====================
        positives = []
        # d+_1: 同一路径的第二段segment
        if len(segments) >= 2 and len(nl_descriptions) >= 2:
            second_segment = segments[1]
            second_nl = nl_descriptions[1]
            if second_segment and second_nl:
                positives.append({
                    "type": "d+_1",
                    "description": "同一低多样性路径的第二段",
                    "segment": second_segment,
                    "nl_idx": get_nl_idx(second_nl),
                    "source_path_idx": path_idx
                })
        
        # d+_2: 其他低多样性路径的segment，起点或终点与query的起点相同
        for other_path_idx, other_seg_idx, other_segment, other_nl_idx in start_node_to_low_segments[query_start]:
            # 排除自己
            if other_path_idx == path_idx and other_seg_idx == 0:
                continue
            
            positives.append({
                "type": "d+_2",
                "description": "起点与query起点相同的低多样性segment",
                "segment": other_segment,
                "nl_idx": other_nl_idx,
                "source_path_idx": other_path_idx,
                "segment_idx": other_seg_idx
            })
        
        for other_path_idx, other_seg_idx, other_segment, other_nl_idx in end_node_to_low_segments[query_start]:
            # 排除自己
            if other_path_idx == path_idx and other_seg_idx == 0:
                continue
            
            # 避免重复添加
            already_added = any(
                p["source_path_idx"] == other_path_idx and 
                p.get("segment_idx") == other_seg_idx 
                for p in positives
            )
            if already_added:
                continue
            
            positives.append({
                "type": "d+_2",
                "description": "终点与query起点相同的低多样性segment",
                "segment": other_segment,
                "nl_idx": other_nl_idx,
                "source_path_idx": other_path_idx,
                "segment_idx": other_seg_idx
            })
        
        if not positives:
            skipped_no_positive += 1
            continue
        
        # ==================== 构建负样本 ====================
        negatives = []
        
        # d-_1: 与query同起点的高多样性路径的最后一段segment
        d_neg_1_candidates = []
        for high_path_idx, high_segments, high_nl_descriptions in start_node_to_high_paths[query_start]:
            if high_segments:
                last_segment = high_segments[-1]
                last_nl = high_nl_descriptions[-1] if len(high_nl_descriptions) > 0 else ""
                
                if last_segment and last_nl:
                    d_neg_1_candidates.append({
                        "type": "d-_1",
                        "description": "与query同起点的高多样性路径的最后一段",
                        "segment": last_segment,
                        "nl_idx": get_nl_idx(last_nl),
                        "source_path_idx": high_path_idx,
                        "end_node": last_segment[-1]
                    })
        
        # 为每个d-_1查找对应的d-_2
        for d_neg_1 in d_neg_1_candidates:
            negatives.append(d_neg_1)
            
            # d-_2: 与d-_1终点相连的低多样性segment
            d_neg_1_end = d_neg_1["end_node"]
            
            # 起点与d-_1终点相连
            for other_path_idx, other_seg_idx, other_segment, other_nl_idx in start_node_to_low_segments[d_neg_1_end]:
                negatives.append({
                    "type": "d-_2",
                    "description": "起点与d-_1终点相连的低多样性segment",
                    "segment": other_segment,
                    "nl_idx": other_nl_idx,
                    "source_path_idx": other_path_idx,
                    "segment_idx": other_seg_idx
                })
            
            # 终点与d-_1终点相连
            for other_path_idx, other_seg_idx, other_segment, other_nl_idx in end_node_to_low_segments[d_neg_1_end]:
                # 避免重复
                already_added = any(
                    n["type"] == "d-_2" and
                    n["source_path_idx"] == other_path_idx and 
                    n.get("segment_idx") == other_seg_idx 
                    for n in negatives
                )
                if already_added:
                    continue
                
                negatives.append({
                    "type": "d-_2",
                    "description": "终点与d-_1终点相连的低多样性segment",
                    "segment": other_segment,
                    "nl_idx": other_nl_idx,
                    "source_path_idx": other_path_idx,
                    "segment_idx": other_seg_idx
                })
        
        if not negatives:
            skipped_no_negative += 1
        
        sample = {
            "sample_id": len(training_samples),
            "source_path_idx": path_idx,
            "query": {
                "segment": query_segment,
                "nl_idx": get_nl_idx(query_nl),
                "start_node": query_start,
                "end_node": query_end
            },
            "positives": positives,
            "negatives": negatives,
            "num_positives": len(positives),
            "num_negatives": len(negatives)
        }
        
        training_samples.append(sample)
    
    output_data = {
        "metadata": {
            "total_samples": len(training_samples),
            "total_unique_nl_texts": len(nl_text_pool),
            "statistics": {
                "training_samples": len(training_samples),
                "avg_positives_per_sample": sum(s["num_positives"] for s in training_samples) / len(training_samples) if training_samples else 0,
                "avg_negatives_per_sample": sum(s["num_negatives"] for s in training_samples) / len(training_samples) if training_samples else 0,
            },
        },
        "nl_text_pool": nl_text_pool,
        "samples": training_samples
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser(description='构建对比学习训练样本')
    parser.add_argument('--dataset', type=str, default='arxiv', help='数据集名称')
    parser.add_argument('--anchors', type=int, default=10, help='每个类的anchor数量')
    parser.add_argument('--cuttoff', type=float, default=0.00001, help='路径选择的cutoff阈值')
    
    args = parser.parse_args()
    
    dataset_path = f'./datasets/{args.dataset}/{args.dataset}.pt'
    data_dict = torch.load(dataset_path, weights_only=False)
    labels = data_dict['y']
    num_classes = labels.max().item() + 1
    num_anchors = args.anchors * num_classes

    high_split = f'./datasets/{args.dataset}/{args.dataset}_split_high_diversity_paths_{num_anchors}_{args.cuttoff}.json'
    low_split = f'./datasets/{args.dataset}/{args.dataset}_split_low_diversity_paths_{num_anchors}_{args.cuttoff}.json'
    filtered_low = f'./datasets/{args.dataset}/{args.dataset}_filtered_low_diversity_paths_{num_anchors}_{args.cuttoff}.json'
    high_nl = f'./datasets/{args.dataset}/{args.dataset}_high_nl_paths_{num_anchors}_{args.cuttoff}.json'
    low_nl = f'./datasets/{args.dataset}/{args.dataset}_low_nl_paths_{num_anchors}_{args.cuttoff}.json'
    output = f'./datasets/{args.dataset}/{args.dataset}_contrastive_samples_{num_anchors}_{args.cuttoff}.json'
    
    build_contrastive_samples(high_split_path=high_split,low_split_path=low_split,high_nl_path=high_nl,low_nl_path=low_nl,filtered_low_path=filtered_low,output_path=output)

if __name__ == "__main__":
    main()

