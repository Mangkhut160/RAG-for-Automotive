# -*- coding: utf-8 -*-
"""
Step 2: 计算检索质量指标
读取标注完成的数据，计算MRR、Hits@K、NDCG等指标
"""

import json
import numpy as np


def calculate_mrr(results, ground_truth):
    """
    MRR (Mean Reciprocal Rank)
    第一个相关文档排名的倒数，再求平均
    """
    reciprocal_ranks = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]
        rr = 0.0

        for doc in retrieved_docs:
            doc_id = str(doc["doc_id"])
            rank = doc["rank"]
            # 找到第一个相关性>=2的文档
            if doc_id in gt and gt[doc_id] >= 2:
                rr = 1.0 / rank
                break

        reciprocal_ranks.append(rr)

    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0


def calculate_hits_at_k(results, ground_truth, k, min_relevance=2):
    """
    Hits@K: 前K个结果中至少有一个相关文档的查询比例
    min_relevance: 最小相关性阈值
    """
    hits = 0

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]
        top_k = retrieved_docs[:k]

        for doc in top_k:
            doc_id = str(doc["doc_id"])
            if doc_id in gt and gt[doc_id] >= min_relevance:
                hits += 1
                break

    return hits / len(results) if results else 0.0


def calculate_ndcg_at_k(results, ground_truth, k):
    """
    NDCG@K (Normalized Discounted Cumulative Gain)
    考虑排序位置和相关性等级
    """
    ndcg_scores = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]
        top_k = retrieved_docs[:k]

        # DCG
        dcg = 0.0
        for doc in top_k:
            doc_id = str(doc["doc_id"])
            rank = doc["rank"]
            rel = gt.get(doc_id, 0)
            # 使用 2^rel - 1 作为增益（适合多级标注）
            dcg += (2 ** rel - 1) / np.log2(rank + 1)

        # IDCG（理想情况）
        ideal_rels = sorted(gt.values(), reverse=True)[:k]
        idcg = 0.0
        for rank, rel in enumerate(ideal_rels, 1):
            idcg += (2 ** rel - 1) / np.log2(rank + 1)

        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcg_scores.append(ndcg)

    return np.mean(ndcg_scores) if ndcg_scores else 0.0


def calculate_precision_at_k(results, ground_truth, k, min_relevance=2):
    """
    Precision@K: 前K个结果中相关文档的比例
    """
    precisions = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]
        top_k = retrieved_docs[:k]

        relevant_count = sum(
            1 for doc in top_k
            if str(doc["doc_id"]) in gt and gt[str(doc["doc_id"])] >= min_relevance
        )
        precision = relevant_count / k
        precisions.append(precision)

    return np.mean(precisions) if precisions else 0.0


def calculate_recall_at_k(results, ground_truth, k, min_relevance=2):
    """
    Recall@K: 前K个结果召回的相关文档比例
    """
    recalls = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]
        top_k = retrieved_docs[:k]

        total_relevant = sum(1 for r in gt.values() if r >= min_relevance)
        if total_relevant == 0:
            recalls.append(0.0)
            continue

        relevant_in_top_k = sum(
            1 for doc in top_k
            if str(doc["doc_id"]) in gt and gt[str(doc["doc_id"])] >= min_relevance
        )
        recall = relevant_in_top_k / total_relevant
        recalls.append(recall)

    return np.mean(recalls) if recalls else 0.0


def calculate_map(results, ground_truth, min_relevance=2):
    """
    MAP (Mean Average Precision)
    """
    ap_scores = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]

        # 计算该查询的AP
        relevant_count = 0
        precision_sum = 0.0

        for doc in retrieved_docs:
            doc_id = str(doc["doc_id"])
            rank = doc["rank"]

            if doc_id in gt and gt[doc_id] >= min_relevance:
                relevant_count += 1
                precision_sum += relevant_count / rank

        total_relevant = sum(1 for r in gt.values() if r >= min_relevance)
        ap = precision_sum / total_relevant if total_relevant > 0 else 0.0
        ap_scores.append(ap)

    return np.mean(ap_scores) if ap_scores else 0.0


def evaluate():
    """执行评估"""

    # 读取标注数据
    try:
        with open('annotated_data.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Error: annotated_data.json not found!")
        print("Please annotate to_annotate.json first and save as annotated_data.json")
        return None

    annotation_data = data["data"]

    # 提取检索结果和标注
    results = []
    ground_truth = []

    for item in annotation_data:
        results.append(item["retrieved_docs"])

        # 构建ground truth: {doc_id: relevance}
        gt = {}
        for doc in item["retrieved_docs"]:
            if doc["relevance"] > 0:
                gt[str(doc["doc_id"])] = doc["relevance"]
        ground_truth.append(gt)

    print("=" * 60)
    print("RAG Retrieval Quality Evaluation Results")
    print("=" * 60)

    # 计算各指标
    metrics = {}

    # MRR
    mrr = calculate_mrr(results, ground_truth)
    metrics["MRR"] = round(mrr, 4)
    print(f"\n[MRR] Mean Reciprocal Rank: {mrr:.4f}")

    # Hits@K
    print("\n[Hits@K] Hit Rate:")
    for k in [1, 3, 5, 10]:
        hits = calculate_hits_at_k(results, ground_truth, k)
        metrics[f"Hits@{k}"] = round(hits, 4)
        print(f"  Hits@{k:2d}: {hits:.4f} ({hits*100:.1f}%)")

    # NDCG@K
    print("\n[NDCG@K] Normalized DCG:")
    for k in [1, 3, 5, 10]:
        ndcg = calculate_ndcg_at_k(results, ground_truth, k)
        metrics[f"NDCG@{k}"] = round(ndcg, 4)
        print(f"  NDCG@{k:2d}: {ndcg:.4f}")

    # Precision@K
    print("\n[Precision@K]:")
    for k in [1, 3, 5, 10]:
        p = calculate_precision_at_k(results, ground_truth, k)
        metrics[f"P@{k}"] = round(p, 4)
        print(f"  P@{k:2d}: {p:.4f}")

    # Recall@K
    print("\n[Recall@K]:")
    for k in [1, 3, 5, 10]:
        r = calculate_recall_at_k(results, ground_truth, k)
        metrics[f"R@{k}"] = round(r, 4)
        print(f"  R@{k:2d}: {r:.4f}")

    # MAP
    map_score = calculate_map(results, ground_truth)
    metrics["MAP"] = round(map_score, 4)
    print(f"\n[MAP] Mean Average Precision: {map_score:.4f}")

    # 保存结果
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("Results saved to evaluation_results.json")

    return metrics


if __name__ == "__main__":
    evaluate()
