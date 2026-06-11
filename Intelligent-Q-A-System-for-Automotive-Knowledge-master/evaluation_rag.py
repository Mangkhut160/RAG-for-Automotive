# -*- coding: utf-8 -*-
"""
RAG检索质量评估脚本
评估指标:
- MRR (Mean Reciprocal Rank): 平均倒数排名
- Hits@K: 前K项命中率
- NDCG (Normalized Discounted Cumulative Gain): 归一化折损累计增益
"""

import json
import numpy as np
import sys
import os

os.environ['PYTHONIOENCODING'] = 'utf-8'
sys.path.insert(0, '.')

from rag_module import RAGModule

# ==================== 带标注的测试数据集 ====================
# 每个问题标注了相关的文档块ID（从text_mapping.json中选取）
# relevance: 1=相关, 2=高度相关, 3=完美匹配

TEST_DATA = [
    {
        "question": "领克汽车的客户服务热线是多少？",
        "relevant_docs": {"0": 3, "5": 2},  # 文档0包含电话号码, 文档5也有
        "description": "查询客服电话"
    },
    {
        "question": "如何打开前机舱盖？",
        "relevant_docs": {"0": 2, "307": 3},  # 目录中提到, 具体操作在后面的文档
        "description": "前机舱盖操作"
    },
    {
        "question": "座椅加热功能怎么使用？",
        "relevant_docs": {"0": 2, "114": 3, "115": 3},
        "description": "座椅加热"
    },
    {
        "question": "自适应巡航系统怎么开启？",
        "relevant_docs": {"0": 2, "169": 3, "175": 3},
        "description": "ACC自适应巡航"
    },
    {
        "question": "如何调节空调温度？",
        "relevant_docs": {"0": 2, "241": 3},
        "description": "空调温度调节"
    },
    {
        "question": "安全气囊在什么位置？",
        "relevant_docs": {"0": 2, "102": 3},
        "description": "安全气囊位置"
    },
    {
        "question": "儿童锁怎么设置？",
        "relevant_docs": {"0": 2, "121": 3},
        "description": "儿童锁设置"
    },
    {
        "question": "如何更换雨刮片？",
        "relevant_docs": {"0": 2, "312": 3},
        "description": "雨刮片更换"
    },
    {
        "question": "胎压监测系统怎么用？",
        "relevant_docs": {"0": 2, "61": 3},
        "description": "胎压监测"
    },
    {
        "question": "蓝牙怎么连接手机？",
        "relevant_docs": {"0": 2, "267": 3},
        "description": "蓝牙连接"
    },
    {
        "question": "HUD抬头显示怎么调节？",
        "relevant_docs": {"0": 2, "148": 3},
        "description": "HUD调节"
    },
    {
        "question": "后备箱怎么电动打开？",
        "relevant_docs": {"0": 2, "29": 3, "31": 3},
        "description": "电动尾门"
    },
    {
        "question": "无钥匙进入系统怎么用？",
        "relevant_docs": {"0": 2, "42": 3, "36": 3},
        "description": "无钥匙进入"
    },
    {
        "question": "防冻液怎么检查？",
        "relevant_docs": {"0": 2, "310": 3},
        "description": "防冻液检查"
    },
    {
        "question": "OTA升级怎么操作？",
        "relevant_docs": {"0": 2, "325": 3},
        "description": "OTA升级"
    },
    {
        "question": "如何设置尾门开启角度？",
        "relevant_docs": {"29": 2, "34": 3},
        "description": "尾门开启角度"
    },
    {
        "question": "自动驻车系统怎么用？",
        "relevant_docs": {"0": 2, "159": 3},
        "description": "自动驻车"
    },
    {
        "question": "全景天窗怎么打开？",
        "relevant_docs": {"0": 2, "110": 3},
        "description": "全景天窗"
    },
    {
        "question": "氛围灯怎么设置？",
        "relevant_docs": {"0": 2, "92": 3},
        "description": "氛围灯设置"
    },
    {
        "question": "保养周期是多少公里？",
        "relevant_docs": {"0": 2, "320": 3},
        "description": "保养周期"
    },
]


# ==================== 评估指标计算函数 ====================

def calculate_mrr(results, ground_truth):
    """
    计算MRR (Mean Reciprocal Rank)
    MRR = 1/N * sum(1/rank_i)
    rank_i: 第i个查询中第一个相关文档的排名
    """
    reciprocal_ranks = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]  # 该查询的相关文档集合
        rr = 0.0

        for rank, doc_id in enumerate(retrieved_docs, 1):
            if str(doc_id) in gt:
                rr = 1.0 / rank
                break

        reciprocal_ranks.append(rr)

    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0


def calculate_hits_at_k(results, ground_truth, k):
    """
    计算Hits@K (前K项命中率)
    Hits@K = 有多少查询在前K个结果中至少有一个相关文档
    """
    hits = 0

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]
        top_k_docs = retrieved_docs[:k]

        # 检查前K个结果中是否有相关文档
        for doc_id in top_k_docs:
            if str(doc_id) in gt:
                hits += 1
                break

    return hits / len(results) if results else 0.0


def calculate_ndcg_at_k(results, ground_truth, k):
    """
    计算NDCG@K (Normalized Discounted Cumulative Gain)
    DCG@K = sum(rel_i / log2(i+1)) for i in 1..K
    NDCG@K = DCG@K / IDCG@K
    """
    ndcg_scores = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]  # {doc_id: relevance_score}
        top_k_docs = retrieved_docs[:k]

        # 计算DCG
        dcg = 0.0
        for rank, doc_id in enumerate(top_k_docs, 1):
            doc_id_str = str(doc_id)
            if doc_id_str in gt:
                rel = gt[doc_id_str]
                dcg += rel / np.log2(rank + 1)

        # 计算IDCG (理想情况下的DCG)
        ideal_rels = sorted(gt.values(), reverse=True)[:k]
        idcg = 0.0
        for rank, rel in enumerate(ideal_rels, 1):
            idcg += rel / np.log2(rank + 1)

        # 计算NDCG
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcg_scores.append(ndcg)

    return np.mean(ndcg_scores) if ndcg_scores else 0.0


def calculate_precision_at_k(results, ground_truth, k):
    """
    计算Precision@K (前K项精确率)
    P@K = 前K个结果中相关文档数 / K
    """
    precisions = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]
        top_k_docs = retrieved_docs[:k]

        relevant_count = sum(1 for doc_id in top_k_docs if str(doc_id) in gt)
        precision = relevant_count / k
        precisions.append(precision)

    return np.mean(precisions) if precisions else 0.0


def calculate_recall_at_k(results, ground_truth, k):
    """
    计算Recall@K (前K项召回率)
    R@K = 前K个结果中相关文档数 / 总相关文档数
    """
    recalls = []

    for i, retrieved_docs in enumerate(results):
        gt = ground_truth[i]
        top_k_docs = retrieved_docs[:k]

        relevant_in_top_k = sum(1 for doc_id in top_k_docs if str(doc_id) in gt)
        total_relevant = len(gt)

        recall = relevant_in_top_k / total_relevant if total_relevant > 0 else 0.0
        recalls.append(recall)

    return np.mean(recalls) if recalls else 0.0


# ==================== 主评估函数 ====================

def evaluate_rag():
    """执行RAG检索评估"""

    print("=" * 60)
    print("RAG Retrieval Quality Evaluation")
    print("=" * 60)

    # 初始化RAG模块
    print("\nInitializing RAG Module...")
    rag = RAGModule()

    # 加载text_mapping以获取文档ID
    with open('data/text_mapping.json', 'r', encoding='utf-8') as f:
        text_mapping = json.load(f)

    print(f"Total documents in knowledge base: {len(text_mapping)}")
    print(f"Test queries: {len(TEST_DATA)}")

    # 执行检索
    print("\nRunning retrieval...")
    results = []
    ground_truth = []

    for i, test_item in enumerate(TEST_DATA):
        question = test_item["question"]
        gt = test_item["relevant_docs"]

        # 获取检索结果
        retrieved_texts = rag.query(question)

        # 将检索到的文本映射回文档ID
        retrieved_ids = []
        for text in retrieved_texts:
            for doc_id, doc_text in text_mapping.items():
                if doc_text == text or doc_text in text or text in doc_text:
                    retrieved_ids.append(int(doc_id))
                    break

        results.append(retrieved_ids)
        ground_truth.append(gt)

        print(f"  [{i+1:2d}/{len(TEST_DATA)}] {question[:30]}...")

    # 计算各项指标
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)

    # MRR
    mrr = calculate_mrr(results, ground_truth)
    print(f"\n[MRR] Mean Reciprocal Rank: {mrr:.4f}")

    # Hits@K
    print("\n[Hits@K] Hit Rate:")
    for k in [1, 3, 5, 10]:
        hits = calculate_hits_at_k(results, ground_truth, k)
        print(f"  Hits@{k:2d}: {hits:.4f} ({hits*100:.1f}%)")

    # NDCG@K
    print("\n[NDCG@K] Normalized DCG:")
    for k in [1, 3, 5, 10]:
        ndcg = calculate_ndcg_at_k(results, ground_truth, k)
        print(f"  NDCG@{k:2d}: {ndcg:.4f}")

    # Precision@K
    print("\n[Precision@K] Precision:")
    for k in [1, 3, 5, 10]:
        precision = calculate_precision_at_k(results, ground_truth, k)
        print(f"  P@{k:2d}: {precision:.4f}")

    # Recall@K
    print("\n[Recall@K] Recall:")
    for k in [1, 3, 5, 10]:
        recall = calculate_recall_at_k(results, ground_truth, k)
        print(f"  R@{k:2d}: {recall:.4f}")

    # 详细结果
    print("\n" + "=" * 60)
    print("Detailed Results per Query")
    print("=" * 60)

    for i, test_item in enumerate(TEST_DATA):
        question = test_item["question"]
        gt = test_item["relevant_docs"]
        retrieved = results[i]

        # 检查是否命中
        hit_at_5 = any(str(doc_id) in gt for doc_id in retrieved[:5])
        status = "HIT" if hit_at_5 else "MISS"

        print(f"\n[{i+1:2d}] {question}")
        print(f"     Status: {status}")
        print(f"     Ground Truth IDs: {list(gt.keys())}")
        print(f"     Retrieved IDs (top 5): {retrieved[:5]}")

    # 汇总统计
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    summary = {
        "MRR": round(mrr, 4),
        "Hits@1": round(calculate_hits_at_k(results, ground_truth, 1), 4),
        "Hits@3": round(calculate_hits_at_k(results, ground_truth, 3), 4),
        "Hits@5": round(calculate_hits_at_k(results, ground_truth, 5), 4),
        "Hits@10": round(calculate_hits_at_k(results, ground_truth, 10), 4),
        "NDCG@5": round(calculate_ndcg_at_k(results, ground_truth, 5), 4),
        "Precision@5": round(calculate_precision_at_k(results, ground_truth, 5), 4),
        "Recall@5": round(calculate_recall_at_k(results, ground_truth, 5), 4),
    }

    print(f"\n{json.dumps(summary, indent=2)}")

    # 保存结果
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nResults saved to evaluation_results.json")

    return summary


if __name__ == "__main__":
    evaluate_rag()
