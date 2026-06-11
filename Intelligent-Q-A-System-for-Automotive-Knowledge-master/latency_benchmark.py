# -*- coding: utf-8 -*-
"""
延迟测试脚本 - 对比FAISS-only vs FAISS+BM25混合检索
运行: py -3.11 latency_benchmark.py
"""

import time
import sys
import os
from pathlib import Path

os.environ['PYTHONIOENCODING'] = 'utf-8'
BASE_DIR = Path(r'C:\Users\isaca\OneDrive\Desktop\RAG_car\RAG汽车\Intelligent-Q-A-System-for-Automotive-Knowledge-master')
sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from enhanced_retriever import EnhancedRetrievalEvaluator


def run_latency_benchmark():
    """延迟基准测试"""

    print("=" * 60)
    print("RAG检索延迟基准测试")
    print("=" * 60)

    print("\n[1/4] 加载模型...")
    retriever = EnhancedRetrievalEvaluator()

    test_queries = [
        '领克汽车的客户服务热线是多少？',
        '如何更换雨刮片？',
        '座椅加热功能怎么使用？',
        '自适应巡航系统怎么开启？',
        '蓝牙怎么连接手机？',
    ]

    # 预热
    print("\n[2/4] 预热（避免首次加载偏见）...")
    for q in test_queries:
        retriever.retrieve_single_query(q, use_bm25=False)
        retriever.retrieve_single_query(q, use_bm25=True)

    # 测试FAISS-only
    print("\n[3/4] 测试FAISS-only...")
    times_faiss = []
    for q in test_queries:
        start = time.time()
        retriever.retrieve_single_query(q, use_bm25=False)
        times_faiss.append(time.time() - start)

    # 测试FAISS+BM25
    print("[3/4] 测试FAISS+BM25混合检索...")
    times_hybrid = []
    for q in test_queries:
        start = time.time()
        retriever.retrieve_single_query(q, use_bm25=True)
        times_hybrid.append(time.time() - start)

    # 输出结果
    print("\n" + "=" * 60)
    print("测试结果")
    print("=" * 60)
    print(f"测试查询数: {len(test_queries)}")
    print(f"FAISS-only:    avg={sum(times_faiss)/len(times_faiss):.3f}s, 详情={[f'{t:.2f}s' for t in times_faiss]}")
    print(f"FAISS+BM25:    avg={sum(times_hybrid)/len(times_hybrid):.3f}s, 详情={[f'{t:.2f}s' for t in times_hybrid]}")

    avg_faiss = sum(times_faiss) / len(times_faiss)
    avg_hybrid = sum(times_hybrid) / len(times_hybrid)
    diff = avg_hybrid - avg_faiss
    pct = (diff / avg_faiss) * 100

    print(f"\n差异: {diff:+.3f}s ({pct:+.1f}%)")
    if diff < 0:
        print("结论: BM25混合检索比FAISS-only更快！")
    else:
        print("结论: BM25混合检索增加了延迟")

    # 保存结果
    result = {
        'test_queries': test_queries,
        'times_faiss': times_faiss,
        'times_hybrid': times_hybrid,
        'avg_faiss': avg_faiss,
        'avg_hybrid': avg_hybrid,
        'difference_seconds': diff,
        'difference_percent': pct
    }

    output_path = BASE_DIR / 'latency_benchmark_result.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n详细结果已保存到: {output_path.name}")


def run_candidate_size_test():
    """测试不同候选集大小对RoBERTa编码延迟的影响"""

    print("\n" + "=" * 60)
    print("候选集大小 vs RoBERTa编码延迟")
    print("=" * 60)

    retriever = EnhancedRetrievalEvaluator()
    q = '领克汽车的客户服务热线是多少？'

    for k in [10, 20, 30, 40]:
        query_vector = retriever.encode_text(q)
        distances, indices = retriever.index.search(query_vector, k)
        candidate_texts = [
            retriever.text_mapping.get(str(int(idx)))
            for idx in indices[0]
            if retriever.text_mapping.get(str(int(idx)))
        ]

        start = time.time()
        retriever.roberta_encode(candidate_texts)
        t = time.time() - start

        print(f"RoBERTa编码 {len(candidate_texts)} 个文档: {t:.3f}s")


def run_pipeline_breakdown():
    """各环节延迟分解"""

    print("\n" + "=" * 60)
    print("检索链路各环节延迟分解")
    print("=" * 60)

    retriever = EnhancedRetrievalEvaluator()
    q = '领克汽车的客户服务热线是多少？'
    faiss_k = 20

    # 1. FAISS向量检索
    start = time.time()
    query_vector = retriever.encode_text(q)
    distances, indices = retriever.index.search(query_vector, faiss_k)
    t1 = time.time() - start
    print(f"1. FAISS向量检索: {t1:.3f}s")

    # 2. BM25检索
    start = time.time()
    bm25_results = retriever.retrieve_bm25(q, top_k=faiss_k)
    t2 = time.time() - start
    print(f"2. BM25关键词检索: {t2:.3f}s")

    # 3. 融合逻辑
    start = time.time()
    faiss_candidates = []
    for idx in indices[0]:
        doc_id = int(idx)
        text = retriever.text_mapping.get(str(doc_id))
        if text:
            faiss_candidates.append({'doc_id': doc_id, 'text': text})
    bm25_ids = [r['doc_id'] for r in bm25_results[:faiss_k]]
    faiss_ids = [c['doc_id'] for c in faiss_candidates]
    fused_doc_ids = bm25_ids[:3]
    for doc_id in bm25_ids[3:8]:
        if doc_id not in fused_doc_ids:
            fused_doc_ids.append(doc_id)
    for doc_id in faiss_ids[:8]:
        if doc_id not in fused_doc_ids:
            fused_doc_ids.append(doc_id)
    t3 = time.time() - start
    print(f"3. 融合逻辑: {t3:.3f}s")

    # 4. RoBERTa编码
    start = time.time()
    candidate_texts = [retriever.text_mapping.get(str(d)) for d in fused_doc_ids if retriever.text_mapping.get(str(d))]
    _ = retriever.roberta_encode(candidate_texts)
    t4 = time.time() - start
    print(f"4. RoBERTa编码: {t4:.3f}s")

    # 5. Cross-Encoder
    start = time.time()
    valid_texts = [t for t in candidate_texts if t]
    _ = retriever.cross_encoder.predict([(q, t) for t in valid_texts])
    t5 = time.time() - start
    print(f"5. Cross-Encoder重排: {t5:.3f}s")

    print(f"\n总计: {t1+t2+t3+t4+t5:.3f}s")
    print(f"RoBERTa占比: {t4/(t1+t2+t3+t4+t5)*100:.1f}%")


if __name__ == "__main__":
    import json

    run_latency_benchmark()
    # run_candidate_size_test()  # 可选测试
    # run_pipeline_breakdown()    # 可选测试