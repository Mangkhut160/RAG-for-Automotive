# -*- coding: utf-8 -*-
"""
分块效果测试脚本
对比不同分块策略的效果
"""

import json
import sys
import io
from smart_chunker import SmartChunker

# 修复编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


def load_pdf_text(pdf_path):
    """从PDF提取文本"""
    import fitz
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def compare_strategies(text, chunk_size=300):
    """对比不同策略的分块效果"""
    print("=" * 70)
    print("分块策略对比测试")
    print("=" * 70)
    print(f"文本总长度: {len(text)} 字符\n")

    strategies = ['paragraph', 'sentence', 'recursive', 'auto']

    results = {}
    for strategy in strategies:
        print(f"\n{'='*70}")
        print(f"策略: {strategy}")
        print("-" * 70)

        chunker = SmartChunker(
            chunk_size=chunk_size,
            chunk_overlap=50,
            min_chunk_size=50,
            strategy=strategy
        )
        chunks = chunker.chunk(text)
        stats = chunker.get_stats()

        results[strategy] = {
            'count': stats.total_chunks,
            'avg_len': stats.avg_length,
            'min_len': stats.min_length,
            'max_len': stats.max_length,
            'chunks': chunks
        }

        print(f"分块数量: {stats.total_chunks}")
        print(f"平均长度: {stats.avg_length:.1f}")
        print(f"最小长度: {stats.min_length}")
        print(f"最大长度: {stats.max_length}")
        print(f"实际策略: {stats.strategy_used}")

        # 显示前3个分块样例
        print("\n前3个分块样例:")
        for i, chunk in enumerate(chunks[:3]):
            preview = chunk[:100] + "..." if len(chunk) > 100 else chunk
            print(f"  [{i+1}] (长度:{len(chunk)}): {preview}")

    # 打印对比表格
    print("\n" + "=" * 70)
    print("对比汇总")
    print("=" * 70)
    print(f"{'策略':<12} {'分块数':<10} {'平均长度':<12} {'最小长度':<10} {'最大长度':<10}")
    print("-" * 70)
    for strategy, data in results.items():
        print(f"{strategy:<12} {data['count']:<10} {data['avg_len']:<12.1f} {data['min_len']:<10} {data['max_len']:<10}")

    return results


def test_chunk_quality(text, strategy='auto', chunk_size=300):
    """测试分块质量"""
    print("\n" + "=" * 70)
    print("分块质量分析")
    print("=" * 70)

    chunker = SmartChunker(
        chunk_size=chunk_size,
        chunk_overlap=50,
        min_chunk_size=50,
        strategy=strategy
    )
    chunks = chunker.chunk(text)

    # 统计分析
    short_chunks = [c for c in chunks if len(c) < 50]
    good_chunks = [c for c in chunks if 50 <= len(c) <= 400]
    long_chunks = [c for c in chunks if len(c) > 400]

    # 检查句子完整性
    incomplete_sentences = 0
    for chunk in chunks:
        # 检查是否以句子结束符结尾
        if chunk and chunk[-1] not in '。！？.!?':
            incomplete_sentences += 1

    print(f"\n分块总数: {len(chunks)}")
    print(f"短分块(<50字符): {len(short_chunks)} ({len(short_chunks)/len(chunks)*100:.1f}%)")
    print(f"合适分块(50-400字符): {len(good_chunks)} ({len(good_chunks)/len(chunks)*100:.1f}%)")
    print(f"长分块(>400字符): {len(long_chunks)} ({len(long_chunks)/len(chunks)*100:.1f}%)")
    print(f"句子完整率: {(1 - incomplete_sentences/len(chunks))*100:.1f}%")

    return {
        'total': len(chunks),
        'short': len(short_chunks),
        'good': len(good_chunks),
        'long': len(long_chunks),
        'incomplete': incomplete_sentences
    }


def search_test(query, text_mapping_path='./data/text_mapping.json', top_k=3):
    """测试检索效果"""
    print("\n" + "=" * 70)
    print(f"检索测试: {query}")
    print("=" * 70)

    import faiss
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModel

    # 加载配置
    with open('config.json', encoding='utf-8') as f:
        config = json.load(f)

    # 加载模型和数据
    tokenizer = AutoTokenizer.from_pretrained(config['embedding_model_path'])
    model = AutoModel.from_pretrained(config['embedding_model_path'])
    index = faiss.read_index(config['vector_dbindex_path'])

    with open(text_mapping_path, 'r', encoding='utf-8') as f:
        text_mapping = json.load(f)

    # 编码查询
    inputs = tokenizer(query, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        query_vector = outputs.last_hidden_state.mean(dim=1).numpy()

    # 搜索
    distances, indices = index.search(query_vector, top_k)

    print(f"\nTop {top_k} 检索结果:")
    for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        chunk = text_mapping.get(str(idx), '')
        preview = chunk[:150] + "..." if len(chunk) > 150 else chunk
        print(f"\n[{i+1}] 距离: {dist:.4f}")
        print(f"    内容: {preview}")
        print(f"    长度: {len(chunk)}")

    return indices[0].tolist()


if __name__ == "__main__":
    # 加载配置
    with open('config.json', encoding='utf-8') as f:
        config = json.load(f)

    print("\n" + "=" * 70)
    print("智能分块测试脚本")
    print("=" * 70)

    # 1. 测试分块器
    print("\n[1] 测试SmartChunker基础功能")
    chunker = SmartChunker(chunk_size=150, strategy='auto')

    test_text = """
领克03是一款高端轿车，具有出色的动力性能和操控体验。

车辆配置包括：
1. 2.0T涡轮增压发动机
2. 7速双离合变速箱
3. 四轮独立悬挂系统

安全配置方面，领克03配备了全方位的安全气囊系统，包括前排双安全气囊、侧气囊和侧气帘。
"""
    chunks = chunker.chunk(test_text)
    print(f"测试文本分块数: {len(chunks)}")
    for i, c in enumerate(chunks):
        print(f"  块{i+1}: {c[:50]}...")

    # 2. 加载PDF并对比策略
    print("\n[2] 加载PDF并进行策略对比")
    text = load_pdf_text(config['rag_data_path'])
    results = compare_strategies(text, chunk_size=config.get('chunk_size', 300))

    # 3. 分析分块质量
    print("\n[3] 分块质量分析")
    quality = test_chunk_quality(text, strategy='auto', chunk_size=config.get('chunk_size', 300))

    # 4. 重建索引提示
    print("\n" + "=" * 70)
    print("测试完成!")
    print("=" * 70)
    print("\n如需重建索引，请运行: python vectorize_and_index.py")
    print("如需测试检索效果，请先重建索引后运行检索测试")
