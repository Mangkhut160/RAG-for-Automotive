# -*- coding: utf-8 -*-
"""
向量化和索引构建模块
使用SmartChunker进行智能分块，保持语义完整性
"""

import fitz
import os
import json
import sys
import io
from transformers import AutoTokenizer, AutoModel
import torch
import faiss
import numpy as np
from smart_chunker import SmartChunker

# 修复编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 加载配置文件
with open('config.json', encoding='utf-8') as config_file:
    config = json.load(config_file)


# 读取pdf文档内容
def pdf_to_text(pdf_path):
    """从PDF提取文本内容"""
    doc = fitz.open(pdf_path)       # 打开PDF文件
    text = ""
    for page in doc:
        text += page.get_text()     # 从每一页提取文本并累加到text字符串中
    return text


# 生成知识库向量及索引
def create_vector_index(text, embedding_model_path, index_path, vector_data_path, text_mapping_path,
                        chunk_size=None, chunk_overlap=None, chunk_strategy=None, min_chunk_size=None):
    """
    创建向量索引

    Args:
        text: 待处理的文本
        embedding_model_path: embedding模型路径
        index_path: 索引保存路径
        vector_data_path: 向量数据保存路径
        text_mapping_path: 文本映射保存路径
        chunk_size: 分块大小（可选，从config读取）
        chunk_overlap: 分块重叠（可选）
        chunk_strategy: 分块策略（可选）
        min_chunk_size: 最小分块大小（可选）
    """
    print("=" * 60)
    print("开始构建向量索引")
    print("=" * 60)

    # 从配置获取分块参数
    chunk_size = chunk_size or config.get('chunk_size', 300)
    chunk_overlap = chunk_overlap or config.get('chunk_overlap', 50)
    chunk_strategy = chunk_strategy or config.get('chunk_strategy', 'auto')
    min_chunk_size = min_chunk_size or config.get('min_chunk_size', 50)

    print(f"\n分块参数:")
    print(f"  - chunk_size: {chunk_size}")
    print(f"  - chunk_overlap: {chunk_overlap}")
    print(f"  - chunk_strategy: {chunk_strategy}")
    print(f"  - min_chunk_size: {min_chunk_size}")

    # 使用SmartChunker进行智能分块
    print(f"\n原始文本长度: {len(text)} 字符")
    chunker = SmartChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
        strategy=chunk_strategy
    )
    chunks = chunker.chunk(text)
    stats = chunker.get_stats()

    print(f"\n分块统计:")
    print(f"  - 分块数量: {stats.total_chunks}")
    print(f"  - 平均长度: {stats.avg_length:.1f}")
    print(f"  - 最小长度: {stats.min_length}")
    print(f"  - 最大长度: {stats.max_length}")
    print(f"  - 使用策略: {stats.strategy_used}")

    # 加载embedding模型
    print(f"\n加载embedding模型: {embedding_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(embedding_model_path)
    model = AutoModel.from_pretrained(embedding_model_path)

    def encode(texts):
        """生成文本的向量表示"""
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            outputs = model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)
        return embeddings

    # 批量编码
    print(f"\n开始向量化处理...")
    vectors = np.vstack([encode(chunk).cpu().numpy() for chunk in chunks])
    print(f"向量维度: {vectors.shape[1]}")

    # 保存文本块与索引的映射
    text_mapping = {i: chunks[i] for i in range(len(chunks))}
    with open(text_mapping_path, 'w', encoding='utf-8') as f:
        json.dump(text_mapping, f, ensure_ascii=False, indent=2)
    print(f"文本映射已保存: {text_mapping_path}")

    # 创建FAISS索引
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    faiss.write_index(index, index_path)
    print(f"FAISS索引已保存: {index_path}")

    # 保存向量
    np.save(vector_data_path, vectors)
    print(f"向量数据已保存: {vector_data_path}")

    print("\n" + "=" * 60)
    print("向量索引构建完成!")
    print("=" * 60)

    return stats


if __name__ == "__main__":
    text = pdf_to_text(config['rag_data_path'])

    # 创建向量索引
    create_vector_index(
        text,
        config['embedding_model_path'],
        config['vector_dbindex_path'],
        config['vector_vectors_path'],
        config['text_mapping_path']
    )
