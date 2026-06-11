# -*- coding: utf-8 -*-
"""RAG检索测试脚本"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
import faiss
import torch
from transformers import AutoTokenizer, AutoModel

# 加载配置
with open('config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

print('加载模型...')
tokenizer = AutoTokenizer.from_pretrained(config['embedding_model_path'])
model = AutoModel.from_pretrained(config['embedding_model_path'])

# 加载索引和映射
index = faiss.read_index(config['vector_dbindex_path'])
with open(config['text_mapping_path'], 'r', encoding='utf-8') as f:
    text_mapping = json.load(f)

print(f'索引向量数: {index.ntotal}')
print(f'文本块数: {len(text_mapping)}')

# 测试检索
test_queries = ['安全气囊', '座椅调节', '领克03', '驾驶模式', '雨刮器']

print('测试检索效果:')
for query in test_queries:
    inputs = tokenizer(query, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    query_vector = outputs.last_hidden_state.mean(dim=1).numpy()

    D, I = index.search(query_vector, 3)

    print(f'查询: {query}')
    print(f'最相似的3个块: {I[0].tolist()}')
    for idx in I[0]:
        chunk = text_mapping.get(str(idx), 'Not found'
        if len(chunk) > 150:
            chunk = chunk[:150] + '...'
        print(f'  块{idx}: {chunk}')
    print()
