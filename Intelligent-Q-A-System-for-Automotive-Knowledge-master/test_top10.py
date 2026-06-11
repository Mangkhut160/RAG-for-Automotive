# -*- coding: utf-8 -*-
"""
测试Q26和Q38在Top-10中的检索结果
"""

import json
import sys
import os
import torch
import numpy as np

os.environ['PYTHONIOENCODING'] = 'utf-8'
sys.path.insert(0, '.')

from transformers import AutoTokenizer, AutoModel, RobertaTokenizer, RobertaModel
from sentence_transformers import CrossEncoder
import faiss

# 加载配置
with open('config.json', encoding='utf-8') as f:
    config = json.load(f)

# 要测试的问题
TEST_QUESTIONS = [
    {"id": 26, "question": "倒车影像怎么使用？"},
    {"id": 38, "question": "新车磨合期要注意什么？"},
]

class RetrievalEvaluator:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(config['embedding_model_path'])
        self.model = AutoModel.from_pretrained(config['embedding_model_path'])
        self.index = faiss.read_index(config['vector_dbindex_path'])

        self.roberta_tokenizer = RobertaTokenizer.from_pretrained(config['roberta-base_path'])
        self.roberta_model = RobertaModel.from_pretrained(config['roberta-base_path'])

        self.cross_encoder = CrossEncoder(config['cross-encoder_path'])

        with open(config['text_mapping_path'], 'r', encoding='utf-8') as f:
            self.text_mapping = json.load(f)

    def encode_text(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).numpy()

    def roberta_encode(self, texts):
        inputs = self.roberta_tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            outputs = self.roberta_model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).numpy()

    def retrieve_top10(self, query_text):
        # 阶段1: FAISS
        query_vector = self.encode_text(query_text)
        distances, indices = self.index.search(query_vector, 20)

        candidate_texts = [self.text_mapping[str(idx)] for idx in indices[0]]

        # 阶段2: RoBERTa
        roberta_query_vector = self.roberta_encode([query_text])[0]
        roberta_text_vectors = self.roberta_encode(candidate_texts)
        similarities = np.dot(roberta_text_vectors, roberta_query_vector) / (
            np.linalg.norm(roberta_text_vectors, axis=1) * np.linalg.norm(roberta_query_vector))

        top_indices = np.argsort(similarities)[-10:][::-1]
        refined_texts = [candidate_texts[i] for i in top_indices]

        # 阶段3: Cross-Encoder
        cross_encoder_scores = self.cross_encoder.predict([(query_text, text) for text in refined_texts])
        sorted_indices = np.argsort(cross_encoder_scores)[::-1]

        results = []
        for i, idx in enumerate(sorted_indices[:10]):
            results.append({
                "rank": i + 1,
                "doc_id": int(indices[0][top_indices[idx]]),
                "score": float(cross_encoder_scores[idx]),
                "text": refined_texts[idx][:300].replace('\n', ' ')
            })

        return results


def main():
    retriever = RetrievalEvaluator()

    results = []
    for item in TEST_QUESTIONS:
        qid = item['id']
        question = item['question']

        docs = retriever.retrieve_top10(question)

        results.append({
            "question_id": qid,
            "question": question,
            "top10_docs": docs
        })

    # 保存结果
    with open('top10_test_result.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
