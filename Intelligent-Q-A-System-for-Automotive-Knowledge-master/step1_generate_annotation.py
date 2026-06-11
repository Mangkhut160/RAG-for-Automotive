# -*- coding: utf-8 -*-
"""
Step 1: 生成待标注数据（返回Top-10结果）
用RAG检索问题，输出结果供人工标注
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

# 测试问题列表
QUESTIONS = [
    "领克汽车的客户服务热线是多少？",
    "如何打开前机舱盖？",
    "座椅加热功能怎么使用？",
    "自适应巡航系统怎么开启？",
    "如何调节空调温度？",
    "安全气囊在什么位置？",
    "儿童锁怎么设置？",
    "如何更换雨刮片？",
    "胎压监测系统怎么用？",
    "蓝牙怎么连接手机？",
    "HUD抬头显示怎么调节？",
    "后备箱怎么电动打开？",
    "无钥匙进入系统怎么用？",
    "防冻液怎么检查？",
    "OTA升级怎么操作？",
    "如何设置尾门开启角度？",
    "自动驻车系统怎么用？",
    "全景天窗怎么打开？",
    "氛围灯怎么设置？",
    "保养周期是多少公里？",
]


class RetrievalEvaluator:
    """三阶段检索器，返回详细结果"""

    def __init__(self):
        # 阶段1: FAISS + Embedding
        self.tokenizer = AutoTokenizer.from_pretrained(config['embedding_model_path'])
        self.model = AutoModel.from_pretrained(config['embedding_model_path'])
        self.index = faiss.read_index(config['vector_dbindex_path'])

        # 阶段2: RoBERTa
        self.roberta_tokenizer = RobertaTokenizer.from_pretrained(config['roberta-base_path'])
        self.roberta_model = RobertaModel.from_pretrained(config['roberta-base_path'])

        # 阶段3: Cross-Encoder
        self.cross_encoder = CrossEncoder(config['cross-encoder_path'])

        # 文本映射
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

    def retrieve_with_details(self, query_text, faiss_top_k=20, final_top_k=10):
        """
        执行三阶段检索，返回详细信息
        返回: 各阶段的结果和最终结果
        """
        results = {}

        # ===== 阶段1: FAISS召回 =====
        query_vector = self.encode_text(query_text)
        distances, indices = self.index.search(query_vector, faiss_top_k)

        faiss_results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            faiss_results.append({
                "rank": i + 1,
                "doc_id": int(idx),
                "score": float(dist),
                "text": self.text_mapping[str(idx)][:200] + "..."
            })
        results["stage1_faiss"] = faiss_results

        # 获取候选文本
        candidate_texts = [self.text_mapping[str(idx)] for idx in indices[0]]

        # ===== 阶段2: RoBERTa重排 =====
        roberta_query_vector = self.roberta_encode([query_text])[0]
        roberta_text_vectors = self.roberta_encode(candidate_texts)

        similarities = np.dot(roberta_text_vectors, roberta_query_vector) / (
            np.linalg.norm(roberta_text_vectors, axis=1) * np.linalg.norm(roberta_query_vector))

        # 取Top-10
        top_indices = np.argsort(similarities)[-10:][::-1]

        roberta_results = []
        for i, idx in enumerate(top_indices):
            roberta_results.append({
                "rank": i + 1,
                "doc_id": int(indices[0][idx]),
                "similarity": float(similarities[idx]),
                "text": candidate_texts[idx][:200] + "..."
            })
        results["stage2_roberta"] = roberta_results

        # 准备Cross-Encoder输入
        refined_texts = [candidate_texts[i] for i in top_indices]

        # ===== 阶段3: Cross-Encoder重排 =====
        cross_encoder_scores = self.cross_encoder.predict([(query_text, text) for text in refined_texts])

        # 排序
        sorted_indices = np.argsort(cross_encoder_scores)[::-1]

        cross_results = []
        for i, idx in enumerate(sorted_indices):
            cross_results.append({
                "rank": i + 1,
                "doc_id": int(indices[0][top_indices[idx]]),
                "score": float(cross_encoder_scores[idx]),
                "text": refined_texts[idx][:200] + "..."
            })
        results["stage3_cross_encoder"] = cross_results

        # 最终结果
        results["final_top_10"] = cross_results[:final_top_k]

        return results


def generate_annotation_file():
    print("Initializing...")
    retriever = RetrievalEvaluator()

    annotation_data = []

    for i, question in enumerate(QUESTIONS):
        # 执行检索
        results = retriever.retrieve_with_details(question)

        # 构建待标注数据
        item = {
            "question_id": i + 1,
            "question": question,
            "retrieved_docs": [
                {
                    "rank": doc["rank"],
                    "doc_id": doc["doc_id"],
                    "score": round(doc["score"], 4),
                    "text_preview": doc["text"],
                    "relevance": 0  # 待标注
                }
                for doc in results["final_top_10"]
            ],
            "stage1_top3_doc_ids": [d["doc_id"] for d in results["stage1_faiss"][:3]],
            "stage2_top3_doc_ids": [d["doc_id"] for d in results["stage2_roberta"][:3]],
            "stage3_top3_doc_ids": [d["doc_id"] for d in results["stage3_cross_encoder"][:3]],
            "notes": ""
        }
        annotation_data.append(item)

    # 保存
    output = {
        "instruction": """
标注说明:
- relevance 字段请填写:
  0 = 未标注
  1 = 不相关 (文档与问题完全无关)
  2 = 相关 (文档包含部分相关信息)
  3 = 高度相关 (文档包含大部分相关信息)
  4 = 完美匹配 (文档完全回答了问题)

- 请将标注完成后的文件保存为 annotated_data.json
- stage1/2/3_top3_doc_ids 显示了各阶段检索的Top-3文档ID，可用于分析
""".strip(),
        "data": annotation_data
    }

    with open('to_annotate.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Done. {len(QUESTIONS)} questions saved to to_annotate.json")
    print("Please annotate and save as annotated_data.json")


if __name__ == "__main__":
    generate_annotation_file()
