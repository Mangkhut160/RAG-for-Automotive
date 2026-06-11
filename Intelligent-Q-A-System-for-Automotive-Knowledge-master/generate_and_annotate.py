# -*- coding: utf-8 -*-
"""
Step 1: 生成50条待标注数据 + 自动预标注
"""

import json
import sys
import os
import torch
import numpy as np
import re

os.environ['PYTHONIOENCODING'] = 'utf-8'
sys.path.insert(0, '.')

from transformers import AutoTokenizer, AutoModel, RobertaTokenizer, RobertaModel
from sentence_transformers import CrossEncoder
import faiss

# 加载配置
with open('config.json', encoding='utf-8') as f:
    config = json.load(f)

# 50条测试问题
QUESTIONS = [
    # 1-10: 基础操作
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

    # 11-20: 功能配置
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

    # 21-30: 驾驶相关
    "车辆怎么启动？",
    "如何切换驾驶模式？",
    "能量回收系统怎么设置？",
    "坡道辅助系统怎么用？",
    "陡坡缓降系统怎么开启？",
    "倒车影像怎么使用？",
    "360全景影像怎么打开？",
    "自动泊车怎么操作？",
    "方向盘加热怎么开启？",
    "座椅通风怎么使用？",

    # 31-40: 保养维护
    "如何检查机油？",
    "制动液多久更换？",
    "冷却液怎么检查？",
    "保险丝在哪里？",
    "如何更换保险丝？",
    "遥控钥匙电池怎么换？",
    "车辆长期停放要注意什么？",
    "新车磨合期要注意什么？",
    "轮胎怎么保养？",
    "车身怎么清洁？",

    # 41-50: 安全与应急
    "道路救援电话是多少？",
    "车辆故障灯亮了怎么办？",
    "电瓶没电了怎么启动？",
    "紧急情况下怎么解锁车门？",
    "牵引车辆要注意什么？",
    "三角警示牌在哪里？",
    "补胎工具怎么使用？",
    "安全带怎么正确佩戴？",
    "儿童安全座椅怎么安装？",
    "防盗系统怎么开启？",
]


class RetrievalEvaluator:
    """三阶段检索器"""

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

    def retrieve_with_details(self, query_text, faiss_top_k=20, final_top_k=10):
        # 阶段1: FAISS
        query_vector = self.encode_text(query_text)
        distances, indices = self.index.search(query_vector, faiss_top_k)

        faiss_results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            faiss_results.append({
                "rank": i + 1,
                "doc_id": int(idx),
                "score": float(dist),
                "text": self.text_mapping[str(idx)]
            })

        candidate_texts = [self.text_mapping[str(idx)] for idx in indices[0]]

        # 阶段2: RoBERTa
        roberta_query_vector = self.roberta_encode([query_text])[0]
        roberta_text_vectors = self.roberta_encode(candidate_texts)
        similarities = np.dot(roberta_text_vectors, roberta_query_vector) / (
            np.linalg.norm(roberta_text_vectors, axis=1) * np.linalg.norm(roberta_query_vector))

        top_indices = np.argsort(similarities)[-10:][::-1]

        roberta_results = []
        for i, idx in enumerate(top_indices):
            roberta_results.append({
                "rank": i + 1,
                "doc_id": int(indices[0][idx]),
                "similarity": float(similarities[idx]),
                "text": candidate_texts[idx]
            })

        refined_texts = [candidate_texts[i] for i in top_indices]

        # 阶段3: Cross-Encoder
        cross_encoder_scores = self.cross_encoder.predict([(query_text, text) for text in refined_texts])
        sorted_indices = np.argsort(cross_encoder_scores)[::-1]

        cross_results = []
        for i, idx in enumerate(sorted_indices):
            cross_results.append({
                "rank": i + 1,
                "doc_id": int(indices[0][top_indices[idx]]),
                "score": float(cross_encoder_scores[idx]),
                "text": refined_texts[idx]
            })

        return cross_results[:final_top_k], [r["doc_id"] for r in faiss_results[:3]], \
               [r["doc_id"] for r in roberta_results[:3]], [r["doc_id"] for r in cross_results[:3]]


def auto_annotate(question, doc_text):
    """
    自动预标注相关性
    返回: 1=不相关, 2=相关, 3=高度相关, 4=完美匹配
    """
    question_lower = question.lower()
    doc_lower = doc_text.lower()

    # 提取问题关键词
    question_keywords = set(re.findall(r'[\u4e00-\u9fa5]+', question))

    # 计算关键词匹配
    matched_keywords = sum(1 for kw in question_keywords if kw in doc_text)

    # 特定问题匹配规则
    relevance = 1

    # 客服热线
    if "客服" in question or "服务热线" in question or "电话" in question:
        if "4006-010101" in doc_text or "客户服务热线" in doc_text or "客服" in doc_text:
            relevance = 4 if "4006-010101" in doc_text else 3

    # 前机舱盖
    elif "前机舱盖" in question or "机舱盖" in question:
        if "打开前机舱盖" in doc_text or "前机舱盖开启" in doc_text:
            relevance = 4
        elif "前机舱盖" in doc_text:
            relevance = 3

    # 座椅加热
    elif "座椅加热" in question:
        if "座椅加热" in doc_text and ("开启" in doc_text or "使用" in doc_text or "设置" in doc_text):
            relevance = 4
        elif "座椅加热" in doc_text:
            relevance = 3

    # 自适应巡航
    elif "自适应巡航" in question or "ACC" in question:
        if "自适应巡航" in doc_text or "ACC" in doc_text:
            relevance = 4 if "开启" in doc_text or "使用" in doc_text else 3

    # 空调温度
    elif "空调" in question and "温度" in question:
        if "空调温度" in doc_text or "调节空调温度" in doc_text:
            relevance = 4
        elif "空调" in doc_text and "温度" in doc_text:
            relevance = 3

    # 安全气囊
    elif "安全气囊" in question:
        if "安全气囊" in doc_text:
            relevance = 4 if "位置" in question or "位置" in doc_text else 3

    # 儿童锁
    elif "儿童锁" in question:
        if "儿童锁" in doc_text and ("设置" in doc_text or "启用" in doc_text or "开启" in doc_text):
            relevance = 4
        elif "儿童锁" in doc_text:
            relevance = 3

    # 雨刮片
    elif "雨刮" in question or "雨刮片" in question:
        if "更换雨刮" in doc_text or "雨刮片" in doc_text:
            relevance = 4 if "更换" in doc_text else 3

    # 胎压
    elif "胎压" in question:
        if "胎压监测" in doc_text or "D-TPMS" in doc_text:
            relevance = 4
        elif "胎压" in doc_text:
            relevance = 3

    # 蓝牙
    elif "蓝牙" in question:
        if "蓝牙" in doc_text and ("连接" in doc_text or "配对" in doc_text):
            relevance = 4
        elif "蓝牙" in doc_text:
            relevance = 3

    # HUD
    elif "HUD" in question or "抬头显示" in question:
        if "HUD" in doc_text or "抬头显示" in doc_text:
            relevance = 4 if "调节" in doc_text or "设置" in doc_text else 3

    # 尾门/后备箱
    elif "尾门" in question or "后备箱" in question:
        if "尾门" in doc_text or "后备箱" in doc_text:
            relevance = 4 if "电动" in doc_text or "打开" in doc_text else 3

    # 无钥匙进入
    elif "无钥匙" in question:
        if "无钥匙进入" in doc_text:
            relevance = 4
        elif "无钥匙" in doc_text:
            relevance = 3

    # 防冻液/冷却液
    elif "防冻液" in question or "冷却液" in question:
        if "防冻液" in doc_text or "冷却液" in doc_text:
            relevance = 4 if "检查" in doc_text else 3

    # OTA
    elif "OTA" in question:
        if "OTA" in doc_text or "远程升级" in doc_text:
            relevance = 4

    # 驻车
    elif "驻车" in question or "自动驻车" in question:
        if "自动驻车" in doc_text or "EPB" in doc_text:
            relevance = 4

    # 天窗
    elif "天窗" in question:
        if "天窗" in doc_text and ("打开" in doc_text or "开启" in doc_text):
            relevance = 4
        elif "天窗" in doc_text:
            relevance = 3

    # 氛围灯
    elif "氛围灯" in question:
        if "氛围灯" in doc_text:
            relevance = 4 if "设置" in doc_text else 3

    # 保养
    elif "保养" in question:
        if "保养" in doc_text and ("周期" in doc_text or "公里" in doc_text or "15000" in doc_text):
            relevance = 4
        elif "保养" in doc_text:
            relevance = 3

    # 启动
    elif "启动" in question and "车辆" in question:
        if "启动车辆" in doc_text or "车辆启动" in doc_text:
            relevance = 4

    # 驾驶模式
    elif "驾驶模式" in question:
        if "驾驶模式" in doc_text:
            relevance = 4

    # 能量回收
    elif "能量回收" in question:
        if "能量回收" in doc_text:
            relevance = 4

    # 坡道辅助
    elif "坡道辅助" in question:
        if "坡道辅助" in doc_text:
            relevance = 4

    # 陡坡缓降
    elif "陡坡缓降" in question:
        if "陡坡缓降" in doc_text:
            relevance = 4

    # 倒车影像
    elif "倒车影像" in question:
        if "倒车影像" in doc_text:
            relevance = 4

    # 360全景
    elif "360" in question or "全景影像" in question:
        if "360" in doc_text or "全景影像" in doc_text:
            relevance = 4

    # 泊车
    elif "泊车" in question:
        if "泊车" in doc_text:
            relevance = 4

    # 方向盘加热
    elif "方向盘加热" in question:
        if "方向盘加热" in doc_text:
            relevance = 4

    # 座椅通风
    elif "座椅通风" in question:
        if "座椅通风" in doc_text:
            relevance = 4

    # 机油
    elif "机油" in question:
        if "机油" in doc_text:
            relevance = 4

    # 制动液
    elif "制动液" in question:
        if "制动液" in doc_text:
            relevance = 4

    # 保险丝
    elif "保险丝" in question:
        if "保险丝" in doc_text:
            relevance = 4

    # 钥匙电池
    elif "钥匙电池" in question or "遥控钥匙" in question:
        if "钥匙电池" in doc_text or "遥控钥匙电池" in doc_text:
            relevance = 4

    # 轮胎保养
    elif "轮胎" in question and "保养" in question:
        if "轮胎" in doc_text and "保养" in doc_text:
            relevance = 4

    # 清洁
    elif "清洁" in question:
        if "清洁" in doc_text:
            relevance = 3

    # 道路救援
    elif "道路救援" in question or "救援电话" in question:
        if "道路救援" in doc_text or "4006-010101" in doc_text:
            relevance = 4

    # 故障灯
    elif "故障灯" in question:
        if "故障灯" in doc_text or "警告灯" in doc_text:
            relevance = 4

    # 电瓶没电
    elif "电瓶没电" in question or "电量" in question:
        if "电瓶" in doc_text or "电量" in doc_text or "启动" in doc_text:
            relevance = 3

    # 解锁车门
    elif "解锁" in question and "车门" in question:
        if "解锁" in doc_text and "车门" in doc_text:
            relevance = 4

    # 牵引
    elif "牵引" in question:
        if "牵引" in doc_text:
            relevance = 4

    # 三角警示牌
    elif "三角" in question or "警示牌" in question:
        if "三角警示牌" in doc_text:
            relevance = 4

    # 补胎
    elif "补胎" in question:
        if "补胎" in doc_text:
            relevance = 4

    # 安全带
    elif "安全带" in question:
        if "安全带" in doc_text:
            relevance = 4

    # 儿童座椅
    elif "儿童座椅" in question or "儿童安全座椅" in question:
        if "儿童座椅" in doc_text or "儿童安全座椅" in doc_text:
            relevance = 4

    # 防盗
    elif "防盗" in question:
        if "防盗" in doc_text:
            relevance = 4

    # 通用判断：关键词匹配数
    if relevance == 1:
        if matched_keywords >= 3:
            relevance = 2
        elif matched_keywords >= 5:
            relevance = 3

    return relevance


def generate_and_annotate():
    print("Initializing...")
    retriever = RetrievalEvaluator()

    annotation_data = []

    for i, question in enumerate(QUESTIONS):
        # 检索
        results, stage1_ids, stage2_ids, stage3_ids = retriever.retrieve_with_details(question)

        # 构建结果
        retrieved_docs = []
        for doc in results:
            # 自动预标注
            auto_rel = auto_annotate(question, doc["text"])

            retrieved_docs.append({
                "rank": doc["rank"],
                "doc_id": doc["doc_id"],
                "score": round(doc["score"], 4),
                "text_preview": doc["text"][:200].replace('\n', ' ') + "...",
                "relevance": auto_rel,  # 预标注
                "auto_annotated": True  # 标记为自动标注
            })

        annotation_data.append({
            "question_id": i + 1,
            "question": question,
            "retrieved_docs": retrieved_docs,
            "stage1_top3_doc_ids": stage1_ids,
            "stage2_top3_doc_ids": stage2_ids,
            "stage3_top3_doc_ids": stage3_ids,
            "notes": ""
        })

    # 保存
    output = {
        "instruction": """
标注说明:
- relevance 字段已自动预标注，请人工校验:
  1 = 不相关 (文档与问题完全无关)
  2 = 相关 (文档包含部分相关信息)
  3 = 高度相关 (文档包含大部分相关信息)
  4 = 完美匹配 (文档完全回答了问题)

- 修改后请保存此文件
- auto_annotated: true 表示自动标注，需要人工校验
""".strip(),
        "data": annotation_data
    }

    with open('annotated_data.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # 统计预标注结果
    rel_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    for item in annotation_data:
        for doc in item["retrieved_docs"]:
            rel_counts[doc["relevance"]] += 1

    print(f"Done. {len(QUESTIONS)} questions saved to annotated_data.json")
    print(f"Auto-annotation statistics:")
    print(f"  1 (不相关): {rel_counts[1]}")
    print(f"  2 (相关): {rel_counts[2]}")
    print(f"  3 (高度相关): {rel_counts[3]}")
    print(f"  4 (完美匹配): {rel_counts[4]}")


if __name__ == "__main__":
    generate_and_annotate()
