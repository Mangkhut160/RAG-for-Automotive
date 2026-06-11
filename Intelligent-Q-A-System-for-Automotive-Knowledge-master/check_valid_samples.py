# -*- coding: utf-8 -*-
"""
Step 1.5: 检查问题有效性
筛选出有效样本（Top-5中至少有相关内容）和无效样本
"""

import json
import sys
import os

os.environ['PYTHONIOENCODING'] = 'utf-8'

# 加载数据
with open('annotated_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 加载完整知识库文本
with open('data/text_mapping.json', 'r', encoding='utf-8') as f:
    text_mapping = json.load(f)

# 合并所有文档用于搜索
all_docs = []
for doc_id, doc_text in text_mapping.items():
    all_docs.append({
        'doc_id': int(doc_id),
        'text': doc_text
    })

full_text = '\n\n'.join([d['text'] for d in all_docs])


def check_in_manual(question):
    """检查问题相关内容是否在手册中存在"""
    # 提取关键词
    keywords = []
    question_lower = question.lower()

    # 汽车相关关键词
    car_keywords = [
        '客服', '热线', '电话', '机舱盖', '引擎盖', '座椅加热', '座椅通风',
        '自适应巡航', 'ACC', '空调', '温度', '安全气囊', '气囊', '儿童锁',
        '雨刮', '雨刮片', '胎压', 'TPMS', '蓝牙', '连接', 'HUD', '抬头显示',
        '尾门', '后备箱', '无钥匙', '进入', '防冻液', '冷却液', 'OTA', '升级',
        '驻车', 'EPB', '天窗', '氛围灯', '保养', '周期', '启动', '车辆',
        '驾驶模式', '能量回收', '坡道辅助', '陡坡缓降', '倒车影像', '360',
        '全景影像', '泊车', '方向盘加热', '机油', '制动液', '保险丝',
        '钥匙电池', '轮胎', '清洁', '道路救援', '故障灯', '电瓶', '电量',
        '解锁', '车门', '牵引', '三角', '警示牌', '补胎', '安全带',
        '儿童座椅', '防盗', '报警', '座椅调节', '方向盘调节'
    ]

    for kw in car_keywords:
        if kw in question:
            keywords.append(kw)

    # 在手册中搜索关键词
    found_keywords = []
    for kw in keywords:
        if kw in full_text:
            found_keywords.append(kw)

    return found_keywords, keywords


# 分析每个问题
valid_samples = []
invalid_samples = []

for item in data['data']:
    qid = item['question_id']
    question = item['question']
    docs = item['retrieved_docs']

    # 检查Top-5中是否有相关及以上（relevance >= 2）
    has_relevant = False
    max_relevance = 0
    relevant_count = 0

    for doc in docs:
        if doc['relevance'] >= 2:
            has_relevant = True
            relevant_count += 1
        max_relevance = max(max_relevance, doc['relevance'])

    # 检查手册中是否有相关内容
    found_kw, all_kw = check_in_manual(question)

    sample = {
        'question_id': qid,
        'question': question,
        'max_relevance': max_relevance,
        'relevant_count': relevant_count,
        'found_keywords': found_kw,
        'all_keywords': all_kw,
        'in_manual': len(found_kw) > 0
    }

    if has_relevant:
        valid_samples.append(sample)
    else:
        invalid_samples.append(sample)


# 保存报告
report = {
    'summary': {
        'total_questions': len(data['data']),
        'valid_samples': len(valid_samples),
        'invalid_samples': len(invalid_samples),
        'invalid_but_in_manual': sum(1 for s in invalid_samples if s['in_manual']),
        'invalid_not_in_manual': sum(1 for s in invalid_samples if not s['in_manual'])
    },
    'valid_samples': valid_samples,
    'invalid_samples': invalid_samples
}

with open('sample_validity_report.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(f"Done. Total: {len(data['data'])}, Valid: {len(valid_samples)}, Invalid: {len(invalid_samples)}")
print(f"Invalid but in manual: {sum(1 for s in invalid_samples if s['in_manual'])}")
print(f"Invalid NOT in manual: {sum(1 for s in invalid_samples if not s['in_manual'])}")
