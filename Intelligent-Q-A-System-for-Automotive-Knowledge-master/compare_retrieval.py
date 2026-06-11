# -*- coding: utf-8 -*-
"""
对比测试：原始检索 vs 增强检索（方案A - 选择性扩写）
"""

import json
import sys
import os
from pathlib import Path

os.environ['PYTHONIOENCODING'] = 'utf-8'
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from enhanced_retriever import EnhancedRetrievalEvaluator

FAILED_QUESTIONS = [
    {"id": 1, "question": "领克汽车的客户服务热线是多少？"},
    {"id": 3, "question": "座椅加热功能怎么使用？"},
    {"id": 4, "question": "自适应巡航系统怎么开启？"},
    {"id": 5, "question": "如何调节空调温度？"},
    {"id": 6, "question": "安全气囊在什么位置？"},
    {"id": 7, "question": "儿童锁怎么设置？"},
    {"id": 8, "question": "如何更换雨刮片？"},
    {"id": 9, "question": "胎压监测系统怎么用？"},
    {"id": 10, "question": "蓝牙怎么连接手机？"},
    {"id": 11, "question": "HUD抬头显示怎么调节？"},
    {"id": 12, "question": "后备箱怎么电动打开？"},
    {"id": 13, "question": "无钥匙进入系统怎么用？"},
    {"id": 14, "question": "防冻液怎么检查？"},
    {"id": 15, "question": "OTA升级怎么操作？"},
    {"id": 16, "question": "如何设置尾门开启角度？"},
    {"id": 17, "question": "自动驻车系统怎么用？"},
    {"id": 18, "question": "全景天窗怎么打开？"},
    {"id": 19, "question": "氛围灯怎么设置？"},
    {"id": 20, "question": "保养周期是多少公里？"},
    {"id": 21, "question": "车辆怎么启动？"},
    {"id": 22, "question": "如何切换驾驶模式？"},
    {"id": 23, "question": "能量回收系统怎么设置？"},
    {"id": 24, "question": "坡道辅助系统怎么用？"},
    {"id": 25, "question": "陡坡缓降系统怎么开启？"},
    {"id": 26, "question": "倒车影像怎么使用？"},
    {"id": 27, "question": "360全景影像怎么打开？"},
    {"id": 28, "question": "自动泊车怎么操作？"},
    {"id": 29, "question": "方向盘加热怎么开启？"},
    {"id": 30, "question": "座椅通风怎么使用？"},
    {"id": 31, "question": "如何检查机油？"},
    {"id": 32, "question": "制动液多久更换？"},
    {"id": 33, "question": "冷却液怎么检查？"},
    {"id": 34, "question": "保险丝在哪里？"},
    {"id": 35, "question": "如何更换保险丝？"},
    {"id": 36, "question": "遥控钥匙电池怎么换？"},
    {"id": 37, "question": "车辆长期停放要注意什么？"},
    {"id": 38, "question": "新车磨合期要注意什么？"},
    {"id": 39, "question": "轮胎怎么保养？"},
    {"id": 40, "question": "车身怎么清洁？"},
    {"id": 41, "question": "道路救援电话是多少？"},
    {"id": 42, "question": "车辆故障灯亮了怎么办？"},
    {"id": 43, "question": "电瓶没电了怎么启动？"},
    {"id": 44, "question": "紧急情况下怎么解锁车门？"},
    {"id": 45, "question": "牵引车辆要注意什么？"},
    {"id": 46, "question": "三角警示牌在哪里？"},
    {"id": 47, "question": "补胎工具怎么使用？"},
    {"id": 48, "question": "安全带怎么正确佩戴？"},
    {"id": 49, "question": "儿童安全座椅怎么安装？"},
    {"id": 50, "question": "防盗系统怎么开启？"},
]


def check_relevance(question: str, doc_text: str) -> int:
    keywords = []
    for kw in ['客服', '热线', '电话', '机舱盖', '引擎盖', '座椅加热', '座椅通风',
               '自适应巡航', 'ACC', '空调', '温度', '安全气囊', '气囊', '儿童锁',
               '雨刮', '雨刮片', '胎压', 'TPMS', '蓝牙', '连接', 'HUD', '抬头显示',
               '尾门', '后备箱', '无钥匙', '进入', '防冻液', '冷却液', 'OTA', '升级',
               '驻车', 'EPB', '天窗', '氛围灯', '保养', '周期', '启动', '车辆',
               '驾驶模式', '能量回收', '坡道辅助', '陡坡缓降', '倒车影像', '360',
               '全景影像', '泊车', '方向盘加热', '机油', '制动液', '保险丝',
               '钥匙电池', '轮胎', '清洁', '道路救援', '故障灯', '电瓶', '电量',
               '解锁', '车门', '牵引', '三角', '警示牌', '补胎', '安全带',
               '儿童座椅', '防盗', '报警', '磨合', '新车']:
        if kw in question:
            keywords.append(kw)

    matched = sum(1 for kw in keywords if kw in doc_text)

    if matched >= 2:
        return 3
    if matched >= 1:
        return 2
    return 1


def max_relevance(question: str, docs):
    if not docs:
        return 1
    return max(check_relevance(question, d['text']) for d in docs[:5])


def run_comparison():
    print("Initializing retriever...")
    retriever = EnhancedRetrievalEvaluator()

    results = []

    for item in FAILED_QUESTIONS:
        qid = item['id']
        question = item['question']

        enhanced_result = retriever.retrieve_with_enhancement(question, use_expansion=True)
        original_result = retriever.retrieve_with_enhancement(question, use_expansion=False)

        enhanced_docs = enhanced_result['results']
        original_docs = original_result['results']

        enhanced_max_rel = max_relevance(question, enhanced_docs)
        original_max_rel = max_relevance(question, original_docs)

        has_relevant_enhanced = enhanced_max_rel >= 2
        has_relevant_original = original_max_rel >= 2

        results.append({
            "question_id": qid,
            "question": question,
            "key_terms": enhanced_result['key_terms'],
            "expanded_queries": enhanced_result['expanded_queries'],
            "search_keywords": enhanced_result['search_keywords'],
            "confidence": enhanced_result['confidence'],
            "expansion_triggered": enhanced_result['expansion_triggered'],
            "original_max_relevance": original_max_rel,
            "enhanced_max_relevance": enhanced_max_rel,
            "original_has_relevant": has_relevant_original,
            "enhanced_has_relevant": has_relevant_enhanced,
            "improved": enhanced_max_rel > original_max_rel,
            "original_top1_text": original_docs[0]['text'][:150] if original_docs else "",
            "enhanced_top1_text": enhanced_docs[0]['text'][:150] if enhanced_docs else ""
        })

    total = len(results)
    original_relevant = sum(1 for r in results if r['original_has_relevant'])
    enhanced_relevant = sum(1 for r in results if r['enhanced_has_relevant'])
    improved = sum(1 for r in results if r['improved'])

    expansion_triggered_count = sum(1 for r in results if r['expansion_triggered'])
    reason_counts = {}
    for r in results:
        if r['expansion_triggered']:
            reason = r['confidence'].get('reason', 'unknown')
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    summary = {
        "total_questions": total,
        "original_relevant_count": original_relevant,
        "enhanced_relevant_count": enhanced_relevant,
        "improved_count": improved,
        "regressed_count": sum(1 for r in results if r['original_has_relevant'] and not r['enhanced_has_relevant']),
        "original_recall_rate": round(original_relevant / total * 100, 1),
        "enhanced_recall_rate": round(enhanced_relevant / total * 100, 1),
        "improvement": round((enhanced_relevant - original_relevant) / total * 100, 1),
        "expansion_triggered_count": expansion_triggered_count,
        "expansion_triggered_rate": round(expansion_triggered_count / total * 100, 1),
        "expansion_reason_counts": reason_counts
    }

    output = {
        "summary": summary,
        "detailed_results": results
    }

    output_path = BASE_DIR / 'retrieval_comparison.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("方案A对比测试结果（选择性扩写）")
    print("=" * 60)
    print(f"总问题数: {total}")
    print(f"原始检索 - 有相关结果: {original_relevant} ({summary['original_recall_rate']}%)")
    print(f"增强检索 - 有相关结果: {enhanced_relevant} ({summary['enhanced_recall_rate']}%)")
    print(f"改进问题数: {improved}")
    print(f"退化问题数: {summary['regressed_count']}")
    print(f"召回率变化: {summary['improvement']}%")
    print(f"扩写触发: {expansion_triggered_count}/{total} ({summary['expansion_triggered_rate']}%)")
    for reason, count in sorted(reason_counts.items()):
        print(f"  - {reason}: {count}")
    print(f"\n详细结果已保存到 {output_path.name}")


if __name__ == "__main__":
    run_comparison()
