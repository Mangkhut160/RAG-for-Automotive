# -*- coding: utf-8 -*-
import json
import os
import sys
from pathlib import Path

os.environ['PYTHONIOENCODING'] = 'utf-8'
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from enhanced_retriever import EnhancedRetrievalEvaluator

SAMPLE_QUESTIONS = [
    {"id": 10, "question": "蓝牙怎么连接手机？"},
    {"id": 26, "question": "倒车影像怎么使用？"},
    {"id": 38, "question": "新车磨合期要注意什么？"},
    {"id": 17, "question": "自动驻车系统怎么用？"},
    {"id": 13, "question": "无钥匙进入系统怎么用？"},
]


def overlap_score(question, text):
    keywords = [
        '蓝牙', '连接', '手机', '倒车', '影像', '全景影像', '泊车',
        '新车', '磨合', '磨合期', '自动驻车', '驻车', 'EPB', '无钥匙', '进入'
    ]
    matched = sum(1 for kw in keywords if kw in question and kw in text)
    return matched


def main():
    retriever = EnhancedRetrievalEvaluator()
    rows = []
    for item in SAMPLE_QUESTIONS:
        q = item['question']
        orig = retriever.retrieve_with_enhancement(q, use_expansion=False)
        enh = retriever.retrieve_with_enhancement(q, use_expansion=True)
        orig_top = orig['results'][0] if orig['results'] else None
        enh_top = enh['results'][0] if enh['results'] else None
        rows.append({
            'question_id': item['id'],
            'question': q,
            'expanded_queries': enh['expanded_queries'],
            'original_top1_doc_id': orig_top['doc_id'] if orig_top else None,
            'original_top1_score': orig_top['score'] if orig_top else None,
            'original_top1_overlap': overlap_score(q, orig_top['text']) if orig_top else 0,
            'original_top1_preview': (orig_top['text'][:120] if orig_top else ''),
            'enhanced_top1_doc_id': enh_top['doc_id'] if enh_top else None,
            'enhanced_top1_score': enh_top.get('final_score', enh_top['score']) if enh_top else None,
            'enhanced_top1_overlap': overlap_score(q, enh_top['text']) if enh_top else 0,
            'enhanced_top1_preview': (enh_top['text'][:120] if enh_top else ''),
        })

    output_path = BASE_DIR / 'sample_retrieval_comparison.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f'saved {output_path.name}')


if __name__ == '__main__':
    main()
