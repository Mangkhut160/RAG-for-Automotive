# -*- coding: utf-8 -*-
"""
测试Query增强模块 - 不依赖模型
"""

import json
import os
import sys
from pathlib import Path

os.environ['PYTHONIOENCODING'] = 'utf-8'
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from query_enhancer import QueryEnhancer

TEST_QUESTIONS = [
    "倒车影像怎么使用？",
    "新车磨合期要注意什么？",
    "自适应巡航怎么开启？",
    "座椅加热功能怎么用？",
    "蓝牙怎么连接手机？",
    "前机舱盖怎么打开？",
    "胎压监测系统怎么用？",
    "无钥匙进入系统怎么用？",
]


def main():
    enhancer = QueryEnhancer()

    results = []
    for question in TEST_QUESTIONS:
        enhanced = enhancer.enhance_for_retrieval(question)
        results.append(enhanced)

    output_path = BASE_DIR / 'query_enhancement_test.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    for r in results:
        print(f"Query: {r['original_query']}")
        print(f"  Keywords: {r['key_terms']}")
        print(f"  Expanded: {r['expanded_queries']}")
        print()


if __name__ == "__main__":
    main()
