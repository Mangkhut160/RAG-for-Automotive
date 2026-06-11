# -*- coding: utf-8 -*-
"""
Query增强演示 - 不依赖模型，纯规则演示
"""

import json
import os
import sys
from pathlib import Path

os.environ['PYTHONIOENCODING'] = 'utf-8'
BASE_DIR = Path(__file__).resolve().parent

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

with open(BASE_DIR / 'data' / 'synonym_dictionary.json', 'r', encoding='utf-8') as f:
    dictionary = json.load(f)

synonym_groups = dictionary['synonym_groups']

term_to_group = {}
for group_name, group_data in synonym_groups.items():
    for term in group_data['synonyms']:
        term_to_group[term] = group_name


def extract_key_terms(query):
    found_terms = []
    for term in term_to_group:
        if term in query:
            found_terms.append(term)
    return sorted(found_terms, key=len, reverse=True)


def expand_query(query):
    key_terms = extract_key_terms(query)
    if not key_terms:
        return [query]

    expanded = [query]

    for term in key_terms[:2]:
        group_name = term_to_group.get(term)
        if not group_name:
            continue
        group_data = synonym_groups[group_name]
        candidates = [group_data['canonical'], *group_data['synonyms']]
        seen = set()
        for syn in candidates:
            if syn in seen or syn == term:
                continue
            seen.add(syn)
            new_query = query.replace(term, syn)
            if new_query not in expanded:
                expanded.append(new_query)
            if len(expanded) >= 4:
                return expanded

    return expanded


def demonstrate():
    test_queries = [
        "倒车影像怎么使用？",
        "新车磨合期要注意什么？",
        "自适应巡航怎么开启？",
        "座椅加热功能怎么用？",
        "蓝牙怎么连接手机？",
        "胎压监测系统怎么用？",
        "无钥匙进入系统怎么用？",
        "前机舱盖怎么打开？",
        "能量回收系统怎么设置？",
        "全景天窗怎么打开？",
    ]

    results = []

    for query in test_queries:
        key_terms = extract_key_terms(query)
        expanded = expand_query(query)

        result = {
            "original": query,
            "detected_terms": key_terms,
            "expanded_queries": expanded
        }
        results.append(result)

        print("=" * 70)
        print(f"原始查询: {query}")
        print(f"识别术语: {key_terms}")
        print("扩展查询:")
        for i, q in enumerate(expanded, start=1):
            print(f"  [{i}] {q}")

    output_path = BASE_DIR / 'query_enhancement_demo.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"演示完成，结果已保存到 {output_path.name}")
    print(f"共处理 {len(results)} 个查询")


if __name__ == "__main__":
    demonstrate()

