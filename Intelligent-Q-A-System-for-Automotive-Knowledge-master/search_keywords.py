# -*- coding: utf-8 -*-
"""
直接搜索知识库中的关键词
"""

import json

with open('data/text_mapping.json', 'r', encoding='utf-8') as f:
    text_mapping = json.load(f)

keywords = ['倒车', '影像', '磨合', '磨合期', '倒车影像', '新车']

print("Searching keywords in knowledge base...")
print("=" * 60)

for kw in keywords:
    found = []
    for doc_id, text in text_mapping.items():
        if kw in text:
            # 找到关键词所在位置
            idx = text.find(kw)
            context = text[max(0, idx-50):idx+100].replace('\n', ' ')
            found.append({
                'doc_id': doc_id,
                'context': context
            })

    print(f"\nKeyword: '{kw}' - Found in {len(found)} documents")
    if found:
        for item in found[:3]:  # 只显示前3个
            print(f"  Doc {item['doc_id']}: ...{item['context']}...")
