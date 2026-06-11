# -*- coding: utf-8 -*-
"""测试RAG检索效果"""
import json
import sys

# 测试检索
with open('./data/text_mapping.json', 'r', encoding='utf-8') as f:
    text_mapping = json.load(f)

print(f"Total chunks: {len(text_mapping)}")
print("\nSearching for chunks containing '座椅调节'...")
count = 0
for key, value in text_mapping.items():
    if '座椅' in value or '调节' in value:
        print(f"\nChunk {key}:")
        print(value[:200] + "..." if len(value) > 200 else value)
        count += 1
        if count >= 5:
            break

print(f"\n\nFound {count} relevant chunks")
