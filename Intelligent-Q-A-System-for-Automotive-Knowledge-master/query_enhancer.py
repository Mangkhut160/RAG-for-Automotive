# -*- coding: utf-8 -*-
"""
Query增强模块 - 基于同义词词典的查询扩展
"""

import json
import os
from pathlib import Path

os.environ['PYTHONIOENCODING'] = 'utf-8'

BASE_DIR = Path(__file__).resolve().parent


class QueryEnhancer:
    """Query增强器 - 扩展用户查询以提高召回率"""

    def __init__(self, dict_path='data/synonym_dictionary.json'):
        dictionary_path = Path(dict_path)
        if not dictionary_path.is_absolute():
            dictionary_path = BASE_DIR / dictionary_path

        with open(dictionary_path, 'r', encoding='utf-8') as f:
            self.dictionary = json.load(f)

        self.synonym_groups = self.dictionary['synonym_groups']
        self.query_patterns = self.dictionary['query_patterns']

        self.term_to_group = {}
        for group_name, group_data in self.synonym_groups.items():
            for term in group_data['synonyms']:
                self.term_to_group[term] = group_name

    def extract_key_terms(self, query):
        """从查询中提取关键术语"""
        found_terms = []
        for term in self.term_to_group:
            if term in query:
                found_terms.append(term)
        return sorted(found_terms, key=len, reverse=True)

    def expand_term(self, term):
        """扩展单个术语的同义词"""
        if term not in self.term_to_group:
            return [term]

        group_name = self.term_to_group[term]
        group_data = self.synonym_groups[group_name]

        expanded = []
        for candidate in [group_data['canonical'], *group_data['synonyms']]:
            if candidate not in expanded:
                expanded.append(candidate)
        return expanded

    def get_related_terms(self, term):
        """获取相关术语"""
        if term not in self.term_to_group:
            return []

        group_name = self.term_to_group[term]
        group_data = self.synonym_groups[group_name]

        related = []
        for related_term in group_data.get('related', []):
            if related_term in self.synonym_groups:
                related.append(self.synonym_groups[related_term]['canonical'])
        return related

    def expand_query(self, query, max_expansions=3):
        """
        扩展查询，生成多个查询变体

        Args:
            query: 原始查询
            max_expansions: 最大扩展数量

        Returns:
            list: 扩展后的查询列表
        """
        key_terms = self.extract_key_terms(query)

        if not key_terms:
            return [query]

        expanded_queries = [query]

        for term in key_terms[:2]:
            expansions = self.expand_term(term)
            for exp_term in expansions:
                if exp_term == term:
                    continue
                new_query = query.replace(term, exp_term)
                if new_query not in expanded_queries:
                    expanded_queries.append(new_query)
                if len(expanded_queries) >= max_expansions + 1:
                    return expanded_queries

        return expanded_queries

    def generate_search_keywords(self, query):
        """
        生成搜索关键词列表，用于BM25等关键词检索

        Args:
            query: 原始查询

        Returns:
            list: 关键词列表
        """
        keywords = []

        key_terms = self.extract_key_terms(query)
        for term in key_terms:
            for expansion in self.expand_term(term):
                if expansion not in keywords:
                    keywords.append(expansion)

        for patterns in self.query_patterns.values():
            for pattern in patterns:
                if pattern in query and pattern not in keywords:
                    keywords.append(pattern)
                    break

        return keywords

    def enhance_for_retrieval(self, query):
        """
        为检索生成增强信息

        Returns:
            dict: 包含原始查询、扩展查询、关键词等信息
        """
        key_terms = self.extract_key_terms(query)

        term_details = []
        for term in key_terms[:3]:
            group_name = self.term_to_group.get(term)
            if group_name:
                group_data = self.synonym_groups[group_name]
                term_details.append({
                    'original': term,
                    'canonical': group_data['canonical'],
                    'synonyms': group_data['synonyms'][:5],
                    'related': group_data.get('related', [])[:3]
                })

        return {
            'original_query': query,
            'expanded_queries': self.expand_query(query),
            'search_keywords': self.generate_search_keywords(query),
            'key_terms': key_terms,
            'term_details': term_details
        }


def test_query_enhancer():
    """测试Query增强器"""
    enhancer = QueryEnhancer()

    test_queries = [
        "倒车影像怎么使用？",
        "新车磨合期要注意什么？",
        "自适应巡航怎么开启？",
        "座椅加热功能怎么用？",
        "胎压监测系统怎么用？",
        "蓝牙怎么连接手机？",
        "前机舱盖怎么打开？",
    ]

    results = []
    for query in test_queries:
        enhanced = enhancer.enhance_for_retrieval(query)
        results.append(enhanced)

        print(f"\n{'='*60}")
        print(f"原始查询: {query}")
        print(f"关键术语: {enhanced['key_terms']}")
        print(f"扩展查询: {enhanced['expanded_queries']}")
        print(f"搜索关键词: {enhanced['search_keywords'][:10]}")

    output_path = BASE_DIR / 'query_enhancement_test.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n\n测试结果已保存到 {output_path.name}")


if __name__ == "__main__":
    test_query_enhancer()

