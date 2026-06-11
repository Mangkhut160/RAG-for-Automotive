# -*- coding: utf-8 -*-
import json
import jieba
import numpy as np
from transformers import BertTokenizer, BertModel
import wikipedia
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import re
import os

# 设置wikipedia语言为中文
wikipedia.set_lang("zh")

# 加载配置
with open('config.json', encoding='utf-8') as config_file:
    config = json.load(config_file)

class KnowledgeGraph:
    def __init__(self):
        self.wiki_api_url = "https://en.wikipedia.org/w/api.php"
        # 初始化BERT模型和分词器
        self.tokenizer = BertTokenizer.from_pretrained(config['tiny_bert_model_path'])
        self.model = BertModel.from_pretrained(config['tiny_bert_model_path'])
        self.model.eval()

    def extract_keywords(self, context):
        # 使用jieba进行中文分词
        context = " ".join(jieba.cut(context))

        # 使用TF-IDF初步筛选关键词
        tfidf_vectorizer = TfidfVectorizer(max_features=20)             # 限制最多20个词
        try:
            tfidf_matrix = tfidf_vectorizer.fit_transform([context])        # 将上下文文本转换为TF-IDF矩阵
            feature_names = tfidf_vectorizer.get_feature_names_out()        # 获取词汇表
        except ValueError:
            # 如果词汇表为空，直接返回空列表
            return []

        # 提取TF-IDF分数最高的5个关键词
        top_features = np.array(feature_names)[np.argsort(tfidf_matrix.toarray()[0])[-5:]]
        try:
            print("Top TF-IDF Keywords:", top_features)
        except UnicodeEncodeError:
            pass  # 忽略编码错误

        # 使用BERT模型进一步处理这些关键词
        keyword_embeddings = []
        for word in top_features:
            word_inputs = self.tokenizer(word, return_tensors='pt')  # 将词转换为BERT模型输入格式
            with torch.no_grad():
                word_outputs = self.model(**word_inputs)    # 送入模型得到embedding的词
            word_embedding = word_outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            keyword_embeddings.append((word, word_embedding))

        # 对句子进行BERT嵌入
        inputs = self.tokenizer(context, return_tensors='pt')
        with torch.no_grad():
            outputs = self.model(**inputs)
        sentence_embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

        # 计算词嵌入和句子嵌入之间的余弦相似度
        similarities = []
        for word, word_embedding in keyword_embeddings:
            similarity = np.dot(word_embedding, sentence_embedding) / (np.linalg.norm(word_embedding) * np.linalg.norm(sentence_embedding))
            similarities.append((word, similarity))

        # 按照相似度降序排列，并取前5个最相关的词
        top_keywords = sorted(similarities, key=lambda x: x[1], reverse=True)[:5]
        return [word for word, _ in top_keywords]

    def search_wikipedia(self, query):
        # 使用维基百科的 Python API 进行搜索
        # search_results = self.wiki_api.search(query, results=config['knowledge_graph_search_number'])
        search_results = wikipedia.search(query, results=config['knowledge_graph_search_number'])
        return search_results

    def enrich(self, context):
        """从上下文中提取关键词并获取相关补充信息"""
        keywords = self.extract_keywords(context)
        if not keywords:
            return ""

        supplementary_info = []
        for keyword in keywords:
            try:
                search_results = self.search_wikipedia(keyword)
                if search_results:
                    try:
                        page = wikipedia.page(search_results[0], auto_suggest=False)
                        summary = page.summary[:200]
                        supplementary_info.append(summary)
                    except Exception:
                        pass
            except Exception:
                continue
        if supplementary_info:
            return " ".join(supplementary_info)

        return ""


if __name__ == "__main__":
    knowledge_graph = KnowledgeGraph()
    test_context = "美国奢侈品汽车品牌，例如法拉利、兰博基尼、保时捷等车在国际的排行榜中，谁的名气最高？" 
    print(knowledge_graph.enrich(test_context))