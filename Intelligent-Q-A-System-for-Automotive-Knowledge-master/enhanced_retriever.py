# -*- coding: utf-8 -*-
"""
增强版检索器 - 集成Query增强模块+BM25混合检索
三阶段检索 + Query扩展 + BM25关键词检索
"""

import json
import sys
import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Dict

import torch
import numpy as np

os.environ['PYTHONIOENCODING'] = 'utf-8'
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from transformers import AutoTokenizer, AutoModel, RobertaTokenizer, RobertaModel
from sentence_transformers import CrossEncoder
import faiss
from rank_bm25 import BM25Okapi

from query_enhancer import QueryEnhancer


class EnhancedRetrievalEvaluator:
    """增强版三阶段检索器 - 支持Query增强"""

    MAGNET_DOC_IDS = {0, 27, 378, 415}

    def __init__(self, config_path='config.json'):
        config_file = Path(config_path)
        if not config_file.is_absolute():
            config_file = BASE_DIR / config_file

        with open(config_file, encoding='utf-8') as f:
            self.config = json.load(f)

        print("Loading models...")
        self.tokenizer = AutoTokenizer.from_pretrained(str(BASE_DIR / self.config['embedding_model_path']))
        self.model = AutoModel.from_pretrained(str(BASE_DIR / self.config['embedding_model_path']))
        self.index = faiss.read_index(self._prepare_faiss_index_path(BASE_DIR / self.config['vector_dbindex_path']))

        self.roberta_tokenizer = RobertaTokenizer.from_pretrained(str(BASE_DIR / self.config['roberta-base_path']))
        self.roberta_model = RobertaModel.from_pretrained(str(BASE_DIR / self.config['roberta-base_path']))

        self.cross_encoder = CrossEncoder(str(BASE_DIR / self.config['cross-encoder_path']))

        with open(BASE_DIR / self.config['text_mapping_path'], 'r', encoding='utf-8') as f:
            self.text_mapping = json.load(f)

        self.query_enhancer = QueryEnhancer()
        self._build_bm25_index()
        print("Models loaded.")

    def _build_bm25_index(self):
        print("Building BM25 index...")
        self.bm25_doc_ids = []
        self.bm25_corpus = []
        for doc_id, text in sorted(self.text_mapping.items(), key=lambda x: int(x[0])):
            self.bm25_doc_ids.append(int(doc_id))
            tokens = list(text)
            self.bm25_corpus.append(tokens)
        self.bm25 = BM25Okapi(self.bm25_corpus)
        print(f"BM25 index built with {len(self.bm25_corpus)} documents.")

    def _prepare_faiss_index_path(self, index_path: Path) -> str:
        index_path = Path(index_path)
        if index_path.is_absolute():
            resolved = index_path
        else:
            resolved = BASE_DIR / index_path

        resolved = resolved.resolve()
        if all(ord(ch) < 128 for ch in str(resolved)):
            return str(resolved)

        cache_dir = Path(tempfile.gettempdir()) / 'rag_faiss_cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_index_path = cache_dir / 'index.faiss'
        shutil.copy2(resolved, cached_index_path)
        return str(cached_index_path)

    def encode_text(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).cpu().numpy()

    def roberta_encode(self, texts):
        inputs = self.roberta_tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            outputs = self.roberta_model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).cpu().numpy()

    def retrieve_bm25(self, query_text: str, top_k: int = 20) -> List[Dict]:
        query_tokens = list(query_text)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[-top_k:][::-1]
        results = []
        for rank, idx in enumerate(top_indices, start=1):
            doc_id = self.bm25_doc_ids[idx]
            text = self.text_mapping.get(str(doc_id), "")
            results.append({
                "rank": rank,
                "doc_id": doc_id,
                "score": float(scores[idx]),
                "text": text
            })
        return results

    def _rrf_fusion(self, faiss_results: List[Dict], bm25_results: List[Dict], k: int = 60) -> List[int]:
        rrf_scores = {}
        for result in faiss_results:
            doc_id = result['doc_id']
            rank = result.get('faiss_rank', result.get('rank', 1))
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (rank + k)
        for result in bm25_results:
            doc_id = result['doc_id']
            rank = result.get('bm25_rank', result.get('rank', 1))
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (rank + k)
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, score in sorted_docs]

    def retrieve_single_query(self, query_text: str, faiss_top_k: int = 20, final_top_k: int = 5,
                               use_bm25: bool = True) -> List[Dict]:
        query_vector = self.encode_text(query_text)
        distances, indices = self.index.search(query_vector, faiss_top_k)

        faiss_candidates = []
        for idx in indices[0]:
            doc_id = int(idx)
            text = self.text_mapping.get(str(doc_id))
            if text is None:
                continue
            faiss_candidates.append({"doc_id": doc_id, "text": text, "faiss_rank": len(faiss_candidates) + 1})

        bm25_candidates = []
        if use_bm25:
            bm25_results = self.retrieve_bm25(query_text, top_k=faiss_top_k)
            for r in bm25_results:
                r['bm25_rank'] = r['rank']
            bm25_candidates = bm25_results

        if use_bm25 and bm25_candidates:
            # 拼接去重策略 + BM25保底机制:
            # 1. BM25前3名直接锁定Top-3位置
            # 2. 剩余位置由拼接后的候选集经CE重排决定
            fused_doc_ids = []
            bm25_ids = [r['doc_id'] for r in bm25_candidates[:faiss_top_k]]
            faiss_ids = [c['doc_id'] for c in faiss_candidates]

            # 步骤1: BM25 top-3直接锁定Top-3（这些是关键词高度匹配的文档）
            bm25_top3 = bm25_ids[:3]
            for doc_id in bm25_top3:
                if doc_id not in fused_doc_ids:
                    fused_doc_ids.append(doc_id)

            # 步骤2: 剩余位置填入其他候选(BM25 4-8 + FAISS 1-8，去重)
            # 限制总数候选集为12个左右，保持与原来FAISS-only相近
            remaining_from_bm25 = [d for d in bm25_ids[3:8] if d not in fused_doc_ids]
            remaining_from_faiss = [d for d in faiss_ids[:8] if d not in fused_doc_ids]

            for doc_id in remaining_from_bm25 + remaining_from_faiss:
                if doc_id not in fused_doc_ids:
                    fused_doc_ids.append(doc_id)
        else:
            fused_doc_ids = [c['doc_id'] for c in faiss_candidates]

        candidate_texts = []
        candidate_doc_ids = []
        for doc_id in fused_doc_ids:
            text = self.text_mapping.get(str(doc_id))
            if text:
                candidate_doc_ids.append(doc_id)
                candidate_texts.append(text)

        if not candidate_texts:
            return []

        # 步骤1: RoBERTa重排
        roberta_query_vector = self.roberta_encode([query_text])[0]
        roberta_text_vectors = self.roberta_encode(candidate_texts)
        similarities = np.dot(roberta_text_vectors, roberta_query_vector) / (
            np.linalg.norm(roberta_text_vectors, axis=1) * np.linalg.norm(roberta_query_vector)
        )

        rerank_k = min(10, len(candidate_texts))
        top_indices = np.argsort(similarities)[-rerank_k:][::-1]
        refined_texts = [candidate_texts[idx] for idx in top_indices]
        refined_doc_ids = [candidate_doc_ids[idx] for idx in top_indices]

        # 步骤2: Cross-Encoder重排
        cross_encoder_scores = self.cross_encoder.predict([(query_text, text) for text in refined_texts])
        sorted_indices = np.argsort(cross_encoder_scores)[::-1]

        # 步骤3: 如果启用BM25，强制BM25 top-3在最终结果中保持优势
        if use_bm25:
            bm25_top3_ids = set(r['doc_id'] for r in bm25_candidates[:3])
            # 在CE排序结果中，确保BM25 top-3至少有一个在前3名
            ce_ranked_ids = [refined_doc_ids[i] for i in sorted_indices]
            final_ce_top_ids = set(ce_ranked_ids[:3])
            if not (bm25_top3_ids & final_ce_top_ids):
                # BM25 top-3全部被踢出，需要调整
                adjusted_results = []
                # 先加入BM25 top-3（按BM25分数）
                for bm25_r in bm25_candidates[:3]:
                    doc_id = bm25_r['doc_id']
                    text = self.text_mapping.get(str(doc_id), "")
                    if text:
                        adjusted_results.append({
                            "doc_id": doc_id,
                            "text": text,
                            "score": bm25_r['score']
                        })
                # 再加入CE排序的结果（排除已添加的）
                for i in sorted_indices:
                    doc_id = refined_doc_ids[i]
                    if doc_id not in bm25_top3_ids:
                        adjusted_results.append({
                            "doc_id": doc_id,
                            "text": refined_texts[i],
                            "score": float(cross_encoder_scores[i])
                        })
                # 生成最终结果
                cross_results = []
                for rank, result in enumerate(adjusted_results[:final_top_k], start=1):
                    cross_results.append({
                        "rank": rank,
                        "doc_id": result['doc_id'],
                        "score": result['score'],
                        "text": result['text']
                    })
                return cross_results

        # 正常CE重排流程
        cross_results = []
        for rank, idx in enumerate(sorted_indices[:final_top_k], start=1):
            cross_results.append({
                "rank": rank,
                "doc_id": refined_doc_ids[idx],
                "score": float(cross_encoder_scores[idx]),
                "text": refined_texts[idx]
            })

        return cross_results

    def _keyword_overlap_count(self, text: str, keywords: List[str]) -> int:
        return sum(1 for keyword in keywords if keyword and keyword in text)

    def _build_confidence_info(self, results: List[Dict], search_keywords: List[str]) -> Dict:
        if not results:
            return {
                'top1_doc_id': None,
                'top1_score': None,
                'top3_max_overlap': 0,
                'is_magnet_doc': False,
                'should_expand': True,
                'reason': 'no_results'
            }

        top1 = results[0]
        top3_max_overlap = max(self._keyword_overlap_count(result['text'], search_keywords) for result in results[:3])
        top1_score = float(top1['score'])
        is_magnet_doc = top1['doc_id'] in self.MAGNET_DOC_IDS

        should_expand = False
        reason = 'high_confidence'

        if top1_score < 2.0:
            should_expand = True
            reason = 'low_score'
        elif is_magnet_doc and top3_max_overlap == 0:
            should_expand = True
            reason = 'magnet_doc_without_keyword_overlap'

        return {
            'top1_doc_id': top1['doc_id'],
            'top1_score': top1_score,
            'top3_max_overlap': top3_max_overlap,
            'is_magnet_doc': is_magnet_doc,
            'should_expand': should_expand,
            'reason': reason
        }

    def retrieve_with_enhancement(self, query_text: str, faiss_top_k: int = 20, final_top_k: int = 5,
                                   use_expansion: bool = True) -> Dict:
        enhancement_info = self.query_enhancer.enhance_for_retrieval(query_text)
        original_results = self.retrieve_single_query(query_text, faiss_top_k, final_top_k)
        confidence_info = self._build_confidence_info(original_results, enhancement_info['search_keywords'])

        should_expand = (
            use_expansion
            and len(enhancement_info['expanded_queries']) > 1
            and confidence_info['should_expand']
        )

        all_results = list(original_results)
        seen_doc_ids = {result['doc_id'] for result in original_results}

        if should_expand:
            for query in enhancement_info['expanded_queries'][1:]:
                results = self.retrieve_single_query(query, faiss_top_k, final_top_k)
                for result in results:
                    if result['doc_id'] not in seen_doc_ids:
                        seen_doc_ids.add(result['doc_id'])
                        all_results.append(result)

        if should_expand and len(all_results) > final_top_k:
            texts = [r['text'] for r in all_results]
            scores = self.cross_encoder.predict([(query_text, text) for text in texts])

            for i, result in enumerate(all_results):
                result['final_score'] = float(scores[i])

            all_results.sort(key=lambda x: x['final_score'], reverse=True)
            all_results = all_results[:final_top_k]

            for i, result in enumerate(all_results, start=1):
                result['rank'] = i

        return {
            'original_query': query_text,
            'expanded_queries': enhancement_info['expanded_queries'],
            'key_terms': enhancement_info['key_terms'],
            'search_keywords': enhancement_info['search_keywords'],
            'confidence': confidence_info,
            'expansion_triggered': should_expand,
            'results': all_results
        }

    def batch_retrieve(self, queries: List[str], use_expansion: bool = True) -> List[Dict]:
        results = []
        for i, query in enumerate(queries, start=1):
            result = self.retrieve_with_enhancement(query, use_expansion=use_expansion)
            result['query_id'] = i
            results.append(result)
        return results


def test_enhanced_retriever():
    retriever = EnhancedRetrievalEvaluator()

    test_queries = [
        "倒车影像怎么使用？",
        "新车磨合期要注意什么？",
        "自适应巡航怎么开启？",
        "蓝牙怎么连接手机？",
    ]

    results = []
    for query in test_queries:
        result = retriever.retrieve_with_enhancement(query, use_expansion=True)
        results.append(result)

    output_path = BASE_DIR / 'enhanced_retrieval_test.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Results saved to {output_path.name}")


if __name__ == "__main__":
    test_enhanced_retriever()

