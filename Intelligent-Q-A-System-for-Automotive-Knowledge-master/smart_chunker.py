# -*- coding: utf-8 -*-
"""
智能文本分块模块 SmartChunker
支持多种分块策略，保持语义完整性
"""

import re
import json
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class ChunkStats:
    """分块统计信息"""
    total_chunks: int
    avg_length: float
    min_length: int
    max_length: int
    strategy_used: str


class SmartChunker:
    """智能文本分块器

    支持的分块策略:
    - paragraph: 按段落切分，保持段落完整性
    - sentence: 按句子切分，粒度精细
    - recursive: 递归切分，灵活适应多种文档
    - semantic: 语义分块（需要embedding模型）
    - auto: 自动选择最佳策略
    """

    def __init__(self,
                 chunk_size: int = 300,
                 chunk_overlap: int = 50,
                 min_chunk_size: int = 50,
                 strategy: str = "auto"):
        """
        初始化分块器

        Args:
            chunk_size: 目标分块大小（字符数）
            chunk_overlap: 分块重叠大小
            min_chunk_size: 最小分块大小
            strategy: 分块策略 (paragraph/sentence/recursive/semantic/auto)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.strategy = strategy
        self._last_stats = None

    def chunk(self, text: str) -> List[str]:
        """
        主入口：对文本进行分块

        Args:
            text: 待分块的文本

        Returns:
            分块后的文本列表
        """
        if not text or not text.strip():
            return []

        # 1. 预处理
        text = self._preprocess(text)

        # 2. 选择策略
        strategy = self._select_strategy(text) if self.strategy == "auto" else self.strategy

        # 3. 执行分块
        if strategy == "paragraph":
            chunks = self._chunk_by_paragraph(text)
        elif strategy == "sentence":
            chunks = self._chunk_by_sentence(text)
        elif strategy == "semantic":
            chunks = self._chunk_by_semantic(text)
        else:  # recursive (default)
            chunks = self._chunk_recursive(text)

        # 4. 后处理：添加重叠
        chunks = self._add_overlap(chunks)

        # 5. 后处理：过滤和合并
        chunks = self._postprocess(chunks)

        # 记录统计信息
        self._last_stats = ChunkStats(
            total_chunks=len(chunks),
            avg_length=sum(len(c) for c in chunks) / len(chunks) if chunks else 0,
            min_length=min(len(c) for c in chunks) if chunks else 0,
            max_length=max(len(c) for c in chunks) if chunks else 0,
            strategy_used=strategy
        )

        return chunks

    def get_stats(self) -> Optional[ChunkStats]:
        """获取最近一次分块的统计信息"""
        return self._last_stats

    def _preprocess(self, text: str) -> str:
        """预处理文本"""
        # 统一换行符
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # 移除PDF目录中的点号引导符（如 ".............."）
        text = re.sub(r'\.{2,}', '', text)

        # 移除行首的数字和空格组合（页码）
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)

        # 移除连续的点号和空格组合
        text = re.sub(r'[\.\s]+\n', '\n', text)

        # 移除多余的空格和制表符
        text = re.sub(r'[ \t]+', ' ', text)

        # 移除多余的空行（保留段落分隔）
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 清理行首行尾空格
        lines = text.split('\n')
        lines = [line.strip() for line in lines]
        text = '\n'.join(lines)

        return text.strip()

    def _select_strategy(self, text: str) -> str:
        """
        分析文本特征，自动选择最佳策略

        选择逻辑:
        - 段落数 >= 3: 使用段落切分
        - 句子数 >= 10: 使用句子切分
        - 否则: 使用递归切分
        """
        paragraph_count = text.count('\n\n')
        sentence_count = self._count_sentences(text)

        if paragraph_count >= 3:
            return "paragraph"
        elif sentence_count >= 10:
            return "sentence"
        else:
            return "recursive"

    def _count_sentences(self, text: str) -> int:
        """统计句子数量（中英文）"""
        # 中英文句子结束符
        pattern = r'[。！？.!?]+'
        sentences = re.split(pattern, text)
        return len([s for s in sentences if s.strip()])

    def _chunk_by_paragraph(self, text: str) -> List[str]:
        """
        按段落切分

        优先保持段落完整性，相邻小段落合并
        """
        paragraphs = re.split(r'\n\n+', text)

        chunks = []
        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 如果当前段落本身就超过chunk_size，需要进一步切分
            if len(para) > self.chunk_size:
                # 先保存当前积累的内容
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                # 对超长段落使用句子切分
                sub_chunks = self._chunk_by_sentence(para)
                chunks.extend(sub_chunks)
            elif len(current_chunk) + len(para) + 2 <= self.chunk_size:
                # 可以合并到当前块
                current_chunk += "\n\n" + para if current_chunk else para
            else:
                # 当前块已满，保存并开始新块
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = para

        # 处理最后一个块
        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _chunk_by_sentence(self, text: str) -> List[str]:
        """
        按句子切分

        使用正则识别中英文句子边界
        """
        # 中英文句子结束符
        sentence_endings = r'([。！？.!?]+[\s]*)'

        # 分割句子，保留分隔符
        parts = re.split(sentence_endings, text)

        # 重新组合句子（内容+结束符）
        sentences = []
        for i in range(0, len(parts) - 1, 2):
            sentence = parts[i] + (parts[i + 1] if i + 1 < len(parts) else '')
            sentence = sentence.strip()
            if sentence:
                sentences.append(sentence)

        # 处理最后可能剩余的部分
        if len(parts) % 2 == 1 and parts[-1].strip():
            sentences.append(parts[-1].strip())

        # 合并句子到chunk_size限制内
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.chunk_size:
                current_chunk += sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _chunk_recursive(self, text: str, separators: List[str] = None) -> List[str]:
        """
        递归切分

        按优先级尝试不同的分隔符：段落 > 换行 > 句号 > 逗号 > 空格
        """
        if separators is None:
            separators = ['\n\n', '\n', '。', '！', '？', '.', '!', '?', '，', ',', ' ', '']

        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # 尝试使用当前分隔符
        for i, separator in enumerate(separators):
            if separator == '':
                # 最后手段：强制按字符切分
                return [text[j:j+self.chunk_size] for j in range(0, len(text), self.chunk_size)]

            if separator in text:
                parts = text.split(separator)
                chunks = []
                current_chunk = ""

                for part in parts:
                    if not part:
                        continue

                    # 重新添加分隔符（除了最后一个空部分）
                    part_with_sep = part + separator if part != parts[-1] else part

                    if len(current_chunk) + len(part_with_sep) <= self.chunk_size:
                        current_chunk += part_with_sep
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())

                        if len(part_with_sep) > self.chunk_size:
                            # 单个部分仍然太长，递归使用下一级分隔符
                            sub_chunks = self._chunk_recursive(part_with_sep, separators[i+1:])
                            chunks.extend(sub_chunks)
                        else:
                            current_chunk = part_with_sep

                if current_chunk:
                    chunks.append(current_chunk.strip())

                # 过滤太短的块
                chunks = [c for c in chunks if len(c) >= self.min_chunk_size or len(c) == len(text)]

                if chunks:
                    return chunks

        return [text]

    def _chunk_by_semantic(self, text: str) -> List[str]:
        """
        语义分块

        基于句子embedding相似度进行分块
        注意：此方法需要额外的embedding计算，开销较大
        """
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            import numpy as np

            # 加载配置
            with open('config.json', encoding='utf-8') as f:
                config = json.load(f)

            tokenizer = AutoTokenizer.from_pretrained(config['embedding_model_path'])
            model = AutoModel.from_pretrained(config['embedding_model_path'])

            # 先按句子切分
            sentences = self._split_into_sentences(text)

            if not sentences:
                return []

            # 计算每个句子的embedding
            def get_embedding(sentence):
                inputs = tokenizer(sentence, return_tensors='pt', padding=True, truncation=True)
                with torch.no_grad():
                    outputs = model(**inputs)
                return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

            embeddings = [get_embedding(s) for s in sentences]

            # 计算相邻句子的相似度
            def cosine_similarity(a, b):
                return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

            # 基于相似度进行分块
            chunks = []
            current_chunk = sentences[0]
            current_length = len(sentences[0])

            for i in range(1, len(sentences)):
                similarity = cosine_similarity(embeddings[i-1], embeddings[i])

                # 如果相似度高且长度允许，合并到当前块
                if similarity > 0.5 and current_length + len(sentences[i]) <= self.chunk_size:
                    current_chunk += sentences[i]
                    current_length += len(sentences[i])
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = sentences[i]
                    current_length = len(sentences[i])

            if current_chunk:
                chunks.append(current_chunk.strip())

            return chunks

        except Exception as e:
            print(f"语义分块失败，回退到递归分块: {e}")
            return self._chunk_recursive(text)

    def _split_into_sentences(self, text: str) -> List[str]:
        """将文本分割成句子列表"""
        sentence_endings = r'([。！？.!?]+[\s]*)'
        parts = re.split(sentence_endings, text)

        sentences = []
        for i in range(0, len(parts) - 1, 2):
            sentence = parts[i] + (parts[i + 1] if i + 1 < len(parts) else '')
            sentence = sentence.strip()
            if sentence:
                sentences.append(sentence)

        if len(parts) % 2 == 1 and parts[-1].strip():
            sentences.append(parts[-1].strip())

        return sentences

    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """
        添加重叠区域

        从每个块的末尾取一部分内容添加到下一个块的开头
        """
        if self.chunk_overlap <= 0 or len(chunks) <= 1:
            return chunks

        overlapped = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
            else:
                # 从上一个块末尾取重叠内容
                prev_chunk = chunks[i - 1]
                overlap_text = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) > self.chunk_overlap else prev_chunk
                overlapped.append(overlap_text + chunk)

        return overlapped

    def _postprocess(self, chunks: List[str]) -> List[str]:
        """
        后处理：过滤和合并
        """
        # 过滤空块
        chunks = [c for c in chunks if c.strip()]

        # 合并过小的块
        merged = []
        for chunk in chunks:
            if merged and len(merged[-1]) + len(chunk) < self.min_chunk_size:
                merged[-1] = merged[-1] + " " + chunk
            else:
                merged.append(chunk)

        return merged


def test_chunker():
    """测试分块器"""
    print("=" * 60)
    print("SmartChunker 测试")
    print("=" * 60)

    # 测试文本
    test_text = """
领克03是一款高端轿车，具有出色的动力性能和操控体验。

车辆配置包括：
1. 2.0T涡轮增压发动机
2. 7速双离合变速箱
3. 四轮独立悬挂系统

安全配置方面，领克03配备了全方位的安全气囊系统，包括前排双安全气囊、侧气囊和侧气帘。这些配置可以有效保护驾驶员和乘客的安全。

驾驶辅助系统也是领克03的一大亮点。它配备了ACC自适应巡航系统、车道保持辅助系统、自动紧急制动系统等先进功能。
"""

    strategies = ['paragraph', 'sentence', 'recursive', 'auto']

    for strategy in strategies:
        print(f"\n--- 策略: {strategy} ---")
        chunker = SmartChunker(chunk_size=150, chunk_overlap=20, strategy=strategy)
        chunks = chunker.chunk(test_text)
        stats = chunker.get_stats()

        print(f"分块数量: {stats.total_chunks}")
        print(f"平均长度: {stats.avg_length:.1f}")
        print(f"最小长度: {stats.min_length}")
        print(f"最大长度: {stats.max_length}")
        print(f"使用策略: {stats.strategy_used}")

        print("\n分块内容预览:")
        for i, chunk in enumerate(chunks[:3]):
            print(f"  块{i+1}: {chunk[:60]}...")


if __name__ == "__main__":
    test_chunker()
