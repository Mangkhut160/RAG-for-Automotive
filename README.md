# RAG for Automotive

<p align="right">
  <a href="#english">English</a> | <a href="#chinese">中文</a>
</p>

<a id="english"></a>
<details open>
<summary><strong>English</strong></summary>

## Overview
An automotive domain question-answering system that combines multi-stage retrieval, multimodal understanding, knowledge graph enhancement, and agent-style orchestration.

## Highlights
- Targets car-ownership scenarios such as feature explanation, maintenance, troubleshooting, and manual lookup.
- Uses a 3-stage retrieval stack: FAISS candidate search -> RoBERTa bi-encoder reranking -> cross-encoder final ranking.
- Adds image understanding with BLIP so uploaded fault photos can contribute to retrieval context.
- Enhances retrieval with graph-style keyword expansion, synonym handling, and bad-document suppression.
- Documents Recall@10 improvement from 53.1% to 93.9%, while average latency drops from 6.72 s to 4.77 s after retrieval optimization.

## Repository Layout
- `Intelligent-Q-A-System-for-Automotive-Knowledge-master/app.py`: Flask entry point.
- `.../agent_module.py`: orchestration logic.
- `.../rag_module.py`: core retrieval pipeline.
- `.../enhanced_retriever.py`: retrieval optimization and hybrid strategies.
- `.../knowledge_graph.py`: graph-enhanced context enrichment.
- `.../multimodal_module.py`: image captioning support with BLIP.
- `.../evaluation_rag.py`: retrieval evaluation scripts.

## Getting Started
```bash
cd Intelligent-Q-A-System-for-Automotive-Knowledge-master
pip install -r requirements.txt
python download_models.py
python app.py
```

Model paths, chunking parameters, and retrieval settings are managed through `config.json`.

</details>

<a id="chinese"></a>
<details>
<summary><strong>中文</strong></summary>

## 项目简介
这是一个汽车领域问答系统，结合了多阶段检索、多模态理解、知识图谱增强和 Agent 风格的编排逻辑。

## 项目亮点
- 面向车主使用场景，如功能说明、保养维护、故障排查和手册检索。
- 使用三阶段检索栈：FAISS 候选召回 -> RoBERTa 双塔重排 -> Cross-Encoder 精排。
- 引入 BLIP 图像理解，使上传的故障图片也能参与检索上下文构建。
- 通过图谱式关键词扩展、同义词处理和坏文档抑制来提升检索质量。
- 检索优化后，Recall@10 从 53.1% 提升到 93.9%，平均延迟从 6.72 s 降到 4.77 s。

## 仓库结构
- `Intelligent-Q-A-System-for-Automotive-Knowledge-master/app.py`：Flask 入口。
- `.../agent_module.py`：编排逻辑核心。
- `.../rag_module.py`：核心检索管线。
- `.../enhanced_retriever.py`：检索优化与混合策略实现。
- `.../knowledge_graph.py`：图谱增强上下文模块。
- `.../multimodal_module.py`：基于 BLIP 的图像描述支持。
- `.../evaluation_rag.py`：检索评估脚本。

## 快速开始
```bash
cd Intelligent-Q-A-System-for-Automotive-Knowledge-master
pip install -r requirements.txt
python download_models.py
python app.py
```

模型路径、分块参数和检索配置统一通过 `config.json` 管理。

</details>