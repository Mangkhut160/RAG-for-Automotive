# RAG for Automotive

An automotive domain question-answering system that combines multi-stage retrieval, multimodal understanding, knowledge graph enhancement, and agent-style orchestration.

## Highlights
- Targets car-ownership scenarios such as feature explanation, maintenance, troubleshooting, and manual lookup
- Uses a 3-stage retrieval stack: FAISS candidate search -> RoBERTa bi-encoder reranking -> cross-encoder final ranking
- Adds image understanding with BLIP so uploaded fault photos can contribute to retrieval context
- Enhances retrieval with knowledge-graph style keyword expansion, synonym handling, and bad-document suppression
- Documented improvement from Recall@10 53.1% to 93.9%, while average latency drops from 6.72 s to 4.77 s after retrieval optimization

## System Design
The implementation code lives under `Intelligent-Q-A-System-for-Automotive-Knowledge-master/`. The root README is organized as a concise showcase page for hiring, portfolio review, and technical interviews.

Main stages:
1. Gate non-automotive or adversarial queries
2. Summarize conversation history when sessions become long
3. Retrieve relevant knowledge through the multi-stage RAG pipeline
4. Enrich context with graph-inspired keyword expansion and multimodal cues
5. Generate the final answer with ChatGLM3-6B

## Repository Layout
- `Intelligent-Q-A-System-for-Automotive-Knowledge-master/app.py`: Flask entry point
- `.../agent_module.py`: orchestration logic
- `.../rag_module.py`: core retrieval pipeline
- `.../enhanced_retriever.py`: retrieval optimization and hybrid strategies
- `.../knowledge_graph.py`: graph-enhanced context enrichment
- `.../multimodal_module.py`: image captioning support with BLIP
- `.../evaluation_rag.py`: retrieval evaluation scripts

## Getting Started
```bash
cd Intelligent-Q-A-System-for-Automotive-Knowledge-master
pip install -r requirements.txt
python download_models.py
python app.py
```

Model paths, chunking parameters, and retrieval settings are managed through `config.json`.