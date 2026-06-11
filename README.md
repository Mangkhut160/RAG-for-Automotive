# RAG-for-Automotive · 汽车知识智能问答系统

> 一个面向汽车领域（领克品牌）的多模态 RAG 智能问答系统，集 **RAG 检索 + 多模态视觉理解 + 知识图谱（KG）增强 + Agent 编排** 于一体。
> 项目代码基于 [ChatGLM3-6B](https://github.com/THUDM/ChatGLM) + [sentence-transformers](https://www.sbert.net/) + [FAISS](https://github.com/facebookresearch/faiss) 构建。

---

## 📌 项目简介

这是一个**面向汽车领域的垂直问答系统**，目标是为车主提供车辆使用、维护、功能、故障排查等方面的专业问答。系统具备以下工程化特性：

- 🚗 **领域门控**：自动拒绝非汽车问题，能防御常见 prompt-injection
- 🧠 **多通道记忆 + 对话历史**：mT5 对长对话做摘要，5 轮滑动窗口
- 🔍 **三阶段深度检索**：FAISS ANN → RoBERTa Bi-Encoder 重排 → Cross-Encoder 精排
- 🖼️ **多模态输入**：上传车辆故障照片，BLIP 自动生成描述并参与检索
- 🕸️ **知识图谱增强**：jieba + TF-IDF 提取关键词 → TinyBERT 排序 → 维基百科补充
- 🛡️ **"磁铁文档"防护**：识别并压制总是霸占 FAISS 头部的"垃圾高匹配"文档（见 `技术笔记_RAG检索优化.md`）

> 🎯 在 49 条评测 query 上，经过 BM25 混合检索 + 同义词扩展改造后，**Recall@10 从 53.1% 提升到 93.9%，平均延迟从 6.72s 降到 4.77s**。

---

## 🏗️ 系统架构

```
                       ┌────────────────────┐
   用户输入 (文字+图) ──▶  Agent.handle_query │
                       └─────────┬──────────┘
                                 │
        ┌────────────────────────┼────────────────────────────┐
        │                        │                            │
   ┌────▼─────┐         ┌────────▼────────┐           ┌───────▼──────┐
   │ 领域门控  │         │ 多模态图像理解  │           │  对话历史摘要  │
   │ (反注入)  │         │   (BLIP-large)  │           │  (mT5-small)  │
   └────┬─────┘         └────────┬────────┘           └───────┬──────┘
        │ 非汽车拒答              │ 图像描述                 │
        │ OK                     └─────────┬──────────────┘
        │                                 │
        │            ┌────────────────────▼──────────────────┐
        │            │       RAG 检索（RAGModule）            │
        │            │   FAISS top-K → RoBERTa → CrossEnc    │
        │            └────────────────────┬──────────────────┘
        │                                 │ top-N 文档
        │            ┌────────────────────▼──────────────────┐
        └───────────▶│   知识图谱增强（KnowledgeGraph）      │
                     │  jieba+TF-IDF → TinyBERT → Wiki      │
                     └────────────────────┬──────────────────┘
                                          │ 补充上下文
                                          ▼
                          ┌──────────────────────────┐
                          │   ChatGLM3-6B 生成答案     │
                          └──────────────┬───────────┘
                                         │
                                         ▼
                          ┌──────────────────────────┐
                          │  后处理 / 清洗 / 格式化    │
                          └──────────────────────────┘
```

详细的"为什么这么设计"可看仓库里的技术笔记：
- `RAG系统召回技术笔记.md` — 召回体系（多通道 vs 多阶段）
- `分块优化方案.md` — `SmartChunker` 5 种分块策略
- `技术笔记_RAG检索优化.md` — 从 53.1% → 93.9% 召回的踩坑与改造
- `面试技术文档.md` — 系统化的项目面试复盘

---

## 🧪 技术栈

| 模块 | 选型 |
|---|---|
| Web 后端 | **Flask** |
| 大模型 | **ChatGLM3-6B** (THUDM) |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` |
| Bi-Encoder 重排 | `FacebookAI/roberta-base` |
| Cross-Encoder 精排 | `cross-encoder/ms-marco-TinyBERT-L-2-v2` |
| 多模态图像描述 | `Salesforce/blip-image-captioning-large` |
| 知识图谱关键词 | `huawei-noah/TinyBERT_General_4L_312D` + jieba + TF-IDF |
| 对话摘要 | `google/mt5-small` |
| 意图识别（可选） | 自行训练的 BERT 二分类（`intent_model_output/`） |
| 向量索引 | FAISS `IndexFlatL2` |
| 检索评估 | 自研 `evaluation_rag.py`（MRR / Hits@K / NDCG@K / P@K / R@K） |
| 前端 | 原生 HTML/CSS/JS（`templates/` + `static/`） |

---

## 📁 目录结构

```
RAG-for-Automotive/
├── README.md                                          ← 本文件
├── Intelligent-Q-A-System-for-Automotive-Knowledge-master/
│   ├── app.py                                          # Flask 入口（路由 /send_message）
│   ├── agent_module.py                                 # Agent 编排核心（15.7KB）
│   ├── rag_module.py                                   # 三阶段 RAG（FAISS→RoBERTa→CrossEnc）
│   ├── enhanced_retriever.py                           # 升级版：BM25 混合 + 磁铁文档防护
│   ├── knowledge_graph.py                              # KG 增强（关键词 → 维基百科）
│   ├── multimodal_module.py                            # BLIP 图像描述
│   ├── query_enhancer.py                               # 同义词查询扩展
│   ├── smart_chunker.py                                # 5 种分块策略
│   ├── vectorize_and_index.py                          # 知识库构建 / FAISS 重建
│   ├── evaluation_rag.py                               # 检索质量评估
│   ├── latency_benchmark.py                            # 性能基准
│   ├── train_intent.py                                 # 意图分类器训练
│   ├── annotation_tool.py + templates/annotate.html    # 数据标注 UI
│   ├── auto_label_intent.py + analyze_bad_docs.py + …  # 数据 / 诊断工具
│   ├── config.json                                     # 全部模型路径 + 分块参数
│   ├── requirements.txt
│   ├── download_models.py                              # 一键下载主要模型
│   ├── readme.md                                       # 原中文说明（已存在，模块名有笔误）
│   ├── 技术笔记_RAG检索优化.md                          # 召回优化实战
│   ├── data/                                           # 知识库 + FAISS 索引
│   │   ├── data.pdf                                    # 14.9MB 汽车手册源文档
│   │   ├── index.faiss / vectors.npy / text_mapping.json
│   │   ├── questions.json                              # 49 条评估 query
│   │   ├── synonym_dictionary.json                     # 同义词扩展词典
│   │   ├── intent_train_data.json / auto_labeled_intent.json
│   │   └── image1.jpg                                  # 多模态样例
│   ├── all-MiniLM-L6-v2/                               # 嵌入模型（已下载）
│   ├── roberta/                                        # Bi-Encoder（已下载）
│   ├── ms-marco-TinyBERT-L-2-v2/                       # Cross-Encoder（已下载）
│   ├── tinybert/                                       # KG 关键词嵌入（已下载）
│   ├── bert/                                           # 中文 BERT 底座
│   ├── intent_model_output/                            # 训练好的意图分类器（5 个 checkpoint）
│   ├── model/model_weight/                             # ⚠️ ChatGLM3-6B（~12GB，已 gitignore）
│   ├── blip_file/                                      # ⚠️ BLIP（~1.5GB，已 gitignore）
│   ├── mt5_small/                                      # ⚠️ mT5（~1.2GB，已 gitignore）
│   ├── static/ + templates/                            # Web 前端
│   └── annotated_data.json + dominant_bad_docs.json    # 标注数据
├── RAG系统召回技术笔记.md                                # 召回体系笔记
├── 分块优化方案.md                                       # SmartChunker 方案
├── 基于多模态的RAG系统实践.md / .pdf                    # 多模态 RAG 文献综述
├── 汽车rag讲解稿.txt                                   # 直播课逐字稿
└── 面试技术文档.md                                      # 项目面试复盘
```

---

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- NVIDIA GPU（**建议 ≥ 16GB 显存**；ChatGLM3-6B + BLIP + mT5 全加载约需 14–18GB）
- 磁盘 ≥ 30GB（用于缓存模型权重）

### 2. 安装依赖

```bash
cd Intelligent-Q-A-System-for-Automotive-Knowledge-master
pip install -r requirements.txt
```

关键依赖：`transformers==4.40.0`、`faiss-cpu==1.8.0.post1`、`flask==2.2.5`、`torch==2.4.0`、`Wikipedia-API`、`jieba`、`sentence-transformers`。

### 3. 下载模型

仓库已包含小型模型（MiniLM、RoBERTa-base、Cross-Encoder、TinyBERT、BERT-base、中文 BERT 意图分类器）。

大型模型因体积已 **`.gitignore` 排除**，请运行：

```bash
python download_models.py
```

该脚本会下载 4 个主模型到对应目录（ChatGLM3-6B、RoBERTa-base、BLIP、mT5），约 **15GB**。

> 如果你已有这些模型本地缓存，可直接编辑 `config.json` 里的 `embedding_model_path` / `llm_path` 等路径指向已有位置。

### 4. 重建知识库（可选）

仓库已经预置 `data/index.faiss` 和 `vectors.npy`，可直接使用。如要重建：

```bash
python vectorize_and_index.py    # 重新从 data/data.pdf 切分 + 嵌入
```

### 5. 启动 Web 服务

```bash
python app.py
```

打开 `http://localhost:5000`，输入问题即可问答。也可上传汽车故障图，系统会用 BLIP 生成描述后参与检索。

### 6. 运行评估

```bash
python evaluation_rag.py        # 在 data/questions.json 上跑 MRR / Hits@K / NDCG@K
python latency_benchmark.py     # 测 P50 / P95 延迟
python compare_retrieval.py     # 对比"原 RAGModule" vs "EnhancedRetrievalEvaluator"
```

---

## ⚙️ 配置说明（`config.json`）

```json
{
  "embedding_model_path": "./all-MiniLM-L6-v2",
  "roberta-base_path": "./roberta",
  "cross-encoder_path": "./ms-marco-TinyBERT-L-2-v2",
  "blip_model_path": "./blip_file",
  "llm_path": "./model/model_weight",
  "summary_model_path": "./mt5_small",
  "tiny_bert_model_path": "./tinybert",
  "intent_model_path": "./bert",
  "rag_data_path": "./data/data.pdf",
  "chunk_size": 300,
  "chunk_overlap": 50,
  "min_chunk_size": 50,
  "chunk_strategy": "auto"          // paragraph / sentence / recursive / semantic / auto
}
```

---

## 🔬 检索优化亮点

### 1. 磁铁文档（Magnet Document）问题
在对 49 条 query 评估时发现，4 个文档（ID `{0, 27, 378, 415}`）在 FAISS top-K 中**反复霸榜**。`enhanced_retriever.py` 引入：

- **BM25 混合检索**：与 FAISS 各自取 top-K，取并集后去重
- **BM25 top-3 锁定**：把 BM25 最强的 3 个文档**强制**进入最终候选，绕开 FAISS 偏差
- **置信度触发式查询扩展**：仅当 top-1 分数 < 阈值或出现"磁铁文档但无关键词命中"时才启用

效果：
| 指标 | 改造前 | 改造后 |
|---|---|---|
| Recall@10 | 53.1% (26/49) | **93.9% (46/49)** |
| 平均延迟 | 6.72s | **4.77s** (-29%) |

### 2. SmartChunker
详见 `分块优化方案.md`。支持 5 种策略（paragraph / sentence / recursive / semantic / auto），`auto` 模式会根据文档结构自动选择。

---

## 🧰 工程实践要点

- **Agent 编排**（`agent_module.py`）：输入 → 领域门控 → 多模态处理 → RAG → KG 增强 → LLM 生成 → 后处理，全链路单文件可见
- **对话历史**：mT5 自动压缩 5 轮历史，超长时滚动摘要
- **后处理**：去除 LLM 输出中的 `<|...|>` 标记、修复截断等

---

## 📚 项目笔记 & 学习资料

仓库内 6 份笔记 / 文档构成完整学习路径：

| 文件 | 主题 | 推荐顺序 |
|---|---|---|
| `基于多模态的RAG系统实践.md` | 多模态 RAG 综述 | 1️⃣ 入门 |
| `RAG系统召回技术笔记.md` | 召回体系（多通道 vs 多阶段） | 2️⃣ 架构 |
| `分块优化方案.md` | SmartChunker 设计 | 3️⃣ 工程 |
| `技术笔记_RAG检索优化.md` | 53.1% → 93.9% 召回实战 | 4️⃣ 进阶 |
| `汽车rag讲解稿.txt` | 直播课逐字稿（带 ASR 噪声） | 5️⃣ 复盘 |
| `面试技术文档.md` | 项目面试 Q&A 复盘 | 6️⃣ 求职 |

---

## 🛠️ 已知问题 & 后续可改进

- 原 `readme.md` 内 `multimodal_module.py` 和 `rag_module.py` 模块说明顺序对调了，本 README 已修正
- `download_models.py` 只覆盖 4 个大模型；MiniLM、Cross-Encoder、TinyBERT、BERT 需自行下载到对应目录
- `data/image1.jpg` 体积较大，可按需选择 `.gitignore`
- Elasticsearch 出现在 `config.json` 里但实际被注释，**没有用**

---

## 🙏 致谢

- [THUDM/ChatGLM3](https://github.com/THUDM/ChatGLM) — 主语言模型
- [sentence-transformers](https://www.sbert.net/) — Embedding
- [FAISS](https://github.com/facebookresearch/faiss) — 向量检索
- [Salesforce/BLIP](https://github.com/salesforce/BLIP) — 图像描述
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — 模型加载

---

## 📜 License

仅用于学习与研究。
