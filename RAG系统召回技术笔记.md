# RAG 系统召回技术笔记

> 基于"基于多模态的RAG系统实践"项目及 FAISS 原理深度探讨

---

## 一、项目整体架构

### 1.1 多通路召回（Agent 层）

Agent 模块调度 **4 条独立检索通路**，最终结果融合后送入 LLM：

| 通路 | 模块 | 数据来源 | 状态 |
|------|------|----------|------|
| 通路 1 | RAGModule | 本地 FAISS 向量库（汽车知识 PDF） | ✅ 启用 |
| 通路 2 | Elasticsearch | 外部 ES 索引 | ❌ 代码预留，已注释 |
| 通路 3 | KnowledgeGraph | 维基百科 | ✅ 启用 |
| 通路 4 | MultimodalModule | 用户上传图片（BLIP 描述） | ✅ 图片输入时启用 |

```python
# agent_module.py handle_query 核心逻辑
rag_results_texts = self.rag_module.query(user_input)       # 通路1
enriched_context = self.knowledge_graph.enrich(context)        # 通路3
# 融合所有通路结果 → prompt → LLM
```

### 1.2 RAG 模块三阶段召回（单通路深度优化）

RAGModule 内部实现 **3 级深度召回链**，属于"多阶段召回"而非"多通路"：

```
查询文本
   │
   ▼ [阶段1] Bi-Encoder 召回（FAISS）
   用 all-MiniLM-L6-v2 生成向量 → ANN 搜索 top_k
   │
   ▼ [阶段2] Bi-Encoder 重排（RoBERTa）
   用 roberta-base 对候选文本再次计算余弦相似度，筛选 top 5
   │
   ▼ [阶段3] Cross-Encoder 精排
   用 ms-marco-TinyBERT-L-2-v2 逐对打分，最终输出排序结果
```

---

## 二、三阶段召回的原理与设计动机

### 2.1 为什么需要三个阶段？

**核心目的：在"召回速度"和"召回精度"之间做权衡。**

| 阶段 | 技术 | 计算量 | 精度 | 每条耗时（估算） |
|------|------|--------|------|-----------------|
| 阶段1 | FAISS ANN 搜索 | 最低 | ⭐⭐ | ~1ms |
| 阶段2 | RoBERTa Bi-Encoder | 中 | ⭐⭐⭐ | ~50ms |
| 阶段3 | TinyBERT Cross-Encoder | 高 | ⭐⭐⭐⭐⭐ | ~200ms |

**如果直接跳到阶段3全量检索**：
- 100 万条 × 200ms = **55 小时** ❌
- 三阶段后：10ms + 50ms + 200ms = **260ms** ✅

**本质**：用前两层快速过滤缩小搜索空间，把昂贵的精排留给最后少数候选。

### 2.2 阶段1：FAISS 初步召回

**做了什么：**
- 用 `all-MiniLM-L6-v2` 把 query 编码成向量
- 在 FAISS 索引里做 ANN（近似最近邻）搜索，召回 top_k（通常 50~100）个候选

**FAISS 的快 = 算法优化 + 工程优化的组合拳**：

| 优化手段 | 原理 | 加速效果 |
|----------|------|----------|
| SIMD 指令 | 一次处理 8~16 个维度的运算 | ~8~16 倍 |
| 多线程并行 | 自动使用所有 CPU 核心 | ~8 倍（8核） |
| 内存连续布局 | 地址连续，CPU 预取命中率高 | 减少内存访问等待 |
| IVF 聚类 | 先找最近簇，只在簇内搜索 | 10~100 倍 |
| PQ 压缩 | 向量压缩成编码，减少内存访问 | 极端大规模场景 |

### 2.3 阶段2：RoBERTa Bi-Encoder 重排

**Bi-Encoder 模式**：

```
query向量 ──────┐
                ├──→ 余弦相似度（无交互）
doc向量 ────────┘
```

- query 和 doc **分别独立编码**，推理快，可批量处理
- 不足：编码时 query 和 doc 没有交互，无法捕捉"这个细节词是否关键"

### 2.4 阶段3：Cross-Encoder 精排

**Cross-Encoder 模式**：

```
[CLS] query [SEP] doc [SEP]
         ↓
  self-attention（query 和 doc 互相看）
         ↓
       分数
```

- query 和 doc 在注意力层**直接交互**
- 能捕捉"2024款"和"520km"之间的对应关系
- 精度最高，但无法批量，必须逐对计算

**举例**：
- Query："特斯拉 Model 3 **2024款**的续航里程"
- Doc A："特斯拉 Model 3 是一款电动车，续航表现优秀"
- Doc B："Model 3 各年份续航：2022款 448km，2023款 482km，**2024款 520km**"

Bi-Encoder 可能给 A、B 相近分数。Cross-Encoder 因为 attention 层能看到 "2024款"→"520km" 的对应关系，会给 B 打明显更高分。

---

## 三、FAISS 索引结构详解

### 3.1 核心索引类型

#### IndexFlatL2（暴力索引）

```python
index = faiss.IndexFlatL2(dimension)  # L2 距离暴力搜索
index.add(vectors)
index.search(query_vector, top_k)
```

- 不做任何优化，遍历全量数据
- FAISS 用 SIMD + 多核，比纯 Python 快 10~100 倍
- 精度 100%，适合小数据集（几万条）

#### IndexIVFFlat（倒排索引，最常用）

**核心思想**：把搜索范围从"全量"缩小到"局部"。

```
建索引时（离线）：
  100万条向量 → K-Means 聚类 → N 个簇 + 每个簇的中心点

搜索时：
  query → 计算到所有中心点的距离 → 选最近的 1~n 个簇 → 只在选中簇内精确搜索
```

| 参数 | 作用 |
|------|------|
| `n_clusters` | 建索引时分多少个簇（如 1024） |
| `nprobe` | 搜索时看多少个最近簇（越大越准越慢） |

### 3.2 IVF 的误差：为什么只看中心点不保证100%准确？

**K-Means 聚类的中心点是簇内所有向量的算术平均（不是中位数）**：

```
centroid = (v1 + v2 + v3 + ... + vn) / n
```

这是因为算术平均恰好是"最小化欧氏距离平方和"这个目标函数的最优解析解。

**近似召回误差示例**（二维几何）：

```
           c2中心(5,0)    ●a(5.1, 0.05)
                        ●Q(3, 0.1)
  ────────────────────────────────── x
  c1中心(0,0)
         ●b(1.0, 0.1)
```

- Q 距离 c2 中心更近（2.0）
- 但 c1 簇内点 b 距离 Q（2.0）反而比 c2 簇内点 a 距离 Q（2.1）更近
- **只搜 c2 就会漏掉真正的最近邻 b**

这是 IVF 的固有问题，`nprobe` 越大误差越小。

---

## 四、三阶段 vs 三通路对比

| 层次 | 类型 | 说明 |
|------|------|------|
| Agent 层 | ✅ 多通路 | 4 条独立数据源并行检索（向量库 + 维基百科 + 图片 + ES） |
| RAG 模块层 | ⚠️ 多阶段 | 单向量库内 FAISS → Bi-Encoder → Cross-Encoder 三级精筛 |

---

## 五、配置与模型清单

| 模型/组件 | 用途 | 型号 |
|-----------|------|------|
| Embedding | 文档向量化 | sentence-transformers/all-MiniLM-L6-v2 |
| Bi-Encoder | 高级召回 | FacebookAI/roberta-base |
| Cross-Encoder | 精排 | cross-encoder/ms-marco-TinyBERT-L-2-v2 |
| LLM | 生成回答 | THUDM/chatglm3-6b |
| 多模态图片描述 | BLIP | Salesforce/blip-image-captioning-large |
| 知识图谱嵌入 | BERT | huawei-noah/TinyBERT_General_4L_312D |
| 摘要生成 | MT5 | MT5 |
| 向量数据库 | FAISS | IndexFlatL2 / IndexIVFFlat |
| 搜索引擎 | Elasticsearch | 外部服务（代码预留未启用） |
| 外部知识 | Wikipedia API | 在线搜索 |

---

## 六、思考与延伸

### Q1：Bi-Encoder 和 Cross-Encoder 的核心区别？

- **Bi-Encoder**：query 和 doc 独立编码 → 算相似度。速度快，可批量，但无交互。
- **Cross-Encoder**：query 和 doc 拼接后一起 attention。速度慢，逐对计算，但精度最高。

### Q2：为什么 K-Means 用算术平均而不是中位数？

算术平均是"最小化欧氏距离平方和"的最优解析解，可以直接公式推导（求导=0）。中位数无法解析求解，且 K-Means 的迭代重分配步骤天然适配算术平均。

### Q3：IVF 的 nprobe 怎么选？

- `nprobe = 1`：速度快，可能漏召回（~5%）
- `nprobe = 集群数`（全覆盖）：等同于 Flat，精度 100%，但失去 IVF 加速意义
- 实践中常通过实验选择在**召回率**和**速度**之间的平衡点，通常 nprobe = 4~16

### Q4：这个项目是否算"真正的多通路召回"？

- **Agent 层（多数据源并行）**：✅ 是多通路
- **RAG 模块层（单向量库多阶段）**：❌ 是多阶段，不是多通路
- ES 通路已在代码中预留但被注释，如需启用可取消注释并配置 ES 服务

---

*整理时间：2026-04-15*
*整理依据：基于多模态的RAG系统实践.pdf + 项目源码（rag_module.py / agent_module.py / knowledge_graph.py / vectorize_and_index.py）*
