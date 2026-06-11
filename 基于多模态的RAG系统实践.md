# 基于多模态的RAG系统实践

## RAG系统知识

- 综述论文地址：https://arxiv.org/pdf/2405.06211
- RAG（Retrieval Augmented Generation）为生成式模型提供了与外部世界互动的一个很有前景的解决方案。
- 主要作用类似搜索引擎：找到与用户提问最相关的知识或对话历史，并结合原始提问（查询）构造信息丰富的 Prompt，指导模型生成更准确输出。
- 本质上应用了 In-Context Learning 的原理。

## 背景介绍

- RAG（检索增强生成）= 检索技术 + LLM（大语言模型）提示。
- 知识局限性：模型知识主要来自训练数据，对实时、非公开、离线数据通常无法直接获取。
- 幻觉问题：模型输出基于概率计算，可能在不具备相关知识时“看似合理但错误”。

## RAG流程模块（提取文本）

原文提到整体技术流程，并给出模块细节（表格）：

- `1-4` 知识库建设：将知识整理成 `kg`、`kv` 等底层数据形式。
- `4-7` 向量库建设：如 `ada002`、`chinese-rocom`、`bge`、`m3e`，构建向量索引。
- `8-10` 意图识别：如 Prompt Engineer、BERT、自研 LLM，对流量分类识别。
- `11` 相关过滤：向量化、`simcse` 算法，对内容进行截断。
- `12-13` 知识库排序过滤：用于大模型输入前筛选。
- `13-15` 内容生成：如 `gpt`、`qwen`、`glm`，生成结果内容。

## 小试牛刀 - 小RAG系统（提取文本）

- Ollama 安装命令：

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

- 检查服务状态：

```bash
systemctl status ollama
```

- 文中还提到：
  - `setuptools==80.9.0`
  - 基于 RAG 的文档总结分析系统
  - `requirements.txt`
  - `new_code.py`
  - 基于 RAG-KG 的医疗问答系统
  - 知识图谱相关链接：https://we-yun.com/doc/neo4j/
  - Neo4j 安装参考：https://cloud.tencent.com/developer/article/2149394

## 基于RAG的多模态汽车知识问答系统（提取文本）

- 提到 PDF 处理代码示例：

```python
def pdf_to_text(pdf_path):
    texts = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text and text.strip():
                    texts.append(text.strip())
        print(f"成功读取 PDF (pdfplumber): {pdf_path}, 共 {len(texts)} 页")
        return " ".join(texts)
    except Exception as e:
        print(f"读取 PDF 失败：{e}")
        return []
```

## 备注

- 该 Markdown 为从 PDF 自动提取后的整理版，个别原文排版（页码、表格、列表序号）可能有轻微错位。
