# Milvus RAG QA · 中文混合检索问答系统

> 一个面向工程实践的中文 RAG 问答系统：**稠密向量 + BM25 双路索引**、**RRF 排名融合**、**CrossEncoder 重排**、**基于内容哈希的增量索引**。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Milvus](https://img.shields.io/badge/Milvus-2.5-00A1EA)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 为什么做这个项目

绝大多数 RAG Demo 只演示「切分 → 向量化 → 检索 → 生成」，一旦换成真实文档就会暴露三个问题：

1. **语义检索抓不住专有名词**：产品型号、错误码、版本号这类精确匹配，稠密向量几乎无能为力。
2. **每次改文档都要全量重建索引**：文档一多，重建成本高到不可接受。
3. **召回结果排序粗糙**：只按向量相似度排序，语义相近但答非所问的片段常常排在前面。

这个项目针对这三点做了工程化处理，而不是停在「能跑通」的层面。

---

## 核心特性

| 特性 | 说明 |
|---|---|
| **双路索引** | 稠密向量（`bge-small-zh-v1.5`，512 维，COSINE）+ BM25 稀疏向量，同一 collection 内共存 |
| **混合召回** | `WeightedRanker(0.7, 0.3)` 融合两路结果，兼顾语义与精确匹配 |
| **RRF 融合** | 对混合召回与关键词召回做 Reciprocal Rank Fusion，对分数量纲不敏感 |
| **CrossEncoder 重排** | `bge-reranker-base` 对候选精排；模型缺失时自动降级为规则打分 |
| **增量索引** | `manifest.json` + SHA256 内容哈希，只处理新增 / 更新 / 删除的文档 |
| **Schema 自愈** | 字段或向量维度变化时自动重建 collection，无需手动清库 |
| **事实型直连** | 实体 + 属性精确匹配路径，规避语义漂移，适合「发布日期是什么」这类问题 |
| **答案溯源** | 上下文按 `[来源: 文件名 \| 版本: n]` 标注，答案强制带引用 |
| **可评测** | 内置 `dense / hybrid / full` 三策略对比脚本，输出 Recall@K 与 MRR |

---

## 架构

```mermaid
flowchart TD
    A[原始文档 .txt / .md] --> B[目录加载 + 递归切分]
    B --> C[内容哈希 & manifest 比对]
    C -->|新增 / 更新| D[Milvus Collection]
    C -->|删除| E[按 doc_id 删除 chunk]

    D --> F1[稠密索引 COSINE]
    D --> F2[BM25 稀疏索引]

    Q[用户问题] --> G[实体归一化 + 属性抽取]
    G --> H[查询改写]
    H --> F1
    H --> F2

    F1 --> I[WeightedRanker 混合召回]
    F2 --> I
    I --> J[RRF 融合 + 关键词补充]
    J --> K[CrossEncoder 重排]
    K --> L[上下文压缩 + 来源标注]
    L --> M[DeepSeek 生成答案]
    M --> N[带引用的回答]
```

### 数据流

```
文档 → manifest 比对 → 增量写入 → 双路索引
问题 → 查询理解 → 混合召回 → RRF → 重排 → 上下文 → LLM → 带引用的答案
```

---

## 快速开始

> **前置条件**：索引只处理 `DATA_DIR`（默认 `data/sample/`）下的 `.txt` 与 `.md` 文件。
> 仓库自带 3 篇示例文档，克隆后可直接跑通；换成自己的语料时，请先把文档放进该目录。
> 目录为空时索引会建成空表，之后所有提问都会返回「未找到相关信息」。

### 1. 启动 Milvus

```bash
docker compose up -d
```

等待 `milvus` 容器健康（首次约 60~90 秒）。默认端口 `19530`。

### 2. 安装依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e .
```

首次运行会自动下载 `bge-small-zh-v1.5`（约 95 MB）与 `bge-reranker-base`（约 1.1 GB）。

### 3. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入 `DEEPSEEK_API_KEY`。

### 4. 构建索引

```bash
python scripts/build_index.py
```

输出形如 `完成：新增 3 / 更新 0 / 删除 0 / 总计 3`。若 `总计` 为 0，说明 `DATA_DIR` 下没有可索引的文档，请回看上方前置条件。

### 5. 提问

```bash
# 单次提问
python -m rag_qa.cli ask "星河笔记的发布日期是什么时候？"

# 交互式对话
python -m rag_qa.cli chat

# 安装后也可直接用命令
rag-qa ask "RRF 的 k 值通常取多少？"
```

### 6. 可选：Web 界面

```bash
pip install -e ".[ui]"
streamlit run app/streamlit_app.py
```

---

## 配置项

全部支持通过环境变量覆盖，详见 `.env.example`。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | 必填，DeepSeek API Key |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 生成模型 |
| `MILVUS_URI` | `http://localhost:19530` | Milvus 地址 |
| `MILVUS_COLLECTION_NAME` | `rag_documents` | collection 名 |
| `DATA_DIR` | `./data/sample` | 文档目录 |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 稠密向量模型 |
| `EMBEDDING_DIMENSION` | `512` | 向量维度，需与模型一致 |
| `CROSS_ENCODER_MODEL` | `BAAI/bge-reranker-base` | 重排模型 |
| `ENABLE_RERANKER` | `true` | 关闭后降级为规则打分 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `200` / `40` | 切分参数 |
| `RETRIEVE_K` | `8` | 每路召回数量 |
| `RERANK_TOP_K` | `4` | 最终保留数量 |
| `CONTEXT_MAX_CHARS` | `1800` | 上下文长度上限 |
| `DENSE_WEIGHT` / `SPARSE_WEIGHT` | `0.7` / `0.3` | 混合召回权重 |
| `RRF_K` | `60` | RRF 平滑常数 |

---

## 检索流程详解

### 1. 查询理解

先用规则抽出实体与属性，例如：

```
输入：星河笔记的发布日期是什么时候？
实体：星河笔记
属性：发布日期
检索查询：星河笔记 发布日期
```

这一步能显著提升专有名词的召回质量。若配置了 LLM，还会在此基础上做一次查询改写。

### 2. 混合召回

```python
dense_req  = AnnSearchRequest(..., anns_field="vector",        metric_type="COSINE", limit=8)
sparse_req = AnnSearchRequest(..., anns_field="sparse_vector", metric_type="BM25",   limit=8)
client.hybrid_search(reqs=[dense_req, sparse_req], ranker=WeightedRanker(0.7, 0.3), ...)
```

BM25 稀疏向量由 Milvus 的 `Function(BM25)` 在写入时自动生成，无需额外维护词表。

### 3. RRF 融合

```
score(doc) = Σ 1 / (k + rank_i)
```

只使用排名，不使用原始分数，因此不需要对不同量纲做归一化。k 取 60 是经验值。

### 4. 重排

`CrossEncoder` 把 `(query, chunk)` 成对输入模型，输出相关性分数。计算成本高于向量检索，
所以只对 RRF 后的少量候选执行。模型不可用时自动降级为「实体命中 + 属性命中 + 关键词命中」的规则打分。

### 5. 上下文压缩

按重排分数从高到低拼接，超出 `CONTEXT_MAX_CHARS` 即截断，每个片段带来源与版本标注。

---

## 效果评测

内置三种策略的对比脚本：

```bash
python scripts/evaluate.py --top-k 4
```

输出格式：

```text
评测集：10 条 | 截断 K=4

策略                      Recall@K       MRR
------------------------------------------
仅稠密向量                     —           —
稠密 + BM25                   —           —
混合 + RRF + 重排              —           —
------------------------------------------
最佳策略：混合 + RRF + 重排
```

指标定义：

- **Recall@K**：前 K 个结果中包含任一正确文档的比例
- **MRR**：第一个正确文档排名的倒数均值（未命中记 0）

> 仓库自带的 3 篇样例文档数据量很小，指标主要用于验证流程而非证明效果。
> 换成自己的语料后运行同一脚本，即可得到有意义的对比数据。

---

## 项目结构

```text
milvus-rag-qa/
├── src/rag_qa/
│   ├── config.py        # 环境变量配置，导入期不抛错
│   ├── schema.py        # collection 字段名与 schema 版本
│   ├── loaders.py       # 文档加载与切分
│   ├── manifest.py      # 内容哈希、增量 diff（纯函数，可单测）
│   ├── indexer.py       # collection 构建、upsert、增量同步
│   ├── query.py         # 实体归一化、属性抽取、查询改写
│   ├── retriever.py     # 混合召回 / RRF / 重排 / 上下文压缩
│   ├── generator.py     # DeepSeek 生成与引用格式
│   ├── pipeline.py      # 编排层，对外提供 RagPipeline.ask()
│   └── cli.py           # index / ask / chat 子命令
├── app/streamlit_app.py # Web 演示界面
├── scripts/
│   ├── build_index.py   # 索引构建入口
│   ├── evaluate.py      # 三策略对比评测
│   └── eval_set.json    # 评测集
├── data/sample/         # 示例文档
├── tests/               # 不依赖 Milvus / LLM 的单元测试
├── docker-compose.yml   # Milvus standalone
├── pyproject.toml
└── .env.example
```

---

## 设计取舍

**为什么不用 LangChain 的 `Milvus` VectorStore？**
需要同时控制 BM25 稀疏字段、自定义标量字段（`doc_id` / `version` / `content_hash`）和增量删除逻辑，
直接使用 `MilvusClient` 更透明，也更容易排查问题。

**为什么 BM25 用 Milvus 内置 Function？**
稀疏向量在写入时自动生成，不需要额外维护分词器和 IDF 统计，部署成本更低。

**为什么 manifest 用文件而不是数据库？**
索引元数据量小、变更频率低，单文件足以胜任，且方便查看与手动修复。需要多实例部署时再换数据库也不影响接口。

**为什么配置不在 import 时校验？**
避免「只想跑个单元测试却被要求提供 API Key」。校验推迟到真正调用 LLM 的 `require_llm()`。

---

## 测试

```bash
pip install -e ".[dev]"
pytest -q
```

单元测试覆盖 manifest 增量判定、实体与属性抽取、RRF 排序、上下文截断，均不依赖 Milvus 和外部 API。

---

## Roadmap

- [ ] 支持 PDF / DOCX 加载
- [ ] 增加 RAGAS 等生成质量评测
- [ ] 支持多 collection 路由与租户隔离
- [ ] 检索结果缓存，降低重复查询开销
- [ ] 接入其他模型后端（OpenAI / Qwen / 本地 vLLM）

---

## 说明

- 示例数据（`data/sample/`）为演示用虚构内容，可自由替换为自己的语料。
- 本项目用于技术演示与学习，生产环境请自行补充鉴权、限流与监控。

## License

[MIT](LICENSE)
