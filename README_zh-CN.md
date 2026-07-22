# PAGE-RAG: **P**rojection-aware **A**daptive **G**raph-**E**nhanced **R**etrieval-**A**ugmented **G**eneration

[English](README.md) | [中文](README_zh-CN.md)

本仓库以论文开源为主线，提供论文配套的官方研究代码，以及从研究方法走向实际应用的相关说明：

> **PAGE-RAG: Evidence-Grounded Adaptive Graph Retrieval for Long-Document Question Answering**

- **论文：** [arXiv:2607.19301](https://arxiv.org/abs/2607.19301)
- **在线项目：** [AI读](https://aireader.xzspace.tech)

PAGE-RAG 面向长文档 GraphRAG 中相互耦合的三个问题：回答质量、查询效率与知识边界可靠性。由文档自动构建的图谱是原文的有损投影，因此 PAGE-RAG 保持始终在线的文本证据地板，将受治理图结构作为检索导航的压缩语义骨架，并将证据充分性转化为明确的回答或拒答决策。

**AI读** 是一个基于 PAGE-RAG 开发的面向用户的落地项目，将论文中的方法应用于交互式长文档阅读场景。欢迎访问 [aireader.xzspace.tech](https://aireader.xzspace.tech) 进行线上体验。

## 方法概览

对于文档集合 $D$，PAGE-RAG 构建混合知识库：

$$\mathcal{R}(D)=\big(T(D),G(D),P,b\big),$$

其中，$T(D)$ 是可引用的文本证据库，$G(D)$ 是受治理的图视图，$P$ 是文档画像集合，$b$ 将图节点和边绑定到其原文证据 span。

本代码实现论文中的三项核心机制：

1. **投影感知的混合知识库构建。** `T(D)` 保留文本 chunk 与证据 span。系统通过画像条件化抽取、证据绑定、schema 与 domain-range 校验、因果保护、置信度路由、保守实体对齐、社区检测和社区摘要，将 `G(D)` 构建为语义骨架，而不是原文证据的替代品。
2. **查询自适应检索路由。** 系统根据查询画像，组合激活文本检索、图邻域扩展、语义路径、社区摘要与重排序。各分支都受证据预算约束；复合问题可同时使用多个算子，而文本检索始终作为回答的证据地板。
3. **证据边界生成。** 系统会校验生成答案的引用是否属于当前检索证据集合。若证据不足，则显式拒答，避免将相关但不足的信息补全为无依据结论。可选的可见章节守卫将同一原则应用于受限阅读范围。

PAGE-RAG 的定位是在质量、效率与知识边界之间增加一个更均衡的经验运行点，而不是宣称在所有 GraphRAG 基线上普遍占优。

## 论文与代码对应

| 论文机制 | 实现位置 |
| --- | --- |
| 文档画像与画像条件化抽取 | `src/algorithm/construction/profiling.py`、`document_profiling.py`、`extraction.py` |
| 文本证据库与图构建 | `document_parsing.py`、`text_chunking.py`、`pipeline.py` |
| 受治理的图语义骨架 | `graph_validation.py`、`entity_alignment.py`、`graph_patch.py`、`community.py`、`community_summary.py` |
| 文本地板与混合检索 | `src/algorithm/query/hybrid_retrieval.py`、`local_search.py`、`entity_linking.py` |
| 自适应路由与有界结构计算 | `router.py`、`english_router.py`、`path_retrieval.py`、`global_search.py`、`context_budget.py`、`pipeline.py` |
| 基于证据的回答或拒答 | `answer_generation.py`、`evidence_grounding.py`、`spoiler_guard.py` |
| 可复用工作流 | `src/application/` 及 `scripts/build.py`、`scripts/release.py`、`scripts/ask.py` |

## 安装

环境要求：Python 3.12+、Neo4j 5.x，以及兼容 OpenAI API 的聊天模型和嵌入模型服务。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
```

请在 `.env` 中配置 Neo4j 与模型服务。`OPENAI_COMPAT_SMALL_MODEL` 用于构图和文档画像，`OPENAI_COMPAT_LARGE_MODEL` 用于回答生成，重排序模型为可选项。`EMBEDDING_DIM` 必须与嵌入模型维度一致。

对于英文问题，默认路由会使用论文两本英文书实验中的 canonical English rules；中文问题使用随包提供的兼容规则。路由只在文本证据地板之上按需增加图检索算子。

## 使用方式

构建一本完结文档及其社区索引：

```bash
python scripts/build.py path/to/book.epub --work-id my_book --work-status COMPLETED
```

对已有图谱提出封闭语料、基于证据的问题：

```bash
python scripts/ask.py my_book "概念 A 与概念 B 之间有什么关系？"
```

将可用证据限制到已读章节范围：

```bash
python scripts/ask.py my_book "总结当前章节内容" --visible-until-chapter 3
```

对于连载文档，按发行顺序增量构图：

```bash
python scripts/release.py path/to/book.epub --work-id my_serial --release-id r1 --chapters 1-5
```

运行核心离线测试：

```bash
pytest -q
```

## 评测数据

本地 `data/` 目录默认被 Git 忽略，可放置私有或受许可约束的测试书籍，但这些输入不属于本仓库或未来代码许可证的一部分。请阅读 [data/README.md](data/README.md) 了解本地数据边界；UltraDomain-Mix 的固定来源、校验值和论文冻结评测口径见 [data/ultradomain_mix/README.md](data/ultradomain_mix/README.md)。


## 引用

如果 PAGE-RAG 对你的研究有帮助，请引用：

```bibtex
@misc{chen2026pageragevidencegroundedadaptivegraph,
      title={PAGE-RAG: Evidence-Grounded Adaptive Graph Retrieval for Long-Document Question Answering},
      author={Xingyu Chen and Junxiu An and Jun Guo and Li Wang},
      year={2026},
      eprint={2607.19301},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2607.19301},
}
```

## 许可证

PAGE-RAG 源代码采用 [Apache License 2.0](LICENSE) 发布。本许可证适用于本仓库中的原创源代码；数据集、原始书籍、第三方依赖、模型服务以及 AI读 应用可能分别受其自身条款约束。
