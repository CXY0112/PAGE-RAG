# PAGE-RAG: **P**rojection-aware **A**daptive **G**raph-**E**nhanced **R**etrieval-**A**ugmented **G**eneration

[English](README.md) | [中文](README_zh-CN.md)

Official research code for the accompanying paper. The paper and the related implementation are released through this repository:

> **PAGE-RAG: Evidence-Grounded Adaptive Graph Retrieval for Long-Document Question Answering**

- **Paper:** [arXiv:2607.19301](https://arxiv.org/abs/2607.19301)
- **Online project:** [AIreader](https://aireader.xzspace.tech)

PAGE-RAG studies long-document GraphRAG under three coupled concerns: answer quality, query efficiency, and knowledge-boundary reliability. A graph extracted from a document is a lossy projection of source text. PAGE-RAG therefore keeps an always-on textual evidence floor, uses a governed graph as a compressed semantic skeleton for retrieval navigation, and makes evidence sufficiency an explicit answer-or-refuse decision.

**AIreader** is a user-facing reading application built on PAGE-RAG. It turns the research method into an interactive long-document reading workflow and is available for online experience at [AIreader](https://aireader.xzspace.tech).

## Method

Given a document collection $D$, PAGE-RAG constructs a hybrid repository

$$\mathcal{R}(D)=\big(T(D),G(D),P,b\big),$$

where $T(D)$ is the citable textual evidence repository, $G(D)$ is the governed graph view, $P$ contains document profiles, and $b$ binds graph nodes and edges to their supporting text spans.

The implementation covers the three method components in the paper:

1. **Projection-aware hybrid repository construction.** `T(D)` retains chunks and evidence spans. Profile-conditioned extraction, evidence binding, schema and domain-range validation, causal protection, confidence routing, conservative entity alignment, community detection, and community summaries construct `G(D)` as a semantic skeleton rather than a replacement for source evidence.
2. **Query-adaptive retrieval routing.** A query profile activates a composable subset of textual retrieval, graph-neighborhood expansion, semantic-path retrieval, community-summary retrieval, and reranking. Each branch is bounded by an evidence budget; composite questions may activate multiple operators while textual retrieval remains available as the grounding floor.
3. **Evidence-bounded generation.** Generated citations are checked against the retrieved evidence set. If the current evidence is insufficient, PAGE-RAG returns an explicit abstention instead of completing related but inadequate information into an unsupported answer. The optional visible-chapter guard applies the same boundary principle to restricted reading scopes.

PAGE-RAG is positioned as a balanced empirical operating point, not as a claim of universal dominance over every GraphRAG baseline.

## Code Map

| Paper mechanism | Implementation |
| --- | --- |
| Document profiles and profile-conditioned extraction | `src/algorithm/construction/profiling.py`, `document_profiling.py`, `extraction.py` |
| Evidence repository and graph construction | `document_parsing.py`, `text_chunking.py`, `pipeline.py` |
| Governed graph skeleton | `graph_validation.py`, `entity_alignment.py`, `graph_patch.py`, `community.py`, `community_summary.py` |
| Textual floor and hybrid retrieval | `src/algorithm/query/hybrid_retrieval.py`, `local_search.py`, `entity_linking.py` |
| Adaptive routing and bounded structural computation | `router.py`, `english_router.py`, `path_retrieval.py`, `global_search.py`, `context_budget.py`, `pipeline.py` |
| Evidence-bounded answer-or-refuse | `answer_generation.py`, `evidence_grounding.py`, `spoiler_guard.py` |
| Reusable workflows | `src/application/` and `scripts/build.py`, `scripts/release.py`, `scripts/ask.py` |

## Installation

Requirements: Python 3.12+, Neo4j 5.x, and OpenAI-compatible endpoints for chat and embeddings.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
```

Configure Neo4j and model endpoints in `.env`. `OPENAI_COMPAT_SMALL_MODEL` is used for construction and profiling; `OPENAI_COMPAT_LARGE_MODEL` is used for answer generation; the reranker is optional. `EMBEDDING_DIM` must match the configured embedding model.

For English queries, the default router dispatches to the canonical rule set used in the paper's English-book experiments. Chinese inputs use the bundled compatibility rules. The router only adds graph operators above the textual evidence floor.

## Usage

Build a completed document and its community index:

```bash
python scripts/build.py path/to/book.epub --work-id my_book --work-status COMPLETED
```

Ask a closed-corpus, evidence-grounded question:

```bash
python scripts/ask.py my_book "What is the relationship between concept A and concept B?"
```

Limit available evidence to a completed reading scope:

```bash
python scripts/ask.py my_book "Summarize the current chapter" --visible-until-chapter 3
```

For serialized documents, add releases in order:

```bash
python scripts/release.py path/to/book.epub --work-id my_serial --release-id r1 --chapters 1-5
```

Run the core offline suite:

```bash
pytest -q
```

## Evaluation Data

The local `data/` directory is intentionally ignored. It may contain private or licensed smoke-test books, but such inputs are not part of this repository or its future code license. See [data/README.md](data/README.md) for the local-data boundary and [data/ultradomain_mix/README.md](data/ultradomain_mix/README.md) for the pinned UltraDomain-Mix source, checksum, and the paper's frozen evaluation protocol.


## Citation

If you use PAGE-RAG in your research, please cite:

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

## License

The PAGE-RAG source code is released under the [Apache License 2.0](LICENSE). This license applies to the original source code in this repository. Datasets, source books, third-party dependencies, model services, and the AIreader application may be subject to their own terms.
