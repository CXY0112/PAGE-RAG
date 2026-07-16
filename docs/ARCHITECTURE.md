# Architecture

## Construction

`algorithm/construction/pipeline.py` parses a document, profiles its discourse form, chunks chapters, extracts entities and relations, validates and aligns candidates, and writes source-linked graph records. `application/build_graph.py` then detects graph communities, generates community summaries, and indexes those summaries for global retrieval.

Every graph node and edge retains `source_spans`; passages are stored as `EvidenceSpan` records. The graph is therefore a navigational projection over text rather than the sole answer evidence.

## Retrieval

`algorithm/query/pipeline.py` keeps hybrid passage retrieval online for each request. `router.py` selects the canonical `english_router.py` rules for English questions, matching the paper's English-book experiments; Chinese questions use the bundled compatibility rules. The resulting query plan may add graph neighborhood expansion, path retrieval, community-level global search, or reranking. Multiple operators may be activated for one composite question.

## Generation boundary

`answer_generation.py` builds a bounded prompt from the selected evidence and `evidence_grounding.py` validates cited span identifiers. `spoiler_guard.py` applies the optional visible-chapter boundary. When the system cannot establish sufficient in-scope evidence, the result is an explicit refusal rather than a generated answer with unsupported citations.

## Dependencies

The algorithm layer depends only on narrow protocols for chat models, embeddings, reranking, and graph reads/writes. `infrastructure/llm` supplies an OpenAI-compatible implementation, while `infrastructure/neo4j` owns all Cypher and schema definitions.
