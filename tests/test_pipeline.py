"""M7：构建管线测试（Fake 存储/模型，不依赖 Neo4j 与真实 API）。"""

import pytest

from algorithm.common.enums import DiscourseMode, FactStatus, NodeKind, RelationType, WorkStatus
from algorithm.common.exceptions import ConfigurationError
from algorithm.common.enums import DocumentForm
from algorithm.construction.extraction import ChunkExtraction, ExtractedEdge, ExtractedNode
from algorithm.construction.pipeline import build_graph
from algorithm.construction.profiling import ChapterProfile
from infrastructure.llm.base import ModelResponse


class FakeChat:
    model = "fake-model"

    def __init__(self):
        self.calls = 0

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        self.calls += 1
        if response_schema is ChapterProfile:
            prof = ChapterProfile(
                document_form=DocumentForm.FICTION,
                domain="文学",
                discourse_mode=DiscourseMode.NARRATIVE,
                confidence=0.95,
                rationale="测试",
            )
            return ModelResponse(content=prof.model_dump_json(), parsed=prof)
        raw = ChunkExtraction(
            nodes=[
                ExtractedNode(
                    kind="Person",
                    name="阿尔卡迪奥",
                    evidence_quote="阿尔卡迪奥在镇上推行新政。",
                    confidence=0.95,
                ),
                ExtractedNode(
                    kind="Event",
                    name="阿尔卡迪奥推行新政",
                    evidence_quote="阿尔卡迪奥在镇上推行新政。",
                    confidence=0.9,
                ),
            ],
            edges=[
                ExtractedEdge(
                    source="阿尔卡迪奥",
                    target="阿尔卡迪奥推行新政",
                    relation="PARTICIPATES_IN",
                    evidence_quote="阿尔卡迪奥在镇上推行新政。",
                    confidence=0.92,
                )
            ],
        )
        return ModelResponse(content=raw.model_dump_json(), parsed=raw)


class FakeEmbedder:
    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeWriter:
    def __init__(self):
        self.calls: list[str] = []
        self.spans = []
        self.nodes = []
        self.edges = []
        self.embeddings = []

    def ensure_schema(self, embedding_dim=1024):
        self.calls.append("ensure_schema")

    def delete_work(self, work_id):
        self.calls.append("delete_work")

    def upsert_evidence_spans(self, work_id, spans):
        self.calls.append("spans")
        self.spans.extend(spans)
        return len(spans)

    def upsert_nodes(self, work_id, nodes):
        self.calls.append("nodes")
        self.nodes.extend(nodes)
        return len(nodes)

    def upsert_edges(self, work_id, edges):
        self.calls.append("edges")
        self.edges.extend(edges)
        return len(edges)

    def set_node_embeddings(self, items):
        self.calls.append("embeddings")
        self.embeddings.extend(items)
        return len(items)


@pytest.fixture
def book(tmp_path):
    text = (
        "扉页信息\n\n"
        "第1章 新政\n" + "阿尔卡迪奥在镇上推行新政。" * 30 + "\n\n"
        "第2章 余波\n" + "镇民们议论纷纷，新政影响深远。" * 30
    )
    path = tmp_path / "book.txt"
    path.write_text(text, encoding="utf-8")
    return path


async def run_build(book, **overrides):
    kwargs = dict(
        path=book,
        work_id="w_test",
        work_status=WorkStatus.COMPLETED,
        discourse_modes=[DiscourseMode.NARRATIVE],
        chat=FakeChat(),
        writer=FakeWriter(),
        embedder=FakeEmbedder(),
        embedding_dim=2,
    )
    kwargs.update(overrides)
    report = await build_graph(**kwargs)
    return report, kwargs["writer"]


async def test_work_status_gate(book):
    with pytest.raises(ConfigurationError, match="work_status"):
        await run_build(book, work_status=None)
    with pytest.raises(NotImplementedError, match="SERIALIZED"):
        await run_build(book, work_status=WorkStatus.SERIALIZED)


async def test_build_writes_in_order(book):
    report, writer = await run_build(book)
    # 写入顺序：schema → 清理 → 证据 → 结构 → 语义 → embedding
    assert writer.calls[:3] == ["ensure_schema", "delete_work", "spans"]
    assert writer.calls[-1] == "embeddings"

    kinds = {n.kind for n in writer.nodes}
    assert NodeKind.WORK in kinds and NodeKind.CHAPTER in kinds
    work = next(n for n in writer.nodes if n.kind == NodeKind.WORK)
    assert work.attributes["work_status"] == "COMPLETED"
    assert sum(1 for n in writer.nodes if n.kind == NodeKind.CHAPTER) == 2
    assert sum(
        1 for e in writer.edges if e.canonical_relation == RelationType.HAS_CHAPTER
    ) == 2


async def test_semantic_statuses_and_report(book):
    report, writer = await run_build(book)
    semantic = [n for n in writer.nodes if n.kind not in (NodeKind.WORK, NodeKind.CHAPTER)]
    assert semantic, "语义节点应被写入"
    assert all(n.status in (FactStatus.ACCEPTED, FactStatus.UNCERTAIN) for n in semantic)
    # 报告与写入一致
    assert report.chapters == 2
    assert sum(report.node_status.values()) == len(semantic)
    assert report.spans == len(writer.spans)
    # 同名实体跨 chunk 合并为一个 Person
    persons = [n for n in semantic if n.kind == NodeKind.PERSON]
    assert len(persons) == 1
    assert persons[0].attributes["support_count"] >= 2


async def test_embeddings_for_entities_and_spans(book):
    report, writer = await run_build(book)
    embedded_ids = {item[0] for item in writer.embeddings}
    structure_ids = {n.id for n in writer.nodes if n.kind in (NodeKind.WORK, NodeKind.CHAPTER)}
    # 结构节点（Work/Chapter）不做 embedding
    assert embedded_ids and not (embedded_ids & structure_ids)
    # 证据 span 全部嵌入（P1.2 span 级混合检索底座）
    span_ids = {s.id for s in writer.spans}
    assert report.embedded_spans == len(span_ids)
    assert span_ids <= embedded_ids
    assert report.embedded_nodes + report.embedded_spans == len(writer.embeddings)


async def test_max_chunks_and_no_embedder(book):
    report, writer = await run_build(book, max_chunks=1, embedder=None)
    assert report.chunks == 1
    assert "embeddings" not in writer.calls
    assert report.embedded_nodes == 0 and report.embedded_spans == 0


async def test_auto_profile_when_modes_none(book):
    """discourse_modes=None → 自动画像推断模式，并写入 Work 节点属性。"""
    report, writer = await run_build(book, discourse_modes=None)
    assert report.profile is not None
    assert report.profile["discourse_modes"] == ["narrative"]
    assert report.profile["document_form"] == "FICTION"
    work = next(n for n in writer.nodes if n.kind == NodeKind.WORK)
    assert work.attributes["discourse_modes"] == ["narrative"]
    assert work.attributes["domain"] == "文学"
    # 仍正常抽取写入语义节点（画像不影响构图其余阶段）
    assert any(n.kind == NodeKind.PERSON for n in writer.nodes)
