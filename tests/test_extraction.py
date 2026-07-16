"""M5：抽取器测试（mock ChatModel，不发真实请求；真实模型验证用 scripts/demo_extract.py）。"""

import pytest

from algorithm.common.enums import DiscourseMode, NodeKind, RelationType
from algorithm.common.models import EvidenceSpan, TextChunk
from algorithm.construction.extraction import (
    ChunkExtraction,
    ExtractedEdge,
    ExtractedNode,
    ExtractionCache,
    extract_chunk,
    route_extractors,
)
from infrastructure.llm.base import ModelResponse


def make_chunk_and_spans():
    paras = [
        "何塞·阿尔卡蒂奥·布恩迪亚带领众人建立了马孔多。",
        "多年以后，奥雷里亚诺上校在作坊里打造小金鱼。",
    ]
    spans = {}
    chunk_span_ids = []
    offset = 0
    for i, text in enumerate(paras):
        sid = f"span_demo_ch001_p{i:04d}"
        spans[sid] = EvidenceSpan(
            id=sid,
            chapter_id="demo_ch001",
            paragraph_id=f"demo_ch001_p{i:04d}",
            char_start=offset,
            char_end=offset + len(text),
            text_hash="sha256:x",
            evidence_text=text,
        )
        chunk_span_ids.append(sid)
        offset += len(text) + 1
    chunk = TextChunk(
        id="demo_ch001_k000",
        chapter_id="demo_ch001",
        index=0,
        text="\n".join(paras),
        token_count=60,
        char_start=0,
        char_end=offset - 1,
        paragraph_ids=[s.paragraph_id for s in spans.values()],
        span_ids=chunk_span_ids,
        chunk_hash="sha256:demohash000",
    )
    return chunk, spans


def make_raw():
    return ChunkExtraction(
        nodes=[
            ExtractedNode(
                kind="Person",
                name="何塞·阿尔卡蒂奥·布恩迪亚",
                aliases=["老布恩迪亚"],
                evidence_quote="何塞·阿尔卡蒂奥·布恩迪亚带领众人建立了马孔多。",
                confidence=0.95,
            ),
            ExtractedNode(
                kind="Place",
                name="马孔多",
                evidence_quote="带领众人建立了马孔多",
                confidence=0.93,
            ),
            ExtractedNode(
                kind="Event",
                name="建立马孔多",
                evidence_quote="何塞·阿尔卡蒂奥·布恩迪亚带领众人建立了马孔多",
                confidence=0.9,
            ),
            ExtractedNode(  # 类型不在白名单 → 过滤
                kind="Concept",
                name="孤独",
                evidence_quote="不存在的引语",
                confidence=0.8,
            ),
        ],
        edges=[
            ExtractedEdge(
                source="老布恩迪亚",  # 用别名引用 → 应解析到同一节点
                target="建立马孔多",
                relation="PARTICIPATES_IN",
                evidence_quote="带领众人建立了马孔多",
                confidence=0.92,
            ),
            ExtractedEdge(
                source="建立马孔多",
                target="马孔多",
                relation="FOUNDED",  # 不在白名单 → 降级 RELATED_TO
                surface_text="建立",
                evidence_quote="建立了马孔多",
                confidence=0.85,
            ),
            ExtractedEdge(
                source="不存在的人",
                target="马孔多",
                relation="LOCATED_IN",
                evidence_quote="x",
                confidence=0.5,
            ),
        ],
        unresolved_references=["他（第二段）"],
    )


class FakeChat:
    model = "fake-model"

    def __init__(self, raw: ChunkExtraction):
        self.raw = raw
        self.calls = 0

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        self.calls += 1
        assert response_schema is ChunkExtraction
        return ModelResponse(content=self.raw.model_dump_json(), parsed=self.raw)


def test_route_extractors():
    specs = route_extractors([DiscourseMode.NARRATIVE, DiscourseMode.CONCEPTUAL])
    assert [s.name for s in specs] == ["narrative", "conceptual"]
    with pytest.raises(ValueError):
        route_extractors([DiscourseMode.HISTORICAL])


async def test_extract_chunk_candidates():
    chunk, spans = make_chunk_and_spans()
    spec = route_extractors([DiscourseMode.NARRATIVE])[0]
    result = await extract_chunk(FakeChat(make_raw()), chunk, spec, spans)

    # 白名单外类型被过滤
    names = [n.canonical_name for n in result.nodes]
    assert "孤独" not in names and len(result.nodes) == 3

    # 引语精确匹配到第一段的 span
    person = next(n for n in result.nodes if n.kind == NodeKind.PERSON)
    assert person.source_spans == ["span_demo_ch001_p0000"]
    assert person.aliases == ["老布恩迪亚"]

    # 别名引用解析到同一节点
    edge = next(e for e in result.edges if e.canonical_relation == RelationType.PARTICIPATES_IN)
    assert edge.source_id == person.id

    # 未知关系降级为 RELATED_TO，原措辞保留
    downgraded = next(e for e in result.edges if e.canonical_relation == RelationType.RELATED_TO)
    assert downgraded.surface_relation == "建立"

    # 端点缺失的关系被丢弃并记录
    assert len(result.edges) == 2
    assert result.dropped_edges and "不存在的人" in result.dropped_edges[0]
    assert result.unresolved_references == ["他（第二段）"]


async def test_quote_mismatch_falls_back_to_all_spans():
    chunk, spans = make_chunk_and_spans()
    spec = route_extractors([DiscourseMode.NARRATIVE])[0]
    raw = ChunkExtraction(
        nodes=[
            ExtractedNode(
                kind="Person",
                name="梅尔基亚德斯",
                evidence_quote="这句话不在正文里",
                confidence=0.7,
            )
        ]
    )
    result = await extract_chunk(FakeChat(raw), chunk, spec, spans)
    assert result.nodes[0].source_spans == chunk.span_ids  # 回退全 chunk


def test_missing_confidence_gets_safe_default():
    """小模型漏 confidence 字段不再毁掉整 chunk：默认 0.5（路由只会落 uncertain）。"""
    raw = ChunkExtraction.model_validate_json(
        '{"nodes": [{"kind": "Person", "name": "测试者", "evidence_quote": "原文"}],'
        ' "edges": [{"source": "测试者", "target": "某地", "relation": "LOCATED_IN",'
        ' "evidence_quote": "原文"}]}'
    )
    assert raw.nodes[0].confidence == 0.5
    assert raw.edges[0].confidence == 0.5


async def test_extraction_cache_hit(tmp_path):
    chunk, spans = make_chunk_and_spans()
    spec = route_extractors([DiscourseMode.NARRATIVE])[0]
    cache = ExtractionCache(tmp_path)
    chat = FakeChat(make_raw())

    first = await extract_chunk(chat, chunk, spec, spans, cache=cache)
    second = await extract_chunk(chat, chunk, spec, spans, cache=cache)
    assert chat.calls == 1  # 第二次命中缓存，不再调模型
    assert not first.from_cache and second.from_cache
    assert [n.canonical_name for n in first.nodes] == [n.canonical_name for n in second.nodes]
