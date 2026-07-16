"""P2.1 连载增量构图测试（Fake 存储/模型，不依赖 Neo4j 与真实 API）。

验证：①跨 release 同名实体按确定性 id 累积合并、保留最早 release_id；②新 release 独有实体打当期标；
③增量不调 delete_work（完结版才全量重写）。
"""

import pytest

from algorithm.common.enums import DiscourseMode, FactStatus, NodeKind, RelationType
from algorithm.construction.extraction import ChunkExtraction, ExtractedEdge, ExtractedNode
from algorithm.construction.incremental_update import build_release
from infrastructure.llm.base import ModelResponse


class FakeChat:
    model = "fake-model"

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        text = messages[-1].content
        nodes = [
            ExtractedNode(kind="Person", name="阿尔卡迪奥", evidence_quote="阿尔卡迪奥在镇上推行新政。", confidence=0.95)
        ]
        if "议论" in text:  # 第 2 章正文标记 → 引入新角色
            nodes.append(ExtractedNode(kind="Person", name="蕾梅黛丝", evidence_quote="蕾梅黛丝出现，镇民议论。", confidence=0.9))
        raw = ChunkExtraction(nodes=nodes, edges=[])
        return ModelResponse(content=raw.model_dump_json(), parsed=raw)


class LowConfidenceChat:
    model = "fake-model"

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        raw = ChunkExtraction(nodes=[
            ExtractedNode(kind="Person", name="阿尔卡迪奥", evidence_quote="阿尔卡迪奥低声说话。", confidence=0.5)
        ], edges=[])
        return ModelResponse(content=raw.model_dump_json(), parsed=raw)


class LocationChat:
    model = "fake-model"

    def __init__(self, second_edge_confidence: float = 0.95):
        self.second_edge_confidence = second_edge_confidence

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        if response_schema is not None and response_schema.__name__ == "LifecycleDecisionOut":
            out = response_schema(
                decision="supersede" if self.second_edge_confidence >= 0.7 else "contradict",
                confidence=0.9,
                rationale_code="state_change",
                reason="新事实明确表达迁往，说明地点状态变化。",
            )
            return ModelResponse(content=out.model_dump_json(), parsed=out)
        text = messages[-1].content
        if "迁往首都" in text:
            place, quote, edge_conf = "首都", "阿尔卡迪奥迁往首都。", self.second_edge_confidence
        else:
            place, quote, edge_conf = "马孔多", "阿尔卡迪奥住在马孔多。", 0.95
        raw = ChunkExtraction(
            nodes=[
                ExtractedNode(kind="Person", name="阿尔卡迪奥", evidence_quote=quote, confidence=0.95),
                ExtractedNode(kind="Place", name=place, evidence_quote=quote, confidence=0.95),
            ],
            edges=[
                ExtractedEdge(
                    source="阿尔卡迪奥",
                    relation="LOCATED_IN",
                    target=place,
                    surface_text="住在" if place == "马孔多" else "迁往",
                    evidence_quote=quote,
                    confidence=edge_conf,
                )
            ],
        )
        return ModelResponse(content=raw.model_dump_json(), parsed=raw)


class CoexistLocationChat:
    model = "fake-model"

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        if response_schema is not None and response_schema.__name__ == "LifecycleDecisionOut":
            out = response_schema(
                decision="coexist",
                confidence=0.92,
                rationale_code="different_granularity",
                reason="马孔多与卧室是不同粒度地点，可同时成立。",
            )
            return ModelResponse(content=out.model_dump_json(), parsed=out)
        text = messages[-1].content
        if "卧室" in text:
            place, quote, surface = "卧室", "阿尔卡迪奥在卧室里读书。", "在"
        else:
            place, quote, surface = "马孔多", "阿尔卡迪奥住在马孔多。", "住在"
        raw = ChunkExtraction(
            nodes=[
                ExtractedNode(kind="Person", name="阿尔卡迪奥", evidence_quote=quote, confidence=0.95),
                ExtractedNode(kind="Place", name=place, evidence_quote=quote, confidence=0.95),
            ],
            edges=[
                ExtractedEdge(
                    source="阿尔卡迪奥",
                    relation="LOCATED_IN",
                    target=place,
                    surface_text=surface,
                    evidence_quote=quote,
                    confidence=0.95,
                )
            ],
        )
        return ModelResponse(content=raw.model_dump_json(), parsed=raw)


class StatefulGraph:
    """既当 writer 又当 reader；upsert 按 id 覆盖（= 真实 MERGE SET+= 语义），状态跨 release 留存。"""

    def __init__(self):
        self.nodes, self.edges, self.spans, self.embeddings = {}, {}, {}, {}

    def ensure_schema(self, embedding_dim=1024):
        pass

    def delete_work(self, work_id):
        raise AssertionError("连载增量不应调用 delete_work")

    def upsert_evidence_spans(self, work_id, spans):
        for s in spans:
            self.spans[s.id] = s
        return len(spans)

    def upsert_nodes(self, work_id, nodes):
        for n in nodes:
            self.nodes[n.id] = n
        return len(nodes)

    def upsert_edges(self, work_id, edges):
        for e in edges:
            self.edges[e.id] = e
        return len(edges)

    def set_node_embeddings(self, items):
        for i, v in items:
            self.embeddings[i] = v
        return len(items)

    def get_entity_nodes(self, work_id):
        return [
            n for n in self.nodes.values()
            if n.kind not in (NodeKind.WORK, NodeKind.CHAPTER, NodeKind.RELEASE)
        ]

    def get_entity_edges(self, work_id):
        structure = {RelationType.HAS_CHAPTER, RelationType.HAS_RELEASE, RelationType.PARENT_RELEASE}
        return [
            e for e in self.edges.values()
            if e.canonical_relation not in structure
            and self.nodes[e.source_id].kind not in (NodeKind.WORK, NodeKind.CHAPTER, NodeKind.RELEASE)
            and self.nodes[e.target_id].kind not in (NodeKind.WORK, NodeKind.CHAPTER, NodeKind.RELEASE)
        ]

    def get_release_nodes(self, work_id):
        return [n for n in self.nodes.values() if n.kind == NodeKind.RELEASE]

    def get_evidence_spans(self, span_ids):
        return [self.spans[sid] for sid in span_ids if sid in self.spans]


@pytest.fixture
def book(tmp_path):
    text = (
        "第1章 新政\n" + "阿尔卡迪奥在镇上推行新政。" * 30 + "\n\n"
        "第2章 余波\n" + "蕾梅黛丝出现，镇民议论纷纷。" * 30
    )
    path = tmp_path / "serial.txt"
    path.write_text(text, encoding="utf-8")
    return path


async def _release(book, g, rid, indices):
    return await build_release(
        path=book, work_id="w", release_id=rid, chapter_indices=indices,
        chat=FakeChat(), writer=g, reader=g, discourse_modes=[DiscourseMode.NARRATIVE],
    )


async def _release_with_chat(book, g, rid, indices, chat):
    return await build_release(
        path=book, work_id="w", release_id=rid, chapter_indices=indices,
        chat=chat, writer=g, reader=g, discourse_modes=[DiscourseMode.NARRATIVE],
    )


async def test_cross_release_accumulation_and_tagging(book):
    g = StatefulGraph()

    # release 1：第 1 章
    r1 = await _release(book, g, "r1", [0])
    persons = {n.canonical_name: n for n in g.get_entity_nodes("w") if n.kind == NodeKind.PERSON}
    assert "阿尔卡迪奥" in persons
    alc_id = persons["阿尔卡迪奥"].id
    assert persons["阿尔卡迪奥"].release_id == "r1"
    spans_after_r1 = len(persons["阿尔卡迪奥"].source_spans)
    assert r1.new_nodes >= 1

    # release 2：第 2 章（阿尔卡迪奥再现 → 跨 release 合并；蕾梅黛丝新引入）
    r2 = await _release(book, g, "r2", [1])
    persons = {n.canonical_name: n for n in g.get_entity_nodes("w") if n.kind == NodeKind.PERSON}

    alc = persons["阿尔卡迪奥"]
    assert alc.id == alc_id  # 确定性 id，跨 release 同一节点
    assert alc.release_id == "r1"  # 保留引入期，不被覆盖成 r2
    assert len(alc.source_spans) > spans_after_r1  # 累积了第 2 章证据
    assert r2.merged_into_existing_nodes >= 1

    assert "蕾梅黛丝" in persons  # 新 release 独有实体
    assert persons["蕾梅黛丝"].release_id == "r2"
    assert r2.new_nodes >= 1
    # 全程未触发 delete_work（StatefulGraph.delete_work 会 assert）


async def test_release_chapter_scoping(book):
    g = StatefulGraph()
    r1 = await _release(book, g, "r1", [0])
    assert r1.chapters == ["w_ch000"]  # 仅本期章节（首个正文章节下标 0）
    chapter_nodes = [n for n in g.nodes.values() if n.kind == NodeKind.CHAPTER]
    assert len(chapter_nodes) == 1  # 第 1 期只写第 1 章结构节点


async def test_confirm_uncertain_fact_across_releases(tmp_path):
    text = (
        "第1章 低语\n" + "阿尔卡迪奥低声说话。" * 30 + "\n\n"
        "第2章 重现\n" + "阿尔卡迪奥低声说话。" * 30
    )
    path = tmp_path / "confirm.txt"
    path.write_text(text, encoding="utf-8")
    g = StatefulGraph()

    await _release_with_chat(path, g, "r1", [0], LowConfidenceChat())
    person = next(n for n in g.get_entity_nodes("w") if n.canonical_name == "阿尔卡迪奥")
    assert person.status == FactStatus.UNCERTAIN

    r2 = await _release_with_chat(path, g, "r2", [1], LowConfidenceChat())
    person = next(n for n in g.get_entity_nodes("w") if n.canonical_name == "阿尔卡迪奥")
    assert person.status == FactStatus.ACCEPTED
    assert person.attributes["support_count"] >= 2
    assert person.attributes["confirmed_by_release"] == "r2"
    assert r2.confirmed_nodes == 1


@pytest.fixture
def location_book(tmp_path):
    text = (
        "第1章 居住\n" + "阿尔卡迪奥住在马孔多。" * 30 + "\n\n"
        "第2章 迁移\n" + "阿尔卡迪奥迁往首都。" * 30
    )
    path = tmp_path / "location.txt"
    path.write_text(text, encoding="utf-8")
    return path


async def test_functional_conflict_supersedes_old_edge(location_book):
    g = StatefulGraph()
    await _release_with_chat(location_book, g, "r1", [0], LocationChat())
    r2 = await _release_with_chat(location_book, g, "r2", [1], LocationChat())

    places = {n.canonical_name: n.id for n in g.get_entity_nodes("w") if n.kind == NodeKind.PLACE}
    old = next(
        e for e in g.get_entity_edges("w")
        if e.canonical_relation == RelationType.LOCATED_IN and e.target_id == places["马孔多"]
    )
    new = next(
        e for e in g.get_entity_edges("w")
        if e.canonical_relation == RelationType.LOCATED_IN and e.target_id == places["首都"]
    )
    assert old.status == FactStatus.SUPERSEDED
    assert old.attributes["valid_until"] == "r2"
    assert old.attributes["superseded_by"] == new.id
    assert new.status == FactStatus.ACCEPTED
    assert new.attributes["supersedes"] == [old.id]
    assert r2.superseded_edges == 1
    assert r2.lifecycle_adjudications == 1


async def test_functional_conflict_with_uncertain_new_edge_is_contradicted(location_book):
    g = StatefulGraph()
    await _release_with_chat(location_book, g, "r1", [0], LocationChat())
    r2 = await _release_with_chat(location_book, g, "r2", [1], LocationChat(second_edge_confidence=0.5))

    places = {n.canonical_name: n.id for n in g.get_entity_nodes("w") if n.kind == NodeKind.PLACE}
    old = next(
        e for e in g.get_entity_edges("w")
        if e.canonical_relation == RelationType.LOCATED_IN and e.target_id == places["马孔多"]
    )
    new = next(
        e for e in g.get_entity_edges("w")
        if e.canonical_relation == RelationType.LOCATED_IN and e.target_id == places["首都"]
    )
    assert old.status == FactStatus.ACCEPTED
    assert new.status == FactStatus.CONTRADICTED
    assert new.attributes["contradicts"] == [old.id]
    assert r2.contradicted_edges == 1
    assert r2.lifecycle_adjudications == 1


async def test_lifecycle_adjudication_allows_coexisting_locations(tmp_path):
    text = (
        "第1章 居住\n" + "阿尔卡迪奥住在马孔多。" * 30 + "\n\n"
        "第2章 房间\n" + "阿尔卡迪奥在卧室里读书。" * 30
    )
    path = tmp_path / "coexist.txt"
    path.write_text(text, encoding="utf-8")
    g = StatefulGraph()

    await _release_with_chat(path, g, "r1", [0], CoexistLocationChat())
    r2 = await _release_with_chat(path, g, "r2", [1], CoexistLocationChat())

    places = {n.canonical_name: n.id for n in g.get_entity_nodes("w") if n.kind == NodeKind.PLACE}
    old = next(
        e for e in g.get_entity_edges("w")
        if e.canonical_relation == RelationType.LOCATED_IN and e.target_id == places["马孔多"]
    )
    new = next(
        e for e in g.get_entity_edges("w")
        if e.canonical_relation == RelationType.LOCATED_IN and e.target_id == places["卧室"]
    )
    assert old.status == FactStatus.ACCEPTED
    assert new.status == FactStatus.ACCEPTED
    assert "supersedes" not in new.attributes
    assert r2.lifecycle_adjudications == 1
    assert r2.lifecycle_coexist == 1
    assert r2.superseded_edges == 0


async def test_release_chain_structure(book):
    g = StatefulGraph()
    r1 = await _release(book, g, "r1", [0])
    r2 = await _release(book, g, "r2", [1])

    releases = sorted(g.get_release_nodes("w"), key=lambda n: n.attributes["ordinal"])
    assert [n.attributes["release_id"] for n in releases] == ["r1", "r2"]
    assert releases[0].attributes["chapter_ids"] == ["w_ch000"]
    assert r1.release_ordinal == 1
    assert r2.parent_release_id == "r1"

    has_release = [e for e in g.edges.values() if e.canonical_relation == RelationType.HAS_RELEASE]
    parents = [e for e in g.edges.values() if e.canonical_relation == RelationType.PARENT_RELEASE]
    assert len(has_release) == 2
    assert len(parents) == 1
    assert parents[0].source_id == releases[1].id
    assert parents[0].target_id == releases[0].id
