"""统一 Neo4j 读写入口（唯一允许编写 Cypher 的位置之一，algorithm 层不接触 Driver）。

图建模约定：
- 所有节点携带公共标签 :KG（id 全局唯一），语义节点追加 :Entity 和 kind 标签
  （如 :KG:Entity:Person），文档结构节点追加各自 kind 标签（如 :KG:Chapter）。
- 语义关系的类型直接使用 canonical_relation（枚举校验后插值，无注入风险）。
- 关系无法指向关系，证据关联记两份：节点/关系的 source_spans 属性 +
  节点到 EvidenceSpan 的 EVIDENCED_BY 边。
- attributes 字典序列化为 attributes_json 字符串属性。
"""

import json
from pathlib import Path

from neo4j import Driver, GraphDatabase

from algorithm.common.enums import NodeKind, RelationType
from algorithm.common.models import Edge, EvidenceSpan, Node
from infrastructure.config import Settings, get_settings

_SCHEMA_DIR = Path(__file__).parent

# 文档结构节点（不加 :Entity 标签，不进实体全文/向量索引）
_STRUCTURE_KINDS = {
    NodeKind.WORK,
    NodeKind.DOCUMENT,
    NodeKind.CHAPTER,
    NodeKind.SECTION,
    NodeKind.RELEASE,
}


def _run_statements(session, cypher_file: Path) -> None:
    text = cypher_file.read_text(encoding="utf-8")
    for statement in text.split(";"):
        # 去掉注释行后仍有内容才执行
        lines = [l for l in statement.splitlines() if l.strip() and not l.strip().startswith("//")]
        if lines:
            session.run("\n".join(lines))


def _node_props(work_id: str, node: Node) -> dict:
    return {
        "id": node.id,
        "work_id": work_id,
        "kind": node.kind.value,
        "canonical_name": node.canonical_name,
        "aliases": node.aliases,
        "aliases_text": " ".join(node.aliases),
        "description": node.description,
        "attributes_json": json.dumps(node.attributes, ensure_ascii=False) if node.attributes else None,
        "confidence": node.confidence,
        "assertion_mode": node.assertion_mode.value,
        "status": node.status.value,
        "release_id": node.release_id,
        "source_spans": node.source_spans,
        "extractor": node.extractor,
        "extractor_version": node.extractor_version,
    }


class Neo4jRepository:
    def __init__(self, driver: Driver, database: str):
        self._driver = driver
        self._database = database

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "Neo4jRepository":
        s = settings or get_settings()
        driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
        return cls(driver, s.neo4j_database)

    def close(self) -> None:
        self._driver.close()

    def verify(self) -> None:
        self._driver.verify_connectivity()

    def _session(self):
        return self._driver.session(database=self._database)

    # ---------- Schema ----------

    def ensure_schema(self, embedding_dim: int = 1024) -> None:
        """幂等创建约束、属性/全文索引和向量索引。"""
        with self._session() as session:
            _run_statements(session, _SCHEMA_DIR / "schema.cypher")
            _run_statements(session, _SCHEMA_DIR / "indexes.cypher")
            dim = int(embedding_dim)
            for name, label, prop in (
                ("entity_embedding", "Entity", "embedding"),
                ("span_embedding", "EvidenceSpan", "embedding"),
                ("community_embedding", "Community", "embedding"),  # P1.6 GLOBAL 检索
            ):
                session.run(
                    f"CREATE VECTOR INDEX {name} IF NOT EXISTS "
                    f"FOR (n:{label}) ON (n.{prop}) "
                    f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, "
                    f"`vector.similarity_function`: 'cosine'}}}}"
                )

    # ---------- 写入 ----------

    def upsert_evidence_spans(self, work_id: str, spans: list[EvidenceSpan]) -> int:
        if not spans:
            return 0
        rows = [{**span.model_dump(), "work_id": work_id} for span in spans]
        with self._session() as session:
            result = session.run(
                """
                UNWIND $rows AS row
                MERGE (n:KG:EvidenceSpan {id: row.id})
                SET n += row
                RETURN count(n) AS c
                """,
                rows=rows,
            )
            return result.single()["c"]

    def upsert_nodes(self, work_id: str, nodes: list[Node]) -> int:
        """按 kind 分组写入（标签无法参数化），并连接 EVIDENCED_BY 证据边。"""
        if not nodes:
            return 0
        total = 0
        by_kind: dict[NodeKind, list[Node]] = {}
        for node in nodes:
            by_kind.setdefault(node.kind, []).append(node)
        with self._session() as session:
            for kind, group in by_kind.items():
                labels = f":KG:{kind.value}" if kind in _STRUCTURE_KINDS else f":KG:Entity:{kind.value}"
                rows = [_node_props(work_id, n) for n in group]
                result = session.run(
                    f"""
                    UNWIND $rows AS row
                    MERGE (n{labels} {{id: row.id}})
                    SET n += row
                    WITH n, row
                    CALL (n, row) {{
                        UNWIND row.source_spans AS sid
                        MATCH (sp:EvidenceSpan {{id: sid}})
                        MERGE (n)-[:EVIDENCED_BY]->(sp)
                    }}
                    RETURN count(n) AS c
                    """,
                    rows=rows,
                )
                total += result.single()["c"]
        return total

    def upsert_edges(self, work_id: str, edges: list[Edge]) -> int:
        """按 canonical_relation 分组写入；source/target 必须已存在，否则该行被跳过。"""
        if not edges:
            return 0
        total = 0
        by_relation: dict[RelationType, list[Edge]] = {}
        for edge in edges:
            by_relation.setdefault(edge.canonical_relation, []).append(edge)
        with self._session() as session:
            for relation, group in by_relation.items():
                rows = [
                    {
                        "id": e.id,
                        "work_id": work_id,
                        "source_id": e.source_id,
                        "target_id": e.target_id,
                        "props": {
                            "id": e.id,
                            "work_id": work_id,
                            "surface_relation": e.surface_relation,
                            "directed": e.directed,
                            "confidence": e.confidence,
                            "assertion_mode": e.assertion_mode.value,
                            "status": e.status.value,
                            "release_id": e.release_id,
                            "source_spans": e.source_spans,
                            "attributes_json": json.dumps(e.attributes, ensure_ascii=False) if e.attributes else None,
                            "valid_from": e.attributes.get("valid_from"),
                            "valid_until": e.attributes.get("valid_until"),
                            "superseded_at": e.attributes.get("superseded_at"),
                            "superseded_by": e.attributes.get("superseded_by"),
                        },
                    }
                    for e in group
                ]
                result = session.run(
                    f"""
                    UNWIND $rows AS row
                    MATCH (s:KG {{id: row.source_id, work_id: row.work_id}})
                    MATCH (t:KG {{id: row.target_id, work_id: row.work_id}})
                    MERGE (s)-[r:{relation.value} {{id: row.id}}]->(t)
                    SET r += row.props
                    RETURN count(r) AS c
                    """,
                    rows=rows,
                )
                total += result.single()["c"]
        return total

    def set_node_embeddings(self, items: list[tuple[str, list[float]]]) -> int:
        """写入节点 embedding（节点 id → 向量）。"""
        if not items:
            return 0
        rows = [{"id": node_id, "vector": vector} for node_id, vector in items]
        with self._session() as session:
            result = session.run(
                """
                UNWIND $rows AS row
                MATCH (n:KG {id: row.id})
                CALL db.create.setNodeVectorProperty(n, 'embedding', row.vector)
                RETURN count(n) AS c
                """,
                rows=rows,
            )
            return result.single()["c"]

    # ---------- 读取 ----------

    def get_node(self, node_id: str) -> dict | None:
        with self._session() as session:
            record = session.run(
                "MATCH (n:KG {id: $id}) RETURN properties(n) AS props, labels(n) AS labels",
                id=node_id,
            ).single()
            if record is None:
                return None
            return {**record["props"], "labels": record["labels"]}

    def get_evidence_spans(self, span_ids: list[str]) -> list[EvidenceSpan]:
        if not span_ids:
            return []
        with self._session() as session:
            records = session.run(
                """
                MATCH (sp:EvidenceSpan) WHERE sp.id IN $ids
                RETURN properties(sp) AS props
                """,
                ids=span_ids,
            )
            spans = []
            for rec in records:
                props = {
                    k: v
                    for k, v in rec["props"].items()
                    if k in EvidenceSpan.model_fields
                }
                spans.append(EvidenceSpan(**props))
            return spans

    def fulltext_search_entities(self, query: str, work_id: str, limit: int = 10) -> list[dict]:
        with self._session() as session:
            records = session.run(
                """
                CALL db.index.fulltext.queryNodes('entity_name_fulltext', $search_text)
                YIELD node, score
                WHERE node.work_id = $work_id
                RETURN properties(node) AS props, score
                LIMIT $limit
                """,
                search_text=query,
                work_id=work_id,
                limit=limit,
            )
            return [{**rec["props"], "score": rec["score"]} for rec in records]

    def vector_search_entities(
        self, vector: list[float], work_id: str, limit: int = 10
    ) -> list[dict]:
        with self._session() as session:
            records = session.run(
                """
                CALL db.index.vector.queryNodes('entity_embedding', $k, $vector)
                YIELD node, score
                WHERE node.work_id = $work_id
                RETURN properties(node) AS props, score
                LIMIT $limit
                """,
                k=limit * 4,  # 过滤 work_id 前多取一些
                vector=vector,
                work_id=work_id,
                limit=limit,
            )
            return [{**rec["props"], "score": rec["score"]} for rec in records]

    def fulltext_search_spans(
        self,
        query: str,
        work_id: str,
        limit: int = 10,
        release_ids: list[str] | None = None,
        visible_until_chapter: str | None = None,
    ) -> list[dict]:
        """证据 span 全文检索（Lucene/BM25）。release_ids 给定时只检索这些期的 span（连载 as-of）；
        visible_until_chapter 给定时只检索 chapter_id ≤ 该边界的 span（防剧透，chapter_id 按阅读序可排序）。"""
        with self._session() as session:
            records = session.run(
                """
                CALL db.index.fulltext.queryNodes('span_text_fulltext', $search_text)
                YIELD node, score
                WHERE node.work_id = $work_id
                  AND ($release_ids IS NULL OR node.release_id IN $release_ids)
                  AND ($visible_until IS NULL OR node.chapter_id <= $visible_until)
                RETURN node.id AS id, node.chapter_id AS chapter_id, node.paragraph_id AS paragraph_id,
                       node.char_start AS char_start, node.char_end AS char_end,
                       node.text_hash AS text_hash, node.evidence_text AS evidence_text,
                       node.release_id AS release_id, score
                LIMIT $limit
                """,
                search_text=query,
                work_id=work_id,
                release_ids=release_ids,
                visible_until=visible_until_chapter,
                limit=limit,
            )
            return [dict(rec) for rec in records]

    def vector_search_spans(
        self,
        vector: list[float],
        work_id: str,
        limit: int = 10,
        release_ids: list[str] | None = None,
        visible_until_chapter: str | None = None,
    ) -> list[dict]:
        """证据 span 向量检索。release_ids 给定时只检索这些期的 span（连载 as-of）；
        visible_until_chapter 给定时只检索 chapter_id ≤ 该边界的 span（防剧透）。"""
        with self._session() as session:
            records = session.run(
                """
                CALL db.index.vector.queryNodes('span_embedding', $k, $vector)
                YIELD node, score
                WHERE node.work_id = $work_id
                  AND ($release_ids IS NULL OR node.release_id IN $release_ids)
                  AND ($visible_until IS NULL OR node.chapter_id <= $visible_until)
                RETURN node.id AS id, node.chapter_id AS chapter_id, node.paragraph_id AS paragraph_id,
                       node.char_start AS char_start, node.char_end AS char_end,
                       node.text_hash AS text_hash, node.evidence_text AS evidence_text,
                       node.release_id AS release_id, score
                LIMIT $limit
                """,
                k=limit * 4,
                vector=vector,
                work_id=work_id,
                release_ids=release_ids,
                visible_until=visible_until_chapter,
                limit=limit,
            )
            return [dict(rec) for rec in records]

    def neighborhood(
        self,
        work_id: str,
        seed_ids: list[str],
        max_hops: int = 2,
        limit: int = 40,
        release_ids: list[str] | None = None,
    ) -> dict:
        """种子实体的 1..max_hops 跳语义邻域（不穿越证据边，路径上全是实体节点）。

        返回 {"nodes": [...], "edges": [...]}；种子自身始终包含（即使无邻边）。
        节点投影不含 embedding（体积大且查询用不到）。"""
        if not seed_ids:
            return {"nodes": [], "edges": []}
        hops = max(1, min(int(max_hops), 3))
        node_projection = (
            "{.id, .kind, .canonical_name, .aliases, .description, "
            ".confidence, .status, .release_id, .source_spans}"
        )
        with self._session() as session:
            seed_rows = session.run(
                f"""
                MATCH (seed:Entity {{work_id: $work_id}}) WHERE seed.id IN $seed_ids
                  AND ($release_ids IS NULL OR seed.release_id IS NULL OR seed.release_id IN $release_ids)
                RETURN seed {node_projection} AS props
                """,
                work_id=work_id,
                seed_ids=seed_ids,
                release_ids=release_ids,
            )
            nodes_by_id = {rec["props"]["id"]: rec["props"] for rec in seed_rows}

            record = session.run(
                f"""
                MATCH (seed:Entity {{work_id: $work_id}}) WHERE seed.id IN $seed_ids
                MATCH path = (seed)-[*1..{hops}]-(m:Entity {{work_id: $work_id}})
                WHERE ALL(r IN relationships(path)
                          WHERE type(r) <> 'EVIDENCED_BY' AND r.work_id = $work_id
                            AND ($release_ids IS NULL OR (
                                (r.release_id IS NULL OR r.release_id IN $release_ids)
                                AND (r.valid_until IS NULL OR NOT (r.valid_until IN $release_ids))
                            )))
                  AND ALL(n IN nodes(path)
                          WHERE n:Entity
                            AND ($release_ids IS NULL OR n.release_id IS NULL OR n.release_id IN $release_ids))
                WITH path LIMIT $limit
                UNWIND nodes(path) AS n
                UNWIND relationships(path) AS r
                WITH collect(DISTINCT n) AS ns, collect(DISTINCT r) AS rs
                RETURN [x IN ns | x {node_projection}] AS nodes,
                       [x IN rs | {{id: x.id, source_id: startNode(x).id,
                                    target_id: endNode(x).id, relation: type(x),
                                    confidence: x.confidence, status: x.status,
                                    surface_relation: x.surface_relation,
                                    release_id: x.release_id, valid_until: x.valid_until,
                                    superseded_by: x.superseded_by,
                                    source_spans: x.source_spans}}] AS edges
                """,
                work_id=work_id,
                seed_ids=seed_ids,
                limit=limit,
                release_ids=release_ids,
            ).single()

            edges: list[dict] = []
            if record is not None:
                for props in record["nodes"]:
                    nodes_by_id.setdefault(props["id"], props)
                edges = record["edges"]
            return {"nodes": list(nodes_by_id.values()), "edges": edges}

    def paths_between(
        self,
        work_id: str,
        anchor_ids: list[str],
        max_len: int = 3,
        candidate_limit: int = 25,
        release_ids: list[str] | None = None,
    ) -> list[dict]:
        """锚点实体两两之间的**多条候选路径**（不止最短，供后续按问题语义选路）。

        P1.2-⑤b：放弃 shortestPath（只 1 条、问题无关），改为枚举长度 ≤ max_len 的多条路径，
        让"同实体对、不同角度"能选到不同走法。排除 EVIDENCED_BY、路径全为 :Entity、限 work_id。
        max_len 与 candidate_limit 控制枚举成本（高度数实体上避免爆炸）。
        """
        if len(anchor_ids) < 2:
            return []
        hops = max(1, min(int(max_len), 4))
        with self._session() as session:
            records = session.run(
                f"""
                MATCH (a:Entity {{work_id: $work_id}}), (b:Entity {{work_id: $work_id}})
                WHERE a.id IN $anchors AND b.id IN $anchors AND a.id < b.id
                  AND ($release_ids IS NULL OR (
                    (a.release_id IS NULL OR a.release_id IN $release_ids)
                    AND (b.release_id IS NULL OR b.release_id IN $release_ids)
                  ))
                MATCH path = (a)-[*1..{hops}]-(b)
                WHERE ALL(r IN relationships(path)
                          WHERE type(r) <> 'EVIDENCED_BY' AND r.work_id = $work_id
                            AND ($release_ids IS NULL OR (
                                (r.release_id IS NULL OR r.release_id IN $release_ids)
                                AND (r.valid_until IS NULL OR NOT (r.valid_until IN $release_ids))
                            )))
                  AND ALL(n IN nodes(path)
                          WHERE n:Entity
                            AND ($release_ids IS NULL OR n.release_id IS NULL OR n.release_id IN $release_ids))
                WITH path, length(path) AS len
                ORDER BY len ASC
                LIMIT $candidate_limit
                RETURN [n IN nodes(path) | n.canonical_name] AS node_names,
                       [r IN relationships(path) | {{
                           relation: type(r), surface_relation: r.surface_relation,
                           source_spans: r.source_spans, confidence: r.confidence,
                           release_id: r.release_id, valid_until: r.valid_until,
                           superseded_by: r.superseded_by,
                           source_id: startNode(r).id, target_id: endNode(r).id}}] AS rels,
                       len
                """,
                work_id=work_id,
                anchors=anchor_ids,
                candidate_limit=candidate_limit,
                release_ids=release_ids,
            )
            return [dict(rec) for rec in records]

    def export_entity_graph(self, work_id: str) -> tuple[list[str], list[tuple[str, str, float]]]:
        """导出实体语义图供社区检测：(实体 id 列表, 带权边 (src,tgt,confidence))。

        只取 :Entity 节点与其间语义边（排除 EVIDENCED_BY），孤立实体也包含（成单点社区）。
        """
        with self._session() as session:
            node_ids = [
                r["id"] for r in session.run(
                    "MATCH (n:Entity {work_id: $w}) RETURN n.id AS id", w=work_id
                )
            ]
            edges = [
                (r["s"], r["t"], r["w"])
                for r in session.run(
                    """
                    MATCH (s:Entity {work_id: $w})-[e]->(t:Entity {work_id: $w})
                    WHERE type(e) <> 'EVIDENCED_BY' AND e.work_id = $w
                    RETURN s.id AS s, t.id AS t, coalesce(e.confidence, 1.0) AS w
                    """, w=work_id,
                )
            ]
        return node_ids, edges

    def set_community_ids(self, work_id: str, assignment: dict[str, int]) -> int:
        """把社区编号写回实体节点（community_id 属性）。"""
        if not assignment:
            return 0
        rows = [{"id": nid, "cid": cid} for nid, cid in assignment.items()]
        with self._session() as session:
            return session.run(
                """
                UNWIND $rows AS row
                MATCH (n:Entity {id: row.id, work_id: $w})
                SET n.community_id = row.cid
                RETURN count(n) AS c
                """, rows=rows, w=work_id,
            ).single()["c"]

    def get_entity_nodes(self, work_id: str) -> list[Node]:
        """重建实体 Node 对象（供 GraphPatch 复用对齐的候选检测）。"""
        from algorithm.common.enums import AssertionMode, FactStatus

        with self._session() as session:
            rows = session.run(
                """
                MATCH (n:Entity {work_id: $w})
                OPTIONAL MATCH (n)-[e {work_id: $w}]-(:Entity) WHERE type(e) <> 'EVIDENCED_BY'
                RETURN n.id AS id, n.kind AS kind, n.canonical_name AS name,
                       n.aliases AS aliases, n.description AS desc, n.confidence AS conf,
                       n.status AS status, n.source_spans AS spans, n.release_id AS release_id,
                       n.community_id AS community_id,
                       n.attributes_json AS attrs, count(e) AS deg
                """, w=work_id,
            ).data()
        nodes = []
        for r in rows:
            nodes.append(Node(
                id=r["id"], kind=NodeKind(r["kind"]), canonical_name=r["name"],
                aliases=r["aliases"] or [], description=r["desc"],
                confidence=r["conf"] if r["conf"] is not None else 0.5,
                assertion_mode=AssertionMode.BOOK_ASSERTED,
                status=FactStatus(r["status"]) if r["status"] else FactStatus.ACCEPTED,
                source_spans=r["spans"] or [], release_id=r["release_id"],
                attributes={
                    "degree": r["deg"],
                    **({"community_id": r["community_id"]} if r["community_id"] is not None else {}),
                    **(json.loads(r["attrs"]) if r["attrs"] else {}),
                },
            ))
        return nodes

    def get_release_nodes(self, work_id: str) -> list[Node]:
        """重建连载 Release 结构节点（P2.1d 作品版本时间轴）。"""
        from algorithm.common.enums import AssertionMode, FactStatus

        with self._session() as session:
            rows = session.run(
                """
                MATCH (n:Release {work_id: $w})
                RETURN n.id AS id, n.canonical_name AS name, n.confidence AS conf,
                       n.status AS status, n.release_id AS release_id, n.attributes_json AS attrs
                """, w=work_id,
            ).data()
        nodes = []
        for r in rows:
            nodes.append(Node(
                id=r["id"], kind=NodeKind.RELEASE, canonical_name=r["name"],
                aliases=[], description=None,
                confidence=r["conf"] if r["conf"] is not None else 1.0,
                assertion_mode=AssertionMode.SYSTEM_DERIVED,
                status=FactStatus(r["status"]) if r["status"] else FactStatus.ACCEPTED,
                source_spans=[], release_id=r["release_id"],
                attributes=json.loads(r["attrs"]) if r["attrs"] else {},
            ))
        return nodes

    def get_entity_edges(self, work_id: str) -> list[Edge]:
        """重建实体间语义 Edge 对象（连载增量的跨 release 边去重用；不含 EVIDENCED_BY/结构边）。"""
        from algorithm.common.enums import AssertionMode, FactStatus

        with self._session() as session:
            rows = session.run(
                """
                MATCH (s:Entity {work_id: $w})-[r {work_id: $w}]->(t:Entity {work_id: $w})
                WHERE type(r) <> 'EVIDENCED_BY'
                RETURN r.id AS id, s.id AS source_id, t.id AS target_id, type(r) AS relation,
                       r.surface_relation AS surface, r.confidence AS conf, r.status AS status,
                       r.source_spans AS spans, r.release_id AS release_id,
                       r.attributes_json AS attrs, r.valid_from AS valid_from,
                       r.valid_until AS valid_until, r.superseded_at AS superseded_at,
                       r.superseded_by AS superseded_by
                """, w=work_id,
            ).data()
        edges = []
        for r in rows:
            attrs = json.loads(r["attrs"]) if r["attrs"] else {}
            for key in ("valid_from", "valid_until", "superseded_at", "superseded_by"):
                if r.get(key) is not None and key not in attrs:
                    attrs[key] = r[key]
            edges.append(Edge(
                id=r["id"], source_id=r["source_id"], target_id=r["target_id"],
                canonical_relation=RelationType(r["relation"]),
                surface_relation=r["surface"],
                confidence=r["conf"] if r["conf"] is not None else 0.5,
                assertion_mode=AssertionMode.BOOK_ASSERTED,
                status=FactStatus(r["status"]) if r["status"] else FactStatus.ACCEPTED,
                source_spans=r["spans"] or [], release_id=r["release_id"],
                attributes=attrs,
            ))
        return edges

    def entity_evidence_texts(self, work_id: str, entity_id: str, limit: int = 3) -> list[str]:
        """取某实体的若干证据原文片段（GraphPatch 裁决的上下文）。"""
        with self._session() as session:
            return [
                r["t"] for r in session.run(
                    """
                    MATCH (n:Entity {id: $id})-[:EVIDENCED_BY]->(sp:EvidenceSpan)
                    RETURN sp.evidence_text AS t LIMIT $limit
                    """, id=entity_id, limit=limit,
                )
            ]

    def merge_entities(self, work_id: str, keep_id: str, drop_id: str) -> bool:
        """把 drop 实体并入 keep：并别名/证据 → 各类型重指边 → 删 drop（pure-Cypher，无 APOC）。"""
        if keep_id == drop_id:
            return False
        rel_types = [r.value for r in RelationType] + ["EVIDENCED_BY"]
        with self._session() as session:
            exists = session.run(
                "MATCH (k:Entity {id:$k}), (d:Entity {id:$d}) RETURN count(*) AS c",
                k=keep_id, d=drop_id,
            ).single()["c"]
            if exists == 0:
                return False
            # 1) 并别名（去重，含 drop 规范名）与证据 span（去重）
            session.run(
                """
                MATCH (keep:Entity {id:$keep}), (drop:Entity {id:$drop})
                WITH keep,
                     coalesce(keep.aliases,[]) + coalesce(drop.aliases,[]) + [drop.canonical_name] AS al,
                     coalesce(keep.source_spans,[]) AS ks, coalesce(drop.source_spans,[]) AS ds
                SET keep.aliases = [i IN range(0,size(al)-1) WHERE NOT al[i] IN al[0..i] | al[i]],
                    keep.source_spans = ks + [s IN ds WHERE NOT s IN ks]
                """,
                keep=keep_id, drop=drop_id,
            )
            # 2) 各关系类型、两个方向重指到 keep（类型来自枚举，安全插值）
            for rt in rel_types:
                session.run(
                    f"""MATCH (drop:Entity {{id:$drop}})-[r:`{rt}`]->(m) WHERE m.id <> $keep
                        MATCH (keep:Entity {{id:$keep}})
                        MERGE (keep)-[nr:`{rt}`]->(m) ON CREATE SET nr = properties(r)
                        DELETE r""", keep=keep_id, drop=drop_id,
                )
                session.run(
                    f"""MATCH (m)-[r:`{rt}`]->(drop:Entity {{id:$drop}}) WHERE m.id <> $keep
                        MATCH (keep:Entity {{id:$keep}})
                        MERGE (m)-[nr:`{rt}`]->(keep) ON CREATE SET nr = properties(r)
                        DELETE r""", keep=keep_id, drop=drop_id,
                )
            # 3) 删除 drop（残余自环边随之消失）
            session.run("MATCH (drop:Entity {id:$drop}) DETACH DELETE drop", drop=drop_id)
        return True

    def mark_adjudicated(self, entity_ids: list[str], distinct: bool) -> int:
        """标记实体已裁决（distinct=被确认相异，清歧义罚分之外的可观测标记 + provenance）。"""
        if not entity_ids:
            return 0
        with self._session() as session:
            return session.run(
                "MATCH (n:Entity) WHERE n.id IN $ids "
                "SET n.adjudicated = true, n.adjudicated_distinct = $d RETURN count(n) AS c",
                ids=entity_ids, d=distinct,
            ).single()["c"]

    def upsert_communities(self, work_id: str, communities: list[dict]) -> int:
        """写入社区摘要节点（:KG:Community）。communities: {community_id,title,summary,text,key_entities,member_count}。"""
        if not communities:
            return 0
        rows = [{**c, "id": f"{work_id}_community_{c['community_id']}", "work_id": work_id} for c in communities]
        with self._session() as session:
            return session.run(
                """
                UNWIND $rows AS row
                MERGE (n:KG:Community {id: row.id})
                SET n += {work_id: row.work_id, community_id: row.community_id, title: row.title,
                          summary: row.summary, text: row.text, key_entities: row.key_entities,
                          member_count: row.member_count}
                RETURN count(n) AS c
                """, rows=rows,
            ).single()["c"]

    def delete_communities(self, work_id: str) -> None:
        with self._session() as session:
            session.run("MATCH (n:Community {work_id: $w}) DETACH DELETE n", w=work_id)

    def get_community_summaries(self, work_id: str) -> list[dict]:
        """Return community metadata for the reader's aggregated overview."""
        with self._session() as session:
            return [
                dict(row)
                for row in session.run(
                    """
                    MATCH (n:Community {work_id: $w})
                    RETURN n.community_id AS community_id, n.title AS title,
                           n.summary AS summary, n.key_entities AS key_entities,
                           n.member_count AS member_count
                    ORDER BY n.member_count DESC, n.community_id ASC
                    """,
                    w=work_id,
                )
            ]

    def vector_search_communities(self, vector: list[float], work_id: str, limit: int = 5) -> list[dict]:
        """按问题向量召回相关社区摘要（GLOBAL 检索）。"""
        with self._session() as session:
            records = session.run(
                """
                CALL db.index.vector.queryNodes('community_embedding', $k, $vector)
                YIELD node, score
                WHERE node.work_id = $work_id
                RETURN node.id AS id, node.community_id AS community_id, node.title AS title,
                       node.summary AS summary, node.text AS text, node.member_count AS member_count, score
                LIMIT $limit
                """, k=limit * 4, vector=vector, work_id=work_id, limit=limit,
            )
            return [dict(r) for r in records]

    def community_members(
        self, work_id: str, min_size: int = 5, max_entities: int = 30, max_edges: int = 40
    ) -> list[dict]:
        """每个 ≥min_size 成员的社区：代表实体（按度数）+ 社区内部关系，供生成摘要。"""
        with self._session() as session:
            ent_rows = session.run(
                """
                MATCH (n:Entity {work_id: $w}) WHERE n.community_id IS NOT NULL
                OPTIONAL MATCH (n)-[e {work_id: $w}]-(:Entity) WHERE type(e) <> 'EVIDENCED_BY'
                RETURN n.community_id AS cid, n.id AS id, n.canonical_name AS name,
                       n.kind AS kind, n.description AS desc, count(e) AS deg
                """, w=work_id,
            ).data()
            edge_rows = session.run(
                """
                MATCH (s:Entity {work_id: $w})-[e]->(t:Entity {work_id: $w})
                WHERE type(e) <> 'EVIDENCED_BY' AND e.work_id = $w
                  AND s.community_id = t.community_id
                RETURN s.community_id AS cid, s.canonical_name AS s, type(e) AS rel,
                       t.canonical_name AS t, e.surface_relation AS surf
                """, w=work_id,
            ).data()

        ents: dict[int, list] = {}
        for r in ent_rows:
            ents.setdefault(r["cid"], []).append(r)
        edges: dict[int, list] = {}
        for r in edge_rows:
            edges.setdefault(r["cid"], []).append(r)

        out = []
        for cid, members in ents.items():
            if len(members) < min_size:
                continue
            members.sort(key=lambda m: -m["deg"])
            out.append({
                "community_id": cid,
                "member_count": len(members),
                "entities": members[:max_entities],
                "edges": edges.get(cid, [])[:max_edges],
            })
        out.sort(key=lambda c: -c["member_count"])
        return out

    def counts(self, work_id: str | None = None) -> dict:
        where = "WHERE n.work_id = $work_id" if work_id else ""
        with self._session() as session:
            nodes = session.run(
                f"MATCH (n:KG) {where} RETURN count(n) AS c", work_id=work_id
            ).single()["c"]
            rels = session.run(
                f"MATCH (s:KG)-[r]->() {('WHERE r.work_id = $work_id') if work_id else ''} "
                "RETURN count(r) AS c",
                work_id=work_id,
            ).single()["c"]
            return {"nodes": nodes, "relationships": rels}

    def delete_work(self, work_id: str) -> None:
        """删除某 work 的全部节点与关系（测试与重建用）。"""
        with self._session() as session:
            session.run(
                "MATCH (n:KG {work_id: $work_id}) DETACH DELETE n", work_id=work_id
            )
