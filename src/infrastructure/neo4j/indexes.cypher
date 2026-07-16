// 常规属性索引
CREATE INDEX entity_work_id IF NOT EXISTS FOR (n:Entity) ON (n.work_id);
CREATE INDEX entity_kind IF NOT EXISTS FOR (n:Entity) ON (n.kind);
CREATE INDEX entity_status IF NOT EXISTS FOR (n:Entity) ON (n.status);
CREATE INDEX entity_release_id IF NOT EXISTS FOR (n:Entity) ON (n.release_id);
CREATE INDEX span_work_id IF NOT EXISTS FOR (n:EvidenceSpan) ON (n.work_id);
CREATE INDEX span_chapter_id IF NOT EXISTS FOR (n:EvidenceSpan) ON (n.chapter_id);
CREATE INDEX span_release_id IF NOT EXISTS FOR (n:EvidenceSpan) ON (n.release_id);
CREATE INDEX release_work_id IF NOT EXISTS FOR (n:Release) ON (n.work_id);

// 全文索引（核心规格 §2：名称、别名与证据文本）
// 注意：full-text 不支持 list 属性，aliases 以 aliases_text 拼接串冗余存储
CREATE FULLTEXT INDEX entity_name_fulltext IF NOT EXISTS FOR (n:Entity) ON EACH [n.canonical_name, n.aliases_text];
CREATE FULLTEXT INDEX span_text_fulltext IF NOT EXISTS FOR (n:EvidenceSpan) ON EACH [n.evidence_text];

// 向量索引由 repository.ensure_schema() 按 embedding 维度动态创建（OPTIONS 不支持参数化）
