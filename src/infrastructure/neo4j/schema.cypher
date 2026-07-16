// 唯一性约束：所有图节点携带公共标签 :KG，id 全局唯一。
// 属性存在性约束是 Enterprise 特性，证据完整性改由 graph_validation（M6）在写入前强制。
CREATE CONSTRAINT kg_id_unique IF NOT EXISTS FOR (n:KG) REQUIRE n.id IS UNIQUE;
