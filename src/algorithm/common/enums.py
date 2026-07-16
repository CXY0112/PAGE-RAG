"""节点、关系、断言模式与状态枚举（核心规格 §5、白皮书 §4/§5.2）。"""

from enum import StrEnum


class WorkStatus(StrEnum):
    COMPLETED = "COMPLETED"
    SERIALIZED = "SERIALIZED"


class NodeKind(StrEnum):
    # 文档证据层
    WORK = "Work"
    DOCUMENT = "Document"
    CHAPTER = "Chapter"
    SECTION = "Section"
    EVIDENCE_SPAN = "EvidenceSpan"
    RELEASE = "Release"
    # 通用语义层
    PERSON = "Person"
    ORGANIZATION = "Organization"
    PLACE = "Place"
    OBJECT = "Object"
    CONCEPT = "Concept"
    EVENT = "Event"
    CLAIM = "Claim"
    EVIDENCE = "Evidence"
    METHOD = "Method"
    STATE = "State"
    # 学术层
    PAPER = "Paper"
    STUDY = "Study"
    RESEARCH_QUESTION = "ResearchQuestion"
    HYPOTHESIS = "Hypothesis"
    DATASET = "Dataset"
    FINDING = "Finding"
    LIMITATION = "Limitation"
    CITATION = "Citation"
    # 组织层
    THEME = "Theme"
    COMMUNITY = "Community"
    SUMMARY = "Summary"
    # 审计层
    GRAPH_PATCH = "GraphPatch"


class RelationType(StrEnum):
    # 结构
    HAS_DOCUMENT = "HAS_DOCUMENT"
    HAS_RELEASE = "HAS_RELEASE"
    HAS_CHAPTER = "HAS_CHAPTER"
    HAS_SECTION = "HAS_SECTION"
    HAS_SPAN = "HAS_SPAN"
    DISCUSSED_IN = "DISCUSSED_IN"
    INTRODUCES = "INTRODUCES"
    ELABORATES = "ELABORATES"
    SUMMARIZES = "SUMMARIZES"
    REFERS_BACK_TO = "REFERS_BACK_TO"
    # 证据
    SUPPORTED_BY = "SUPPORTED_BY"
    MENTIONED_IN = "MENTIONED_IN"
    EVIDENCED_BY = "EVIDENCED_BY"
    # 分类与组成
    IS_A = "IS_A"
    PART_OF = "PART_OF"
    HAS_PART = "HAS_PART"
    INSTANCE_OF = "INSTANCE_OF"
    # 概念
    DEFINES = "DEFINES"
    DEPENDS_ON = "DEPENDS_ON"
    CONTRASTS_WITH = "CONTRASTS_WITH"
    APPLIES_TO = "APPLIES_TO"
    EXEMPLIFIES = "EXEMPLIFIES"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    # 事件与时序
    PARTICIPATES_IN = "PARTICIPATES_IN"
    CAUSES = "CAUSES"
    ENABLES = "ENABLES"
    PRECEDES = "PRECEDES"
    FOLLOWS = "FOLLOWS"
    MOTIVATES = "MOTIVATES"
    LOCATED_IN = "LOCATED_IN"
    CHANGES_STATE_OF = "CHANGES_STATE_OF"
    # 论证
    ASSERTS = "ASSERTS"
    SUPPORTS = "SUPPORTS"
    OPPOSES = "OPPOSES"
    QUALIFIES = "QUALIFIES"
    ASSUMES = "ASSUMES"
    DERIVES = "DERIVES"
    REVISES = "REVISES"
    # 研究与文献
    CITES = "CITES"
    REPORTS = "REPORTS"
    INVESTIGATES = "INVESTIGATES"
    TESTS = "TESTS"
    USES_DATASET = "USES_DATASET"
    APPLIES_METHOD = "APPLIES_METHOD"
    PRODUCES = "PRODUCES"
    ACKNOWLEDGES_LIMITATION = "ACKNOWLEDGES_LIMITATION"
    EXTENDS = "EXTENDS"
    REPLICATES = "REPLICATES"
    CONTRADICTS = "CONTRADICTS"
    # 社区与版本
    IN_COMMUNITY = "IN_COMMUNITY"
    SUMMARIZED_BY = "SUMMARIZED_BY"
    PARENT_RELEASE = "PARENT_RELEASE"
    VALID_FROM = "VALID_FROM"
    SUPERSEDED_BY = "SUPERSEDED_BY"
    # 兜底：只作候选召回边，不参与强因果/论证推理
    RELATED_TO = "RELATED_TO"


class AssertionMode(StrEnum):
    BOOK_ASSERTED = "BOOK_ASSERTED"
    SYSTEM_DERIVED = "SYSTEM_DERIVED"
    LLM_INFERRED = "LLM_INFERRED"
    EXTERNAL_PRIOR = "EXTERNAL_PRIOR"


class FactStatus(StrEnum):
    # 构建生命周期（白皮书 §6.7）
    CANDIDATE = "candidate"
    VALIDATED = "validated"
    ACCEPTED = "accepted"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"
    MERGED = "merged"
    PUBLISHED = "published"
    # 连载事实生命周期（白皮书 §4.2）
    OBSERVED = "observed"
    CLAIMED = "claimed"
    HYPOTHESIZED = "hypothesized"
    CONFIRMED = "confirmed"
    CONTRADICTED = "contradicted"
    REVISED = "revised"
    SUPERSEDED = "superseded"
    UNRESOLVED = "unresolved"


class RetrievalMode(StrEnum):
    LOCAL = "LOCAL"
    PATH = "PATH"
    GLOBAL = "GLOBAL"
    ANALYTICAL = "ANALYTICAL"


class DocumentForm(StrEnum):
    FICTION = "FICTION"
    NONFICTION_BOOK = "NONFICTION_BOOK"
    TEXTBOOK = "TEXTBOOK"
    SCHOLARLY_MONOGRAPH = "SCHOLARLY_MONOGRAPH"
    RESEARCH_PAPER = "RESEARCH_PAPER"
    REVIEW_PAPER = "REVIEW_PAPER"
    THESIS = "THESIS"
    PROCEEDINGS = "PROCEEDINGS"
    EDITED_VOLUME = "EDITED_VOLUME"
    PAPER_COLLECTION = "PAPER_COLLECTION"
    REFERENCE_WORK = "REFERENCE_WORK"


class DiscourseMode(StrEnum):
    NARRATIVE = "narrative"
    CONCEPTUAL = "conceptual"
    ARGUMENTATIVE = "argumentative"
    EMPIRICAL = "empirical"
    LITERATURE_REVIEW = "literature_review"
    METHODOLOGICAL = "methodological"
    HISTORICAL = "historical"
    PROCEDURAL = "procedural"
    EXAMPLE_DRIVEN = "example_driven"


class GraphPatchOp(StrEnum):
    """GraphPatch 操作白名单（核心规格 §8）。"""

    MERGE_NODES = "merge_nodes"
    SPLIT_NODE = "split_node"
    RETYPE_NODE = "retype_node"
    ADD_EDGE = "add_edge"
    REJECT_EDGE = "reject_edge"
    SUPERSEDE = "supersede"
    REQUEST_EVIDENCE = "request_evidence"
