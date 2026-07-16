"""规则路由（P1.2-④）：按问句类型决定在地板之上叠哪种图证据增量。

原则（开发计划 2026-06-16）：召回地板（passage）始终在线；路由只控制**加法增量**——
- 关系/多跳问句 → 启用 path（连接证据）；
- 事实/属性问句 → 启用 reranker（精排）。
路由器是会误分类的分类器，但它只决定"要不要叠加"，误判最坏退回纯地板（仍是 80% 基线），
不会伤召回下限。规则版零成本先行，学习型路由（sklearn / 小模型）留待 P1.5。
"""

import re
from dataclasses import dataclass

from algorithm.common.enums import RetrievalMode
from algorithm.common.language import detect_language

# 全局/主题：答案是跨全书的归纳，非某处局部——GLOBAL（社区摘要综合）主场
_GLOBAL = (
    "主题", "概览", "整体", "总体", "世代", "几代", "反复出现", "贯穿",
    "演变", "变迁", "兴衰", "宿命", "共同", "经历了哪些", "哪些阶段", "哪些重大",
)
# 关系/多跳：问连接、因果、机制——path 的主场
_RELATIONAL = (
    "关系", "为什么", "为何", "因为", "导致", "起因", "原因",
    "如何", "怎么", "怎样", "之间", "和谁", "跟谁", "与谁",
)
# 事实/属性：问具体值、单点事实——reranker 精排的主场
_FACTOID = ("是什么", "多少", "几", "哪", "谁", "什么时候", "何时", "什么东西", "叫什么")

_GLOBAL_PATTERN = re.compile("|".join(map(re.escape, _GLOBAL)))
_REL_PATTERN = re.compile("|".join(map(re.escape, _RELATIONAL)))
_FACT_PATTERN = re.compile("|".join(map(re.escape, _FACTOID)))


@dataclass
class RouteDecision:
    intent: str  # global / relational / factoid / default
    use_path: bool
    use_reranker: bool
    mode: RetrievalMode = RetrievalMode.LOCAL  # P1.6e：global 题升级到 GLOBAL 模式


def route_chinese(question: str) -> RouteDecision:
    """Compatibility router for Chinese queries."""
    if _GLOBAL_PATTERN.search(question):
        return RouteDecision("global", use_path=False, use_reranker=False, mode=RetrievalMode.GLOBAL)
    relational = bool(_REL_PATTERN.search(question))
    factoid = bool(_FACT_PATTERN.search(question))
    if relational:
        # 关系优先：叠 path；事实信号同时存在时也保留 reranker 精排
        return RouteDecision("relational", use_path=True, use_reranker=factoid)
    if factoid:
        return RouteDecision("factoid", use_path=False, use_reranker=True)
    return RouteDecision("default", use_path=False, use_reranker=False)


def route(question: str) -> RouteDecision:
    """Select the canonical English router for English inputs, otherwise use Chinese rules."""
    if detect_language(question) == "en":
        from algorithm.query.english_router import route_english

        return route_english(question)
    return route_chinese(question)
