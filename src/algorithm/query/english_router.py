"""Canonical English query router used for the paper's English-data experiments."""

import re

from algorithm.common.enums import RetrievalMode
from algorithm.query.router import RouteDecision

_GLOBAL = re.compile(
    r"\b("
    r"across (?:the )?(?:book|novel|chapters|generations)|"
    r"throughout (?:the )?(?:book|novel)|"
    r"central (?:theme|thesis|argument)|"
    r"recurring (?:theme|claim|idea|role|pattern)|"
    r"unifying (?:idea|theme)|"
    r"overall|organizing contrast|"
    r"main examples|major examples|"
    r"how does (?:the book|the novel) (?:treat|portray|characterize)|"
    r"what (?:is|are) (?:the )?(?:role|fate|arc) of"
    r")\b",
    re.IGNORECASE,
)
_RELATIONAL = re.compile(
    r"\b(why|how|relationship|relate|connect|link|cause|lead|result|"
    r"contrast|parallel|between|mechanism|because)\b",
    re.IGNORECASE,
)
_FACTOID = re.compile(
    r"\b(what|which|who|when|where|how many|how much|name|number)\b",
    re.IGNORECASE,
)


def route_english(question: str) -> RouteDecision:
    """Return the frozen rule decision used by the English book experiments."""
    if _GLOBAL.search(question):
        return RouteDecision("global", use_path=False, use_reranker=False, mode=RetrievalMode.GLOBAL)
    relational = bool(_RELATIONAL.search(question))
    factoid = bool(_FACTOID.search(question))
    if relational:
        return RouteDecision("relational", use_path=True, use_reranker=factoid)
    if factoid:
        return RouteDecision("factoid", use_path=False, use_reranker=True)
    return RouteDecision("default", use_path=False, use_reranker=False)
