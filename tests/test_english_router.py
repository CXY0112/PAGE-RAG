from algorithm.common.enums import RetrievalMode
from algorithm.query.english_router import route_english
from algorithm.query.router import route


def test_canonical_english_global_route():
    decision = route_english("Across the book, how does deterrence function as a unifying idea?")
    assert decision.intent == "global"
    assert decision.mode == RetrievalMode.GLOBAL
    assert not decision.use_path


def test_canonical_english_relational_route():
    decision = route_english("How does cloning relate to Walter Benjamin?")
    assert decision.intent == "relational"
    assert decision.use_path
    assert not decision.use_reranker


def test_default_router_dispatches_english_to_the_canonical_rules():
    decision = route("What is the relationship between Macondo and modernity?")
    assert decision.intent == "relational"
    assert decision.use_path
    assert decision.use_reranker


def test_default_router_retains_chinese_compatibility():
    decision = route("这本书的整体主题是什么？")
    assert decision.intent == "global"
    assert decision.mode == RetrievalMode.GLOBAL
