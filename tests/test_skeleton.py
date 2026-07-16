"""M0 骨架测试：包可导入、配置可加载、核心依赖可用。"""

import importlib

import pytest

PACKAGES = [
    "algorithm.common.models",
    "algorithm.common.enums",
    "algorithm.common.scoring",
    "algorithm.common.exceptions",
    "algorithm.construction.pipeline",
    "algorithm.query.pipeline",
    "algorithm.evaluation.provider_compatibility",
    "infrastructure.config",
    "infrastructure.neo4j.repository",
    "infrastructure.llm.base",
    "infrastructure.llm.registry",
    "application.build_graph",
    "application.ask_question",
    "application.update_graph",
]


@pytest.mark.parametrize("module", PACKAGES)
def test_module_importable(module: str) -> None:
    importlib.import_module(module)


def test_settings_load_with_defaults() -> None:
    from infrastructure.config import Settings

    s = Settings(_env_file=None)
    assert s.neo4j_uri.startswith("bolt://")
    assert s.default_provider in ("openai_compat", "local")


def test_tiktoken_counts_chinese() -> None:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    assert len(enc.encode("机会成本是放弃的最佳替代方案的价值")) > 0
