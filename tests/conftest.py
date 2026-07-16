import pytest


@pytest.fixture(scope="session")
def neo4j_repo():
    """Neo4j 集成测试 fixture：实例不可用时跳过，结束后清理测试数据。"""
    from infrastructure.neo4j.repository import Neo4jRepository

    try:
        repo = Neo4jRepository.from_settings()
        repo.verify()
    except Exception as exc:
        pytest.skip(f"Neo4j 不可用，跳过集成测试: {exc}")
    yield repo
    repo.delete_work("_test_work")
    repo.close()
