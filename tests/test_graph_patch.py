"""P1.3 GraphPatch 裁决单测（Fake 强模型）。"""

import pytest

from algorithm.construction.graph_patch import AdjudicationOut, ProblemPacket, adjudicate
from infrastructure.llm.base import ModelResponse


class FakeChat:
    model = "fake"

    def __init__(self, by_pair: dict):
        self.by_pair = by_pair  # (a_name,b_name) -> AdjudicationOut

    async def generate(self, messages, response_schema=None, temperature=0.1, max_tokens=8192):
        # 从 user 消息里抓两个实体名做查表（简化）
        content = messages[-1].content
        for (a, b), out in self.by_pair.items():
            if a in content and b in content:
                return ModelResponse(content=out.model_dump_json(), parsed=out)
        raise AssertionError("未命中")


def _packet(a_name, b_name):
    return ProblemPacket(
        a_id=f"id_{a_name}", b_id=f"id_{b_name}", reason="name_containment",
        a={"name": a_name, "aliases": [], "kind": "Person", "description": None, "evidence": ["证据A"]},
        b={"name": b_name, "aliases": [], "kind": "Person", "description": None, "evidence": ["证据B"]},
    )


async def test_adjudicate_same_and_different():
    chat = FakeChat({
        ("乌尔苏拉·伊瓜兰", "乌尔苏拉"): AdjudicationOut(verdict="SAME", reason="全名与简称", confidence=0.95),
        ("上校", "上校之父"): AdjudicationOut(verdict="DIFFERENT", reason="父子同名", confidence=0.9),
    })
    out = await adjudicate(chat, [_packet("乌尔苏拉·伊瓜兰", "乌尔苏拉"), _packet("上校", "上校之父")])
    verdicts = {(d.a_name, d.b_name): d.verdict for d in out}
    assert verdicts[("乌尔苏拉·伊瓜兰", "乌尔苏拉")] == "SAME"
    assert verdicts[("上校", "上校之父")] == "DIFFERENT"


async def test_adjudicate_failure_falls_back_uncertain():
    class BoomChat:
        model = "boom"
        async def generate(self, *a, **k):
            raise RuntimeError("network")

    out = await adjudicate(BoomChat(), [_packet("甲", "乙")])
    assert out[0].verdict == "UNCERTAIN" and out[0].confidence == 0.0


def test_invalid_verdict_normalized_uncertain():
    # 非法 verdict 归一为 UNCERTAIN（在 adjudicate 内处理，这里验证 schema 容忍）
    out = AdjudicationOut(verdict="MAYBE", reason="x", confidence=0.5)
    assert out.verdict == "MAYBE"  # schema 不限制，归一在 adjudicate