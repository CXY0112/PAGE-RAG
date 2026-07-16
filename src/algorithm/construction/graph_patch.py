"""GraphPatch（P1.3）：强模型裁决两段式构建的第二段——模糊合并候选的 SAME/DIFFERENT 裁决。

小模型高召回抽取会留下"看起来像、但不能自动判同"的实体对（百年孤独同名多代是高发区）。
对齐阶段只把它们标为 MergeCandidate 待裁决。GraphPatch 用 122B 强模型结合证据上下文
裁决：SAME（应合并）/ DIFFERENT（确为不同实体，如父子同名）/ UNCERTAIN（证据不足）。

ProblemPacket = 候选对 + 双方的名称/别名/类型/描述/若干证据原文，给模型可据以判断的上下文。
"""

import asyncio
from dataclasses import dataclass

from pydantic import BaseModel, Field

from infrastructure.llm.base import ChatModel, Message


@dataclass
class ProblemPacket:
    a_id: str
    b_id: str
    reason: str  # 候选来源：alias_overlap / name_containment / string_similarity
    a: dict  # {name, aliases, kind, description, evidence: [..]}
    b: dict


class AdjudicationOut(BaseModel):
    verdict: str = Field(description="SAME（同一实体应合并）/ DIFFERENT（不同实体）/ UNCERTAIN（证据不足）")
    reason: str = Field(description="一句话依据，须基于给定证据，不臆造")
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass
class Adjudication:
    a_id: str
    b_id: str
    verdict: str
    reason: str
    confidence: float
    a_name: str
    b_name: str


def _build_messages(packet: ProblemPacket) -> list[Message]:
    def block(e: dict) -> str:
        ev = "\n".join(f"    · {t}" for t in e.get("evidence", [])) or "    （无证据片段）"
        return (
            f"  规范名：{e['name']}（类型 {e['kind']}）\n"
            f"  别名：{'、'.join(e.get('aliases') or []) or '无'}\n"
            f"  描述：{e.get('description') or '无'}\n"
            f"  证据原文：\n{ev}"
        )

    system = (
        "你是知识图谱实体消歧裁决员。判断给定的两个实体是否指向**同一个现实对象**。"
        "注意：名字相似、甚至同名，未必是同一人——文学作品常有同名多代（如父子同名）。"
        "只依据给定证据判断，证据不足时判 UNCERTAIN，不臆造。"
    )
    user = (
        f"候选来源：{packet.reason}\n\n实体 A：\n{block(packet.a)}\n\n实体 B：\n{block(packet.b)}\n\n"
        "这两个是否为同一实体？给出 verdict / reason / confidence。"
    )
    return [Message(role="system", content=system), Message(role="user", content=user)]


async def adjudicate(
    chat: ChatModel, packets: list[ProblemPacket], concurrency: int = 4
) -> list[Adjudication]:
    """强模型批量裁决。失败的候选判 UNCERTAIN（不擅自合并）。"""
    sem = asyncio.Semaphore(concurrency)

    async def one(p: ProblemPacket) -> Adjudication:
        async with sem:
            try:
                resp = await chat.generate(
                    _build_messages(p), response_schema=AdjudicationOut,
                    temperature=0.1, max_tokens=16384,  # thinking 实测烧穿 8192（致 UNCERTAIN）
                )
                out: AdjudicationOut = resp.parsed
                v, r, c = out.verdict.strip().upper(), out.reason, out.confidence
            except Exception as exc:
                v, r, c = "UNCERTAIN", f"裁决异常: {str(exc)[:80]}", 0.0
        if v not in ("SAME", "DIFFERENT", "UNCERTAIN"):
            v = "UNCERTAIN"
        return Adjudication(p.a_id, p.b_id, v, r, c, p.a["name"], p.b["name"])

    return list(await asyncio.gather(*(one(p) for p in packets)))
