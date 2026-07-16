"""社区分层摘要（P1.6b）：每个社区 → 自然语言主题摘要，作 GLOBAL 检索底座。

GraphLance 结构层：把局部子图压成"这一簇讲了什么"的可读摘要 + 代表实体，
供 P1.6c GLOBAL 模式按问题召回相关社区、综合回答主题/全局类问题。
"""

import asyncio
from dataclasses import dataclass

from pydantic import BaseModel, Field

from infrastructure.llm.base import ChatModel, Message


class CommunitySummaryOut(BaseModel):
    # 描述中性化（不含特定语言示例）——示例语言会诱导小模型输出该语言（实测中文示例致英文图谱社区摘要漂移）
    title: str = Field(description="A short noun-phrase theme title for this cluster")
    summary: str = Field(description="A 2-4 sentence overview of the shared theme / storyline of these entities, events or concepts")
    key_entities: list[str] = Field(default_factory=list, description="The 3-6 most representative entity names")


@dataclass
class CommunitySummary:
    community_id: int
    member_count: int
    title: str
    summary: str
    key_entities: list[str]

    @property
    def text(self) -> str:
        """用于 embedding 与喂给回答模型的合并文本（标点中性，跨语言可用）。"""
        return f"{self.title}: {self.summary} (key: {', '.join(self.key_entities)})"


_SYSTEM = {
    "zh": (
        "你是文学知识图谱的社区摘要助手。给定一簇紧密关联的实体与它们之间的关系，"
        "提炼这一簇共同构成的主题/情节线。只依据给定信息，不臆造。\n"
        "输出语言：标题、概述与全部代表实体一律用中文。"
    ),
    "en": (
        "You are a community-summary assistant for a knowledge graph of long-form text. "
        "Given a tightly connected cluster of entities and their relations, distill the "
        "shared theme / storyline of this cluster. Use only the given information; do not "
        "invent.\n"
        "OUTPUT LANGUAGE: write the title, the summary, and EVERY key entity in English only. "
        "Never output any Chinese."
    ),
}
_USER_TMPL = {
    "zh": ("社区成员实体（{n} 个，按重要性列代表）：\n{ents}\n\n"
           "社区内部关系：\n{rels}\n\n请输出该社区的主题标题、2-4 句概述、3-6 个代表实体。"),
    "en": ("Community member entities ({n} total, representatives by importance):\n{ents}\n\n"
           "Relations within the community:\n{rels}\n\nOutput the cluster's theme title, "
           "a 2-4 sentence summary, and 3-6 representative entities."),
}
_NO_REL = {"zh": "（无显式关系）", "en": "(no explicit relations)"}
_ENT_SEP = {"zh": "、", "en": ", "}


def _build_prompt(community: dict, language: str = "zh") -> list[Message]:
    lang = language if language in _SYSTEM else "zh"
    ents = _ENT_SEP[lang].join(f"{e['name']}({e['kind']})" for e in community["entities"])
    rels = "\n".join(
        f"- {e['s']} —{e['rel']}{('/' + e['surf']) if e.get('surf') else ''}→ {e['t']}"
        for e in community["edges"]
    ) or _NO_REL[lang]
    user = _USER_TMPL[lang].format(n=community["member_count"], ents=ents, rels=rels)
    return [Message(role="system", content=_SYSTEM[lang]), Message(role="user", content=user)]


async def summarize_communities(
    chat: ChatModel, communities: list[dict], concurrency: int = 8, language: str = "zh"
) -> list[CommunitySummary]:
    """批量生成社区摘要（小模型并行）。失败的社区跳过不中断。"""
    sem = asyncio.Semaphore(concurrency)

    async def one(community: dict) -> CommunitySummary | None:
        async with sem:
            try:
                resp = await chat.generate(
                    _build_prompt(community, language),
                    response_schema=CommunitySummaryOut,
                    temperature=0.2,
                    max_tokens=2048,
                )
                out: CommunitySummaryOut = resp.parsed
            except Exception:
                return None
        return CommunitySummary(
            community_id=community["community_id"],
            member_count=community["member_count"],
            title=out.title,
            summary=out.summary,
            key_entities=out.key_entities,
        )

    results = await asyncio.gather(*(one(c) for c in communities))
    return [r for r in results if r is not None]
