"""三轴内容画像（核心规格 §4.1）：zero-shot LLM 投票自动推断
document_form / domain / discourse_mode，替换手动 `--discourse-mode`。

书级投票（P1.5 决策）：从正文均匀采样若干章，每章一次小模型结构化分类，
再投票聚合为全书画像。`discourse_modes` 喂给 `extraction.route_extractors`
驱动提取器选择；`document_form` / `domain` 暂只写 Work 节点留痕。

容错原则同抽取：单章分类失败跳过不中断；最终空集兜底，保证可用。
"""

import asyncio
import math
from collections import Counter
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from algorithm.common.enums import DiscourseMode, DocumentForm
from algorithm.common.exceptions import GraphRAGError
from algorithm.common.models import ParsedDocument
from algorithm.construction.extraction import EXTRACTORS
from infrastructure.llm.base import ChatModel, Message

# 当前已实现提取器的话语模式（其余枚举模式无提取器，分类器不应路由到）
SUPPORTED_MODES: frozenset[DiscourseMode] = frozenset(EXTRACTORS)

_DEFAULT_SAMPLE_SIZE = 8
_CHAPTER_TEXT_BUDGET = 1800  # 每章送分类器的正文上限（字符），控成本
_MAX_TOKENS = 1024
_CONCURRENCY = 8
# 票数纳入阈值：出现在 ≥30% 采样章节即纳入（多模式书取并集）
_MODE_VOTE_RATIO = 0.3


# ---------- 模型输出 Schema ----------


class ChapterProfile(BaseModel):
    """单章画像（模型结构化输出）。"""

    document_form: DocumentForm = Field(description="文献形态")
    domain: str = Field(description="学科领域，简短中文词，如 哲学 / 历史 / 计算机")
    discourse_mode: DiscourseMode = Field(description="主导话语模式")
    secondary_mode: DiscourseMode | None = Field(
        default=None, description="次要话语模式，没有则为 null"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(description="一句话判断依据")


# ---------- 聚合产物 ----------


@dataclass
class DocumentProfile:
    document_form: DocumentForm
    domain: str
    discourse_modes: list[DiscourseMode]  # 喂给 route_extractors
    mean_confidence: float
    per_chapter: list[ChapterProfile] = field(default_factory=list)
    votes: dict = field(default_factory=dict)  # 票数明细，留痕与排错

    def to_attributes(self) -> dict:
        """写入 Work 节点的可序列化画像摘要。"""
        return {
            "document_form": self.document_form.value,
            "domain": self.domain,
            "discourse_modes": [m.value for m in self.discourse_modes],
            "profile_confidence": round(self.mean_confidence, 3),
        }


# ---------- 分类执行 ----------


def _sample_chapters(chapters: list, sample_size: int) -> list:
    """从正文章节均匀采样（首/中/尾覆盖），最多 sample_size 章。"""
    if len(chapters) <= sample_size:
        return list(chapters)
    step = len(chapters) / sample_size
    idx = sorted({int(i * step) for i in range(sample_size)})
    return [chapters[i] for i in idx]


def _build_messages(title: str, text: str) -> list[Message]:
    modes = " / ".join(m.value for m in sorted(SUPPORTED_MODES))
    forms = " / ".join(f.value for f in DocumentForm)
    system = (
        "你是文献内容画像分类器。阅读给定章节正文，判断三轴画像：\n"
        f"1. document_form（文献形态，从中选一）：{forms}\n"
        "2. domain：学科领域，用一个简短中文词（如 哲学、历史、计算机、经济学）；\n"
        f"3. discourse_mode（主导话语模式，只能从这三个里选）：{modes}\n"
        "   - narrative：叙事（人物、事件、情节）；\n"
        "   - conceptual：概念阐释（定义、比较、概念体系）；\n"
        "   - argumentative：论证（提出主张并以证据支持/反驳）。\n"
        "若本章明显同时具备第二种话语模式，填入 secondary_mode，否则为 null。\n"
        "confidence 如实给出判断把握度；rationale 用一句话说明依据。"
    )
    user = f"【章节标题】{title or '（无标题）'}\n\n【正文节选】\n{text}"
    return [Message(role="system", content=system), Message(role="user", content=user)]


async def _classify_chapter(chat: ChatModel, title: str, text: str) -> ChapterProfile | None:
    """单章分类；失败返回 None（跳过不中断）。"""
    try:
        response = await chat.generate(
            _build_messages(title, text[:_CHAPTER_TEXT_BUDGET]),
            response_schema=ChapterProfile,
            temperature=0.1,
            max_tokens=_MAX_TOKENS,
        )
    except GraphRAGError:
        return None
    return response.parsed  # type: ignore[return-value]


def _aggregate(profiles: list[ChapterProfile]) -> DocumentProfile:
    """投票聚合：form/domain 取多数，discourse_modes 取票数达阈值的并集。"""
    form = Counter(p.document_form for p in profiles).most_common(1)[0][0]
    domain = Counter(p.domain.strip() for p in profiles if p.domain.strip()).most_common(1)
    domain_val = domain[0][0] if domain else "未知"

    mode_votes: Counter = Counter()
    for p in profiles:
        mode_votes[p.discourse_mode] += 1.0
        if p.secondary_mode is not None:
            mode_votes[p.secondary_mode] += 0.5
    # 只保留已实现提取器的模式
    supported_votes = {m: v for m, v in mode_votes.items() if m in SUPPORTED_MODES}

    threshold = max(1.0, math.ceil(_MODE_VOTE_RATIO * len(profiles)))
    modes = [m for m, v in supported_votes.items() if v >= threshold]
    if not modes:  # 空集兜底：取最高票支持模式，再兜底 narrative
        modes = (
            [max(supported_votes, key=supported_votes.get)]
            if supported_votes
            else [DiscourseMode.NARRATIVE]
        )
    # 按票数降序、枚举值次序稳定排序
    modes.sort(key=lambda m: (-supported_votes.get(m, 0.0), m.value))

    mean_conf = sum(p.confidence for p in profiles) / len(profiles)
    return DocumentProfile(
        document_form=form,
        domain=domain_val,
        discourse_modes=modes,
        mean_confidence=mean_conf,
        per_chapter=profiles,
        votes={
            "document_form": {f.value: c for f, c in Counter(p.document_form for p in profiles).items()},
            "discourse_mode": {m.value: v for m, v in mode_votes.items()},
            "samples": len(profiles),
        },
    )


async def profile_document(
    chat: ChatModel,
    doc: ParsedDocument,
    sample_size: int = _DEFAULT_SAMPLE_SIZE,
    concurrency: int = _CONCURRENCY,
) -> DocumentProfile:
    """书级 zero-shot 投票画像（核心规格 §4.2 流程图节点 B）。

    采样正文章节并发分类 → 投票聚合。全部采样章失败时兜底为 narrative。
    """
    chapters = _sample_chapters(doc.body_chapters(), sample_size)
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(chapter) -> ChapterProfile | None:
        async with semaphore:
            return await _classify_chapter(chat, chapter.title, chapter.full_text())

    results = await asyncio.gather(*(run_one(c) for c in chapters))
    profiles = [p for p in results if p is not None]
    if not profiles:  # 全失败兜底：narrative（最常见、且 P0 验收书形态）
        return DocumentProfile(
            document_form=DocumentForm.FICTION,
            domain="未知",
            discourse_modes=[DiscourseMode.NARRATIVE],
            mean_confidence=0.0,
            votes={"samples": 0, "note": "all_samples_failed"},
        )
    return _aggregate(profiles)
