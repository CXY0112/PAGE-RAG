"""证据约束回答：只依据证据、关键结论附引用、不足拒答（核心规格 §4.3 / 白皮书 §11.4）。

防幻引：模型返回的引用编号经程序校验，不在证据集合内的引用一律剔除。
"""

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from algorithm.common.exceptions import StructuredOutputError
from algorithm.common.language import slot
from algorithm.query.context_budget import (
    EVIDENCE_TOKEN_RESERVE,
    EVIDENCE_TOKENS_PER_SPAN,
    HINT_TOKEN_BUDGET,
    HISTORY_TOKEN_BUDGET,
    PROMPT_TOKEN_BUDGET,
    QUESTION_TOKEN_LIMIT,
    count_prompt_tokens,
    select_recent_history,
    truncate_tokens,
)
from algorithm.query.evidence_grounding import GroundedEvidence
from infrastructure.llm.base import ChatModel, Message

# 语言槽（zh 保持原文逐字，en 新增）。拒答文案直接返回给用户。
_REFUSAL = {
    "zh": "根据当前图谱中的证据，无法回答这个问题。",
    "en": "Based on the available evidence, this question cannot be answered.",
}


class AnswerOutput(BaseModel):
    answer: str = Field(description="带 [n] 引用标注的回答")
    citations: list[int] = Field(default_factory=list, description="实际使用的证据编号")
    # 默认 False：大模型偶发漏该字段（实测 3 次重试都漏）会硬崩；缺省保守降级为拒答
    sufficient: bool = Field(default=False, description="证据是否足以回答问题")


@dataclass
class Answer:
    text: str
    sufficient: bool
    citations: list[int] = field(default_factory=list)  # 已经过防幻引校验
    invalid_citations: list[int] = field(default_factory=list)
    external: bool = False  # P2.3：回答是否动用了书外知识/联网（开放兜底）
    notice: str = ""  # 面向用户的提示（如格④软保证警示）


_SYSTEM = {
    "zh": (
        "你是基于证据的问答助手。规则：\n"
        "1. 只能依据「证据片段」回答，禁止使用任何外部知识（即使你知道答案）；\n"
        "2. 答案中每个关键结论都必须标注证据编号，格式 [1] 或 [1][2]；\n"
        "3. citations 字段列出实际使用的编号；\n"
        "4. 证据不足以回答时 sufficient=false，并在 answer 中说明缺少什么信息；\n"
        "5. 证据之间有冲突时如实呈现冲突，不要擅自裁决；\n"
        "6. 「图谱关系线索」只是导航提示，结论必须落在证据片段上。"
    ),
    "en": (
        "You are an evidence-grounded QA assistant. Rules:\n"
        "1. Answer ONLY from the EVIDENCE passages; never use outside knowledge "
        "(even if you know the answer);\n"
        "2. Mark every key claim with its evidence number(s), formatted [1] or [1][2];\n"
        "3. List the numbers you actually used in the citations field;\n"
        "4. If the evidence is insufficient, set sufficient=false and state in answer what "
        "information is missing;\n"
        "5. If the evidence conflicts, present the conflict faithfully; do not adjudicate;\n"
        "6. The 'graph relation hints' are navigation only — conclusions must rest on the "
        "evidence passages.\n"
        "Write the answer in English."
    ),
}
_UNCONSTRAINED_SYSTEM = {
    "zh": (
        "你是通用问答助手。『证据片段』和『图谱关系线索』只是可选上下文，不构成知识边界。"
        "你可以使用自身知识并进行合理推断；不要仅因证据缺失或不足而拒答。"
        "尽量给出最合理、完整的实质性回答。给出实质性回答时 sufficient=true。"
        "引用是可选的；只可引用下方真实存在的证据编号，绝不能编造引用。"
    ),
    "en": (
        "You are a general QA assistant. The EVIDENCE passages and GRAPH RELATION HINTS "
        "are optional context, not a knowledge boundary. You MAY use your own knowledge and "
        "make reasonable inferences beyond them. Do not refuse merely because evidence is "
        "missing or insufficient. Give the most plausible substantive answer you can and set "
        "sufficient=true when you do. Citations are optional; cite only supplied evidence "
        "numbers and never invent citation numbers. Write the answer in English."
    ),
}
_USER_TMPL = {
    "zh": "问题：{q}\n\n图谱关系线索：\n{hints}\n\n证据片段：\n{ev}",
    "en": "QUESTION: {q}\n\nGRAPH RELATION HINTS:\n{hints}\n\nEVIDENCE PASSAGES:\n{ev}",
}
_NONE_HINT = {"zh": "（无）", "en": "(none)"}


def _message_tokens(messages: list[Message]) -> int:
    return sum(count_prompt_tokens(message.content) + 4 for message in messages)


def _bounded_hints(graph_hints: list[str], budget: int, language: str) -> str:
    lines: list[str] = []
    used = 0
    for hint in graph_hints:
        line = f"- {hint}"
        remaining = budget - used
        if remaining <= 0:
            break
        clipped = truncate_tokens(line, remaining)
        if not clipped:
            break
        lines.append(clipped)
        used += count_prompt_tokens(clipped)
    return "\n".join(lines) or _NONE_HINT[language]


def _bounded_evidence(evidence: list[GroundedEvidence], budget: int, language: str) -> str:
    lines: list[str] = []
    used = 0
    for item in evidence:
        prefix = f"[{item.citation_id}] ({item.span.chapter_id}) "
        prefix_tokens = count_prompt_tokens(prefix)
        remaining = budget - used
        if remaining <= prefix_tokens:
            break
        passage = truncate_tokens(
            item.span.evidence_text,
            min(EVIDENCE_TOKENS_PER_SPAN, remaining - prefix_tokens),
        )
        if not passage:
            break
        line = prefix + passage
        lines.append(line)
        used += count_prompt_tokens(line)
    return "\n".join(lines) or ("（无）" if language == "zh" else "(none)")


def _build_messages(
    question: str,
    evidence: list[GroundedEvidence],
    graph_hints: list[str],
    language: str = "zh",
    *,
    disable_evidence_constraint: bool = False,
    conversation_history: list[Message] | None = None,
) -> list[Message]:
    lang = language if language in _SYSTEM else "zh"
    system = _UNCONSTRAINED_SYSTEM[lang] if disable_evidence_constraint else _SYSTEM[lang]
    bounded_question = truncate_tokens(question, QUESTION_TOKEN_LIMIT)
    base_user = _USER_TMPL[lang].format(
        q=bounded_question,
        hints=_NONE_HINT[lang],
        ev="（无）" if lang == "zh" else "(none)",
    )
    remaining = max(PROMPT_TOKEN_BUDGET - _message_tokens([
        Message(role="system", content=system), Message(role="user", content=base_user),
    ]), 0)

    # Evidence receives a reserved floor. Recent dialogue is useful for follow-ups,
    # but it must never crowd out the book passages that ground the answer.
    history = select_recent_history(
        conversation_history,
        min(HISTORY_TOKEN_BUDGET, max(remaining - EVIDENCE_TOKEN_RESERVE, 0)),
    )
    history_tokens = _message_tokens(history)
    hint_budget = min(
        HINT_TOKEN_BUDGET,
        max(remaining - history_tokens - EVIDENCE_TOKEN_RESERVE, 0),
    )
    hints_block = _bounded_hints(graph_hints, hint_budget, lang)
    evidence_budget = max(
        remaining - history_tokens - count_prompt_tokens(hints_block),
        0,
    )
    evidence_block = _bounded_evidence(evidence, evidence_budget, lang)
    user = _USER_TMPL[lang].format(q=bounded_question, hints=hints_block, ev=evidence_block)
    messages = [Message(role="system", content=system), *history, Message(role="user", content=user)]

    # Formatting overhead can exceed the estimate by a few tokens. Trim the final
    # evidence block once more so every model request obeys the hard input budget.
    excess = _message_tokens(messages) - PROMPT_TOKEN_BUDGET
    if excess > 0:
        evidence_block = truncate_tokens(evidence_block, max(count_prompt_tokens(evidence_block) - excess, 0))
        user = _USER_TMPL[lang].format(q=bounded_question, hints=hints_block, ev=evidence_block)
        messages = [Message(role="system", content=system), *history, Message(role="user", content=user)]
    return messages


async def generate_answer(
    question: str,
    evidence: list[GroundedEvidence],
    graph_hints: list[str],
    chat: ChatModel,
    language: str = "zh",
    disable_evidence_constraint: bool = False,
    conversation_history: list[Message] | None = None,
) -> Answer:
    if not evidence and not disable_evidence_constraint:
        return Answer(text=slot(_REFUSAL, language), sufficient=False)

    try:
        response = await chat.generate(
            _build_messages(
                question,
                evidence,
                graph_hints,
                language,
                disable_evidence_constraint=disable_evidence_constraint,
                conversation_history=conversation_history,
            ),
            response_schema=AnswerOutput,
            temperature=0.1,
            max_tokens=24576,  # thinking token 计入输出预算；难题长推理实测可烧穿 16384
        )
    except StructuredOutputError as exc:
        # thinking 预算耗尽：降级为拒答而非硬异常丢题，保证评测可比与线上稳健
        if exc.truncated:
            return Answer(text=slot(_REFUSAL, language), sufficient=False)
        raise
    out: AnswerOutput = response.parsed

    valid_ids = {e.citation_id for e in evidence}
    citations = [c for c in out.citations if c in valid_ids]
    invalid = [c for c in out.citations if c not in valid_ids]
    if not out.sufficient:
        return Answer(text=out.answer or slot(_REFUSAL, language), sufficient=False, citations=citations, invalid_citations=invalid)
    return Answer(text=out.answer, sufficient=True, citations=citations, invalid_citations=invalid)
