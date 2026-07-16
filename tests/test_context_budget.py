from algorithm.common.models import EvidenceSpan
from algorithm.query.answer_generation import _SYSTEM, _build_messages
from algorithm.query.context_budget import PROMPT_TOKEN_BUDGET, count_prompt_tokens
from algorithm.query.evidence_grounding import GroundedEvidence
from infrastructure.llm.base import Message


def test_answer_prompt_keeps_recent_history_within_token_budget():
    evidence = [
        GroundedEvidence(
            index + 1,
            EvidenceSpan(
                id=f"span-{index}",
                chapter_id="book_ch001",
                paragraph_id=f"paragraph-{index}",
                char_start=0,
                char_end=20_000,
                text_hash="hash",
                evidence_text="证据内容。" * 4_000,
            ),
            [],
            ["passage_vector"],
        )
        for index in range(12)
    ]
    history = [
        Message(role=role, content=f"第 {index} 轮{role}内容。" * 300)
        for index, role in enumerate(["user", "assistant"] * 3, start=1)
    ]

    messages = _build_messages(
        "请结合前面的讨论解释这一段。" * 300,
        evidence,
        ["实体 A 与概念 B 形成关系。" * 100],
        conversation_history=history,
    )

    used = sum(count_prompt_tokens(message.content) + 4 for message in messages)
    assert used <= PROMPT_TOKEN_BUDGET
    assert messages[0].content == _SYSTEM["zh"]
    assert any(message.role == "assistant" for message in messages[1:-1])
    assert "[1]" in messages[-1].content
