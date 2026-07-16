"""Prompt-context budgeting for reader QA.

The reader keeps a short conversational thread, but retrieval evidence remains
the primary context.  This module makes that priority explicit before messages
reach the chat model.
"""

from __future__ import annotations

import tiktoken

from infrastructure.llm.base import Message

_ENCODER = tiktoken.get_encoding("cl100k_base")

PROMPT_TOKEN_BUDGET = 9_000
QUESTION_TOKEN_LIMIT = 3_000
HISTORY_TOKEN_BUDGET = 1_800
HINT_TOKEN_BUDGET = 600
EVIDENCE_TOKEN_RESERVE = 2_000
EVIDENCE_TOKENS_PER_SPAN = 700


def count_prompt_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


def truncate_tokens(text: str, limit: int) -> str:
    """Clip text at a token boundary and signal that its tail was omitted."""
    if limit <= 0:
        return ""
    encoded = _ENCODER.encode(text)
    if len(encoded) <= limit:
        return text
    if limit == 1:
        return "…"
    return _ENCODER.decode(encoded[: limit - 1]).rstrip() + " …"


def select_recent_history(history: list[Message] | None, budget: int) -> list[Message]:
    """Retain whole recent turns first, clipping only the newest oversized turn."""
    selected: list[Message] = []
    used = 0
    for message in reversed((history or [])[-6:]):
        if message.role not in {"user", "assistant"}:
            continue
        remaining = budget - used
        if remaining <= 0:
            break
        content = truncate_tokens(message.content, max(remaining - 4, 0))
        if not content:
            break
        selected.append(Message(role=message.role, content=content))
        used += count_prompt_tokens(content) + 4
        if used >= budget:
            break
    return list(reversed(selected))
