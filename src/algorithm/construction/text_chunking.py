"""语义分块：700-1200 token、边界优先级与场景信号（白皮书 §6.5）。

边界优先级：章节 > 场景/论证单元 > 段落 > 句子 > Token 长度。
- 分块只在单元边界发生：段落边界优先；超长段落退化到句子边界。
- 场景/论证信号（时间转换、话语标记、对话/叙述切换、可选 embedding 突变）
  作为边界打分，在目标窗口内选得分最高的切点。
- chunk 之间不重叠（避免重复抽取计费），跨界上下文由 left/right 补充窗口承担。
"""

import hashlib
import re
from dataclasses import dataclass

import tiktoken

from algorithm.common.models import ParsedChapter, ParsedDocument, TextChunk

_ENCODER = tiktoken.get_encoding("cl100k_base")

TARGET_MIN_TOKENS = 700
TARGET_MAX_TOKENS = 1200
CONTEXT_TOKENS = 200  # 前后补充窗口（150-300 区间取中值）
_TAIL_MERGE_TOKENS = 200  # 章节末尾碎块并入前一 chunk 的阈值

# 场景转换信号：时间/地点跳转的常见开头
_SCENE_MARKERS = (
    "多年以后", "多年以前", "几年后", "几个月后", "一个月后", "几天后", "数日后",
    "次日", "第二天", "当天夜里", "那天夜里", "当晚", "翌日", "清晨", "黄昏时分",
    "与此同时", "在此期间", "后来", "从那以后", "自那以后", "不久之后",
)
# 论证结构信号：论述类文本的单元起始
_DISCOURSE_MARKERS = (
    "因此", "所以", "然而", "但是", "综上", "总之", "由此可见", "换言之",
    "首先", "其次", "再次", "最后", "另一方面", "进一步说", "例如", "譬如",
)
_DIALOGUE_OPENERS = ('"', "“", "「", "『", "—", "－")

_SENTENCE_END = re.compile(r'([。！？!?…]+["”」』]?)')


@dataclass
class _Unit:
    """分块的最小单元：完整段落，或超长段落切出的句子组。"""

    text: str
    char_start: int
    char_end: int
    paragraph_id: str
    tokens: int
    is_paragraph_start: bool  # 是否段落首单元（段落边界才能享受场景/论证加分）


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


def split_sentences(text: str) -> list[str]:
    """中文句子切分，保留句末标点与收尾引号。"""
    parts = _SENTENCE_END.split(text)
    sentences: list[str] = []
    for i in range(0, len(parts) - 1, 2):
        sentences.append(parts[i] + parts[i + 1])
    if parts[-1]:
        sentences.append(parts[-1])
    return [s for s in sentences if s]


def _is_dialogue(text: str) -> bool:
    return text.startswith(_DIALOGUE_OPENERS)


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return 1.0 - dot / (norm_a * norm_b)


def _boundary_score(
    prev: _Unit,
    nxt: _Unit,
    prev_emb: list[float] | None,
    next_emb: list[float] | None,
) -> float:
    """单元 prev 与 nxt 之间作为切点的得分。"""
    if not nxt.is_paragraph_start:
        return 0.2  # 句内边界：最后手段
    score = 1.0  # 段落边界基础分
    head = nxt.text[:12]
    if any(head.startswith(m) for m in _SCENE_MARKERS):
        score += 1.5
    if any(head.startswith(m) for m in _DISCOURSE_MARKERS):
        score += 1.0
    if _is_dialogue(prev.text) != _is_dialogue(nxt.text):
        score += 0.3  # 对话/叙述切换
    if prev_emb is not None and next_emb is not None:
        score += 2.0 * _cosine_distance(prev_emb, next_emb)  # embedding 突变
    return score


_SECONDARY_PUNCT = re.compile(r"([，、；：,;:])")


def _split_oversized_sentence(sentence: str, limit_tokens: int) -> list[str]:
    """无句号长句（独白/意识流）按次级标点切组；完全无标点时按固定字符窗兜底。"""
    parts = _SECONDARY_PUNCT.split(sentence)
    pieces: list[str] = []
    for i in range(0, len(parts) - 1, 2):
        pieces.append(parts[i] + parts[i + 1])
    if parts[-1]:
        pieces.append(parts[-1])
    if len(pieces) <= 1:  # 无任何次级标点：按字符窗硬切
        window = max(1, limit_tokens)  # 中文 1 token ≈ 1-2 字符，窗口取 limit 字符偏保守
        return [sentence[i : i + window] for i in range(0, len(sentence), window)]
    groups: list[str] = []
    buffer = ""
    buffer_tokens = 0
    for piece in pieces:
        t = count_tokens(piece)
        if buffer and buffer_tokens + t > limit_tokens:
            groups.append(buffer)
            buffer, buffer_tokens = "", 0
        buffer += piece
        buffer_tokens += t
    if buffer:
        groups.append(buffer)
    return groups


def _build_units(chapter: ParsedChapter, target_max: int) -> list[_Unit]:
    """统一切到句子粒度。段落优先级由边界打分保证（段落边界 ≥1.0，句内 0.2），
    避免大段落（接近预算上限）迫使切点早产；超长无句号句子降级到次级标点。"""
    # 切片上限须远小于 (target_max - target_min)，否则大切片会迫使切点早产
    sentence_limit = max(50, min(200, target_max // 4))
    units: list[_Unit] = []
    for para in chapter.paragraphs:
        offset = para.char_start
        for i, sentence in enumerate(split_sentences(para.text)):
            pieces = (
                _split_oversized_sentence(sentence, sentence_limit)
                if count_tokens(sentence) > sentence_limit
                else [sentence]
            )
            for j, piece in enumerate(pieces):
                units.append(
                    _Unit(
                        piece,
                        offset,
                        offset + len(piece),
                        para.id,
                        count_tokens(piece),
                        is_paragraph_start=(i == 0 and j == 0),
                    )
                )
                offset += len(piece)
    return units


def _group_tokens(units: list[_Unit]) -> int:
    """单元组的预算口径：含段落间 '\\n' 连接符（每个约 1 token）。"""
    total = 0
    for k, unit in enumerate(units):
        total += unit.tokens + (1 if k > 0 and unit.is_paragraph_start else 0)
    return total


def _trim_to_tokens(text: str, limit: int, from_tail: bool) -> str:
    """按句子边界把文本裁剪到 limit token 以内（取尾部或头部）。"""
    sentences = split_sentences(text) or [text]
    if from_tail:
        sentences = list(reversed(sentences))
    kept: list[str] = []
    total = 0
    for sentence in sentences:
        t = count_tokens(sentence)
        if total + t > limit and kept:
            break
        kept.append(sentence)
        total += t
        if total >= limit:
            break
    if from_tail:
        kept.reverse()
    return "".join(kept)


def chunk_chapter(
    chapter: ParsedChapter,
    target_min: int = TARGET_MIN_TOKENS,
    target_max: int = TARGET_MAX_TOKENS,
    context_tokens: int = CONTEXT_TOKENS,
    paragraph_embeddings: dict[str, list[float]] | None = None,
) -> list[TextChunk]:
    """把章节切成 chunk。paragraph_embeddings（段落 id → 向量）可选，
    提供时 embedding 突变参与边界打分（场景切分的 change-point 信号）。"""
    units = _build_units(chapter, target_max)
    if not units:
        return []
    full_text = chapter.full_text()
    embeddings = paragraph_embeddings or {}

    # 切点选择：累计达到 target_min 后开始记录候选边界，
    # 超过 target_max 前在得分最高处切断（平分取靠后者，最大化填充）
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    current_tokens = 0
    best_idx: int | None = None  # current 内的切点位置（其后切断）
    best_score = -1.0

    for i, unit in enumerate(units):
        separator = 1 if current and unit.is_paragraph_start else 0  # 段落间 '\n'
        if current and current_tokens + separator + unit.tokens > target_max:
            cut = best_idx if best_idx is not None else len(current) - 1
            groups.append(current[: cut + 1])
            current = current[cut + 1 :]
            current_tokens = _group_tokens(current)
            best_idx, best_score = None, -1.0
            separator = 1 if current and unit.is_paragraph_start else 0
        current.append(unit)
        current_tokens += unit.tokens + separator
        if current_tokens >= target_min and i + 1 < len(units):
            nxt = units[i + 1]
            score = _boundary_score(
                unit, nxt, embeddings.get(unit.paragraph_id), embeddings.get(nxt.paragraph_id)
            )
            if score >= best_score:
                best_score = score
                best_idx = len(current) - 1
    if current:
        tail_tokens = _group_tokens(current)
        if (
            groups
            and tail_tokens < _TAIL_MERGE_TOKENS
            and _group_tokens(groups[-1]) + 1 + tail_tokens <= target_max
        ):
            groups[-1].extend(current)  # 章节末尾碎块并入前一块（不突破预算）
        else:
            groups.append(current)

    chunks: list[TextChunk] = []
    for index, group in enumerate(groups):
        char_start, char_end = group[0].char_start, group[-1].char_end
        text = full_text[char_start:char_end]
        paragraph_ids = list(dict.fromkeys(u.paragraph_id for u in group))
        chunks.append(
            TextChunk(
                id=f"{chapter.id}_k{index:03d}",
                chapter_id=chapter.id,
                index=index,
                text=text,
                token_count=count_tokens(text),
                char_start=char_start,
                char_end=char_end,
                paragraph_ids=paragraph_ids,
                span_ids=[f"span_{pid}" for pid in paragraph_ids],
                chunk_hash="sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32],
            )
        )

    # 回填前后补充窗口（不计入 chunk 文本与证据范围）
    with_context: list[TextChunk] = []
    for i, chunk in enumerate(chunks):
        left = _trim_to_tokens(chunks[i - 1].text, context_tokens, from_tail=True) if i > 0 else ""
        right = (
            _trim_to_tokens(chunks[i + 1].text, context_tokens, from_tail=False)
            if i + 1 < len(chunks)
            else ""
        )
        with_context.append(chunk.model_copy(update={"left_context": left, "right_context": right}))
    return with_context


def chunk_document(
    doc: ParsedDocument,
    target_min: int = TARGET_MIN_TOKENS,
    target_max: int = TARGET_MAX_TOKENS,
    context_tokens: int = CONTEXT_TOKENS,
    paragraph_embeddings: dict[str, list[float]] | None = None,
) -> list[TextChunk]:
    """对正文章节分块（前置/后置内容不参与抽取）。"""
    chunks: list[TextChunk] = []
    for chapter in doc.body_chapters():
        chunks.extend(
            chunk_chapter(
                chapter,
                target_min=target_min,
                target_max=target_max,
                context_tokens=context_tokens,
                paragraph_embeddings=paragraph_embeddings,
            )
        )
    return chunks
