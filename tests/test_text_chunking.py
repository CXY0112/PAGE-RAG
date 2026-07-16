"""M4：语义分块测试（合成用例 + 《百年孤独》真实文本）。"""

from pathlib import Path

import pytest

from algorithm.common.models import Paragraph, ParsedChapter
from algorithm.construction.document_parsing import parse_document
from algorithm.construction.text_chunking import (
    chunk_chapter,
    chunk_document,
    count_tokens,
    split_sentences,
)

EPUB = Path("测试用例") / "One Hundred Years of Solitude_cn.epub"

_SENTENCE_ENDERS = tuple('。！？!?…"”」』')


def make_chapter(texts: list[str], chapter_id: str = "demo_ch001") -> ParsedChapter:
    paragraphs = []
    offset = 0
    for i, text in enumerate(texts):
        paragraphs.append(
            Paragraph(
                id=f"{chapter_id}_p{i:04d}",
                index=i,
                text=text,
                char_start=offset,
                char_end=offset + len(text),
                text_hash="sha256:x",
            )
        )
        offset += len(text) + 1
    return ParsedChapter(id=chapter_id, index=1, title="第1章", paragraphs=paragraphs)


def test_split_sentences_keeps_punctuation():
    text = "他走了。她问：“为什么？”没有人回答……夜深了。"
    sentences = split_sentences(text)
    assert "".join(sentences) == text
    assert sentences[0] == "他走了。"
    assert any(s.endswith("”") for s in sentences)


def test_small_chapter_single_chunk():
    chapter = make_chapter(["这是一个很短的章节。" * 5])
    chunks = chunk_chapter(chapter)
    assert len(chunks) == 1
    assert chunks[0].text == chapter.full_text()
    assert chunks[0].left_context == "" and chunks[0].right_context == ""


def test_chunk_text_is_exact_slice_of_chapter():
    # 约 60 段 × ~70 token，强制产生多个 chunk
    chapter = make_chapter(["马孔多的雨季漫长而潮湿，人们在回廊下等待天晴。" * 5 for _ in range(60)])
    chunks = chunk_chapter(chapter)
    assert len(chunks) > 1
    full = chapter.full_text()
    for c in chunks:
        assert full[c.char_start : c.char_end] == c.text


def test_token_budget_and_no_mid_sentence_cut():
    chapter = make_chapter(["雨依然下个不停，没有人记得日子。" * 8 for _ in range(50)])
    chunks = chunk_chapter(chapter)
    for c in chunks[:-1]:
        assert c.token_count <= 1200
        assert c.text.rstrip().endswith(_SENTENCE_ENDERS)  # 不在句中切断
    assert all(c.token_count >= 100 for c in chunks)  # 无碎块


def test_scene_marker_attracts_boundary():
    """切点应落在场景标记段之前，而不是机械填满。"""
    filler = "他们在作坊里熔炼金属，试验各种新奇的器具，忙碌而专注。" * 5  # ~每段同长
    marker_para = "多年以后，面对行刑队，他将회想起这个下午。" .replace("회", "回")
    texts = [filler, filler, marker_para, filler, filler]
    chapter = make_chapter(texts)
    # 设定预算使得切点候选覆盖第 2/3 段边界
    chunks = chunk_chapter(chapter, target_min=200, target_max=400)
    # 某个 chunk 恰好以场景标记段开头
    assert any(c.text.startswith("多年以后") for c in chunks)


def test_oversized_paragraph_split_by_sentence():
    one_long = "他记得那个遥远的下午。" * 400  # 单段远超 1200 token
    chapter = make_chapter([one_long])
    chunks = chunk_chapter(chapter)
    assert len(chunks) > 1
    for c in chunks:
        assert c.token_count <= 1200 * 1.05
        assert c.paragraph_ids == [chapter.paragraphs[0].id]  # 同段共享 span
    # 切片重建无损
    assert "".join(c.text for c in chunks) == chapter.full_text()


def test_embedding_change_point_boost():
    """提供段落 embedding 时，语义突变处更可能成为切点。"""
    texts = ["关于冶炼与磁铁的探索记录。" * 6 for _ in range(4)]
    chapter = make_chapter(texts)
    pids = [p.id for p in chapter.paragraphs]
    # 前两段一个语义簇，后两段另一个
    emb = {pids[0]: [1.0, 0.0], pids[1]: [1.0, 0.05], pids[2]: [0.0, 1.0], pids[3]: [0.05, 1.0]}
    chunks = chunk_chapter(chapter, target_min=80, target_max=200, paragraph_embeddings=emb)
    boundaries = {c.char_start for c in chunks}
    assert chapter.paragraphs[2].char_start in boundaries  # 在语义突变处切开


def test_chunk_hash_idempotent():
    chapter = make_chapter(["奥雷里亚诺上校在作坊里打造小金鱼。" * 6 for _ in range(30)])
    first = [c.chunk_hash for c in chunk_chapter(chapter)]
    second = [c.chunk_hash for c in chunk_chapter(chapter)]
    assert first == second


def test_context_windows():
    chapter = make_chapter(["冰块在吉卜赛人的帐篷里闪闪发光。" * 8 for _ in range(40)])
    chunks = chunk_chapter(chapter)
    assert len(chunks) >= 3
    for i, c in enumerate(chunks):
        if i > 0:
            assert c.left_context and chunks[i - 1].text.endswith(c.left_context)
            assert count_tokens(c.left_context) <= 320
        if i + 1 < len(chunks):
            assert c.right_context and chunks[i + 1].text.startswith(c.right_context)


@pytest.fixture(scope="module")
def book_chunks():
    if not EPUB.exists():
        pytest.skip("测试书目 epub 不存在")
    doc = parse_document(EPUB, "solitude_epub")
    return doc, chunk_document(doc)


def test_real_book_chunking(book_chunks):
    doc, chunks = book_chunks
    assert len(chunks) > 50
    # 全部 chunk 绑定证据 span
    assert all(c.span_ids for c in chunks)
    # token 预算：非章末 chunk 落在目标区间
    per_chapter_last = {c.chapter_id: max(x.index for x in chunks if x.chapter_id == c.chapter_id) for c in chunks}
    mid_chunks = [c for c in chunks if c.index != per_chapter_last[c.chapter_id]]
    assert all(700 <= c.token_count <= 1200 for c in mid_chunks)
    # 章末尾块允许小（合并会超预算时保留），但不允许空
    assert all(c.token_count >= 50 for c in chunks)
    # 切片可定位回原文
    chapters = {c.id: c for c in doc.body_chapters()}
    for c in chunks[:20]:
        assert chapters[c.chapter_id].full_text()[c.char_start : c.char_end] == c.text
