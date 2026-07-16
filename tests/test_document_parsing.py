"""M3：EPUB/TXT 解析测试。结构断言用《百年孤独》真实文件（缺失时跳过）。

该书是典型脏数据样本：EPUB 为 calibre 转制（TOC 锚点错误、正文无章节标题、
一文件一章、文末有目录页），TXT 正文无标题且文末带目录列表。
"""

from pathlib import Path

import pytest

from algorithm.construction.document_parsing import (
    build_paragraph_spans,
    is_chapter_heading,
    normalize_text,
    parse_document,
    parse_pdf,
    parse_report,
    suppress_toc_runs,
)

BOOK_DIR = Path("测试用例")
TXT = BOOK_DIR / "One Hundred Years of Solitude.txt"
EPUB = BOOK_DIR / "One Hundred Years of Solitude_cn.epub"
PDF_TEXT = BOOK_DIR / "非暴力沟通.pdf"      # 文本型 PDF
PDF_SCAN = BOOK_DIR / "符号学原理.pdf"      # 扫描/图像 PDF


def test_pdf_text_parses():
    if not PDF_TEXT.exists():
        pytest.skip("测试书目 文本型 PDF 不存在")
    doc = parse_document(PDF_TEXT, "nvc")
    assert doc.source_format == "pdf"
    body = doc.body_chapters()
    assert body and sum(len(c.paragraphs) for c in body) > 100  # 提取到实质正文
    rep = parse_report(doc)
    assert rep["body_coverage"] > 0.8 and not rep["empty_chapters"]
    spans = build_paragraph_spans(body[0])
    assert spans and spans[0].epub_cfi.startswith("pdf:p")  # page 伪定位


def test_pdf_scanned_detected_ocr_off_raises():
    # ocr=False 时扫描件应报错（默认 ocr=True 会自动 OCR，跑 115 页太慢，单测只验检测）
    if not PDF_SCAN.exists():
        pytest.skip("测试书目 扫描 PDF 不存在")
    with pytest.raises(ValueError, match="OCR"):
        parse_pdf(PDF_SCAN, "scan", ocr=False)

# 注意：NFKC 清洗会把全角标点折叠为半角，断言统一用规范化后的形式
OPENING = normalize_text("多年以后，面对行刑队")


def test_heading_detection():
    assert is_chapter_heading("第1章")
    assert is_chapter_heading("第十二回")
    assert is_chapter_heading("第3节 机会成本")
    assert not is_chapter_heading("第二天早上他离开了家")  # 正文以"第"开头
    assert not is_chapter_heading("多年以后，面对行刑队，奥雷里亚诺·布恩迪亚上校将会回想起")
    assert not is_chapter_heading("")


def test_normalize_text():
    assert normalize_text("你好　 世界\n") == "你好 世界"
    assert normalize_text("ｆｕｌｌ－ｗｉｄｔｈ") == "full-width"


def test_suppress_toc_runs():
    blocks = [("正文段落" * 10, None)] + [(f"第{i}章", None) for i in range(1, 21)]
    cleaned = suppress_toc_runs(blocks)
    assert len(cleaned) == 1  # 20 连标题被识别为目录列表剔除
    # 单独出现的标题保留
    sparse = [("第1章", None), ("正文" * 50, None), ("第2章", None), ("正文" * 50, None)]
    assert suppress_toc_runs(sparse) == sparse


def test_unsupported_format_rejected(tmp_path):
    f = tmp_path / "x.docx"
    f.write_bytes(b"PK")
    with pytest.raises(ValueError, match="不支持的格式"):
        parse_document(f, "w1")


def test_txt_with_headings_splits_chapters(tmp_path):
    content = "书名页\n\n第1章 起源\n" + "甲" * 200 + "\n第2章 发展\n" + "乙" * 200
    f = tmp_path / "demo.txt"
    f.write_text(content, encoding="utf-8")
    doc = parse_document(f, "demo")
    body = doc.body_chapters()
    assert [c.title for c in body] == ["第1章 起源", "第2章 发展"]
    assert doc.chapters[0].is_front_matter


@pytest.fixture(scope="module")
def txt_doc():
    if not TXT.exists():
        pytest.skip("测试书目 txt 不存在")
    return parse_document(TXT, "solitude_txt")


@pytest.fixture(scope="module")
def epub_doc():
    if not EPUB.exists():
        pytest.skip("测试书目 epub 不存在")
    return parse_document(EPUB, "solitude_epub")


def test_txt_fallback_single_body_chapter(txt_doc):
    """该 txt 无正文标题：目录列表被剔除，正文为单章，版权页归前置。"""
    body = txt_doc.body_chapters()
    assert len(body) == 1
    assert body[0].title == "正文"
    assert OPENING in body[0].full_text()
    assert txt_doc.chapters[0].is_front_matter
    assert "版权所有" in txt_doc.chapters[0].full_text()


def test_epub_twenty_chapters_from_files(epub_doc):
    """EPUB 无正文标题：按实质性文件成章，章题来自 TOC。"""
    body = epub_doc.body_chapters()
    assert len(body) == 20
    assert body[0].title == "第1章"
    assert body[-1].title == "第20章"
    assert OPENING in body[0].full_text()
    assert epub_doc.author is not None
    # 募捐页/制作说明/目录页归后置内容，不进正文
    titles = [c.title for c in epub_doc.chapters]
    assert "后置内容" in titles


def test_txt_epub_body_volume_alignment(txt_doc, epub_doc):
    """同一本书两种格式的正文总量应接近（容差 10%）。"""
    lt = sum(len(c.full_text()) for c in txt_doc.body_chapters())
    le = sum(len(c.full_text()) for c in epub_doc.body_chapters())
    assert abs(lt - le) / max(lt, le) < 0.10, f"txt={lt} epub={le}"


def test_paragraph_offsets_reconstruct_chapter(epub_doc):
    chapter = epub_doc.body_chapters()[0]
    assert chapter.paragraphs
    full = chapter.full_text()
    for para in chapter.paragraphs:
        assert full[para.char_start : para.char_end] == para.text


def test_paragraph_hash_is_stable(epub_doc):
    again = parse_document(EPUB, "solitude_epub")
    first = {p.id: p.text_hash for p in epub_doc.body_chapters()[0].paragraphs}
    second = {p.id: p.text_hash for p in again.body_chapters()[0].paragraphs}
    assert first == second


def test_evidence_spans_roundtrip(epub_doc):
    chapter = epub_doc.body_chapters()[0]
    spans = build_paragraph_spans(chapter)
    assert len(spans) == len(chapter.paragraphs)
    full = chapter.full_text()
    for span in spans:
        assert full[span.char_start : span.char_end] == span.evidence_text


def test_parse_report_gates(txt_doc, epub_doc):
    rt = parse_report(txt_doc)
    re_ = parse_report(epub_doc)
    assert rt["body_chapters"] == 1
    assert re_["body_chapters"] == 20
    assert rt["body_coverage"] > 0.95
    assert re_["body_coverage"] > 0.95
    assert not rt["empty_chapters"] and not re_["empty_chapters"]
