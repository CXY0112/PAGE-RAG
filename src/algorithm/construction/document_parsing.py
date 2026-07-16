"""EPUB/TXT/PDF 确定性解析：建立章节、段落、偏移与内容哈希（白皮书 §6.1）。

格式：EPUB + TXT + PDF（PDF 文本型用 PyMuPDF；扫描/图像 PDF 检测后报错，OCR 视需求）。
现实电子书常见脏数据（calibre 转制的错误
TOC 锚点、书内目录列表页、无正文章节标题），因此章节切分按以下优先级：

1. 目录列表剔除：连续 ≥3 个标题样式块视为目录页/目录列表，不作为章节边界；
2. 正文标题切分：剔除目录后正文中仍有 ≥2 个标题块时按标题切分；
3. EPUB 文件切分：无正文标题时，按"实质性文件"（最长段落 ≥150 字符或
   总量 ≥2000 字符）逐文件成章，章题在数量吻合时取自 EPUB TOC；
4. TXT 兜底：无任何标题时全文为单章"正文"，开头的短块（版权页等）归前置内容。

`is_front_matter=True` 表示非正文内容（封面、版权页、制作说明、目录页等），
不参与知识抽取。
"""

import hashlib
import re
import unicodedata
import warnings
from pathlib import Path

from algorithm.common.models import EvidenceSpan, Paragraph, ParsedChapter, ParsedDocument

# 中文章节标题：第1章 / 第十二回 / 第3节 标题，限制长度防止误判正文
_CHAPTER_PATTERN = re.compile(r"^第[0-9一二三四五六七八九十百千两〇零]+[章节卷部回篇][\s:：、.．]?\S{0,25}$")
_MAX_HEADING_LEN = 32

# 实质性内容判定：叙事/论述段落的典型长度
_SUBSTANTIAL_PARA_CHARS = 150
_SUBSTANTIAL_TOTAL_CHARS = 2000

# 视为目录列表的最小连续标题数
_TOC_RUN_MIN = 3

Block = tuple[str, str | None]  # (文本, 来源定位)


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def normalize_text(text: str) -> str:
    """Unicode NFKC + 空白归一。"""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def is_chapter_heading(line: str) -> bool:
    line = line.strip()
    return bool(line) and len(line) <= _MAX_HEADING_LEN and bool(_CHAPTER_PATTERN.match(line))


def suppress_toc_runs(blocks: list[Block]) -> list[Block]:
    """剔除连续 ≥N 个标题块组成的目录列表（书内目录页、文末目录）。"""
    result: list[Block] = []
    buffer: list[Block] = []
    for block in blocks:
        if is_chapter_heading(block[0]):
            buffer.append(block)
        else:
            if len(buffer) < _TOC_RUN_MIN:
                result.extend(buffer)
            buffer = []
            result.append(block)
    if len(buffer) < _TOC_RUN_MIN:
        result.extend(buffer)
    return result


def _make_chapter(
    work_id: str, index: int, title: str, blocks: list[Block], is_front_matter: bool
) -> ParsedChapter:
    chapter_id = f"{work_id}_ch{index:03d}"
    paragraphs: list[Paragraph] = []
    offset = 0
    for text, _src in blocks:
        para_index = len(paragraphs)
        paragraphs.append(
            Paragraph(
                id=f"{chapter_id}_p{para_index:04d}",
                index=para_index,
                text=text,
                char_start=offset,
                char_end=offset + len(text),
                text_hash=_hash(text),
            )
        )
        offset += len(text) + 1  # '\n' 连接符
    source = next((src for _t, src in blocks if src), None)
    return ParsedChapter(
        id=chapter_id,
        index=index,
        title=title,
        is_front_matter=is_front_matter,
        source=source,
        paragraphs=paragraphs,
    )


def _split_by_headings(work_id: str, blocks: list[Block]) -> list[ParsedChapter]:
    """按正文标题切分；首个标题前的内容归为前置内容。"""
    chapters: list[ParsedChapter] = []
    current_title: str | None = None
    current_blocks: list[Block] = []

    def flush() -> None:
        if current_title is None and not current_blocks:
            return
        chapters.append(
            _make_chapter(
                work_id,
                len(chapters),
                current_title if current_title else "前置内容",
                current_blocks,
                is_front_matter=current_title is None,
            )
        )

    for block in blocks:
        if is_chapter_heading(block[0]):
            flush()
            current_title = block[0].strip()
            current_blocks = []
        else:
            current_blocks.append(block)
    flush()
    return chapters


def _heading_count(blocks: list[Block]) -> int:
    return sum(1 for text, _src in blocks if is_chapter_heading(text))


def _split_txt_fallback(work_id: str, blocks: list[Block]) -> list[ParsedChapter]:
    """无标题 TXT：首个实质性段落之前的短块归前置内容，其余为单章正文。"""
    body_start = 0
    for i, (text, _src) in enumerate(blocks):
        if len(text) >= _SUBSTANTIAL_PARA_CHARS:
            body_start = i
            break
    chapters: list[ParsedChapter] = []
    if body_start > 0:
        chapters.append(_make_chapter(work_id, 0, "前置内容", blocks[:body_start], True))
    chapters.append(
        _make_chapter(work_id, len(chapters), "正文", blocks[body_start:], False)
    )
    return chapters


def parse_txt(path: str | Path, work_id: str, title: str | None = None) -> ParsedDocument:
    raw = Path(path).read_text(encoding="utf-8")
    blocks: list[Block] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        text = normalize_text(line)
        if text:
            blocks.append((text, f"txt:{line_no}"))
    blocks = suppress_toc_runs(blocks)
    if _heading_count(blocks) >= 2:
        chapters = _split_by_headings(work_id, blocks)
    else:
        chapters = _split_txt_fallback(work_id, blocks)
    return ParsedDocument(
        work_id=work_id,
        title=title or Path(path).stem,
        source_format="txt",
        chapters=chapters,
    )


def _flatten_toc_titles(toc) -> list[str]:
    titles: list[str] = []
    for entry in toc:
        if isinstance(entry, tuple) and len(entry) == 2:
            section, children = entry
            if getattr(section, "title", None):
                titles.append(section.title)
            titles.extend(_flatten_toc_titles(children))
        elif getattr(entry, "title", None):
            titles.append(entry.title)
    return titles


def _extract_file_blocks(item) -> list[Block]:
    from lxml import html as lxml_html

    tree = lxml_html.fromstring(item.get_content())
    body = tree.find("body")
    if body is None:
        return []
    blocks: list[Block] = []
    for element in body.iter("p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "li"):
        text = normalize_text(element.text_content())
        if text:
            blocks.append((text, item.get_name()))
    return blocks


def _is_substantial(blocks: list[Block]) -> bool:
    if not blocks:
        return False
    max_para = max(len(text) for text, _src in blocks)
    total = sum(len(text) for text, _src in blocks)
    return max_para >= _SUBSTANTIAL_PARA_CHARS or total >= _SUBSTANTIAL_TOTAL_CHARS


def parse_epub(path: str | Path, work_id: str) -> ParsedDocument:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from ebooklib import ITEM_DOCUMENT, epub

        book = epub.read_epub(str(path))

    meta_title = book.get_metadata("DC", "title")
    meta_creator = book.get_metadata("DC", "creator")
    title = meta_title[0][0] if meta_title else Path(path).stem
    author = meta_creator[0][0] if meta_creator else None

    # 按 spine 顺序提取各文件文本块（核心规格：spine 为主阅读顺序）
    items_by_id = {item.get_id(): item for item in book.get_items_of_type(ITEM_DOCUMENT)}
    file_blocks: list[tuple[str, list[Block]]] = []
    for spine_id, _linear in book.spine:
        item = items_by_id.get(spine_id)
        if item is not None:
            file_blocks.append((item.get_name(), suppress_toc_runs(_extract_file_blocks(item))))

    substantial_flags = [_is_substantial(blocks) for _name, blocks in file_blocks]
    if not any(substantial_flags):
        raise ValueError(f"EPUB 中未发现实质性正文内容: {path}")
    first_body = substantial_flags.index(True)
    last_body = len(substantial_flags) - 1 - substantial_flags[::-1].index(True)

    body_region = [blocks for _name, blocks in file_blocks[first_body : last_body + 1]]
    body_flat = [b for blocks in body_region for b in blocks]

    chapters: list[ParsedChapter] = []
    front_blocks = [b for _name, blocks in file_blocks[:first_body] for b in blocks]

    if _heading_count(body_flat) >= 2:
        # 正文内有真实标题：标题切分（前置文件内容并入标题切分的前置章）
        chapters = _split_by_headings(work_id, front_blocks + body_flat)
    else:
        # 逐文件成章；TOC 标题数量吻合时采用 TOC 章题
        if front_blocks:
            chapters.append(_make_chapter(work_id, 0, "前置内容", front_blocks, True))
        body_files = [
            (name, blocks)
            for (name, blocks), flag in zip(file_blocks[first_body : last_body + 1],
                                            substantial_flags[first_body : last_body + 1])
            if flag and blocks
        ]
        toc_titles = _flatten_toc_titles(book.toc)
        use_toc = len(toc_titles) == len(body_files)
        for i, (_name, blocks) in enumerate(body_files):
            chapter_title = toc_titles[i] if use_toc else f"第{i + 1}部分"
            chapters.append(_make_chapter(work_id, len(chapters), chapter_title, blocks, False))

    back_blocks = [b for _name, blocks in file_blocks[last_body + 1 :] for b in blocks]
    if back_blocks:
        chapters.append(_make_chapter(work_id, len(chapters), "后置内容", back_blocks, True))

    return ParsedDocument(
        work_id=work_id,
        title=title,
        author=author,
        source_format="epub",
        chapters=chapters,
    )


# ---------- PDF（文本型优先；扫描件需 OCR，本阶段留 hook 不实现）----------

_PDF_MIN_CHARS_PER_PAGE = 40  # 平均每页文本低于此 → 判为扫描/图像 PDF
_PAGE_NUMBER_PATTERN = re.compile(r"^[\divxlcmIVXLCM\s\-—·.、第页]+$")


def _is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿"


def _join_block_lines(text: str) -> str:
    """合并 PDF 文本块内的视觉换行：西文行末连字符去除，CJK 直接相接，其余以空格连。"""
    text = re.sub(r"-\n", "", text)  # 西文行末断词连字符
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    out = lines[0]
    for ln in lines[1:]:
        out += ln if (out and _is_cjk(out[-1]) and _is_cjk(ln[0])) else " " + ln
    return out


def _strip_running_headers(page_blocks: list[list[str]]) -> list[list[str]]:
    """去页眉/页脚/页码：每页首末块中跨页重复(≥30%)的、或纯页码样式的块。"""
    from collections import Counter

    edge: Counter[str] = Counter()
    for blocks in page_blocks:
        if blocks:
            edge[blocks[0]] += 1
            edge[blocks[-1]] += 1
    n = max(1, len(page_blocks))
    repeated = {t for t, c in edge.items() if c >= max(3, n * 0.3)}

    def keep(t: str) -> bool:
        return t not in repeated and not _PAGE_NUMBER_PATTERN.fullmatch(t)

    return [[t for t in blocks if keep(t)] for blocks in page_blocks]


def _split_pdf_by_toc(work_id: str, page_blocks: list[list[str]], toc: list) -> list[ParsedChapter]:
    """按 PDF 书签（顶层条目）的页范围切分章节；首章前的页归前置内容。"""
    tops = [(lvl, title, pg) for lvl, title, pg in toc if lvl == 1 and pg >= 1]
    if len(tops) < 2:
        return []  # 书签太浅，交给调用方回退标题/兜底
    chapters: list[ParsedChapter] = []
    front = [(t, f"pdf:p{i + 1}") for i in range(tops[0][2] - 1) for t in page_blocks[i]]
    if front:
        chapters.append(_make_chapter(work_id, 0, "前置内容", front, True))
    for idx, (_lvl, title, pg) in enumerate(tops):
        end = tops[idx + 1][2] - 1 if idx + 1 < len(tops) else len(page_blocks)
        blocks = [(t, f"pdf:p{i + 1}") for i in range(pg - 1, end) for t in page_blocks[i]]
        if blocks:
            chapters.append(
                _make_chapter(work_id, len(chapters), normalize_text(title) or f"第{idx + 1}章", blocks, False)
            )
    return chapters


def _pdf_text_blocks(doc, n_pages: int) -> tuple[list[list[str]], int]:
    """文本型 PDF：逐页提取文本块（block[6]==0），行内合并 + 归一。返回(每页块, 总字数)。"""
    page_blocks: list[list[str]] = []
    total = 0
    for i in range(n_pages):
        texts: list[str] = []
        for block in doc[i].get_text("blocks"):
            if len(block) >= 7 and block[6] != 0:  # 非文本块（图像）跳过
                continue
            text = normalize_text(_join_block_lines(block[4]))
            if text:
                texts.append(text)
                total += len(text)
        page_blocks.append(texts)
    return page_blocks, total


def _pdf_ocr_blocks(doc, n_pages: int, dpi: int = 200) -> list[list[str]]:
    """扫描/图像 PDF：逐页渲染为图 → RapidOCR 识别（轻量、纯 CPU），每个文本框作一个块。"""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:  # OCR 为可选依赖
        raise ValueError(
            "扫描/图像 PDF 需 OCR 依赖：pip install rapidocr-onnxruntime（或 pip install .[ocr]）"
        ) from exc

    engine = RapidOCR()
    page_blocks: list[list[str]] = []
    for i in range(n_pages):
        png = doc[i].get_pixmap(dpi=dpi).tobytes("png")
        result, _ = engine(png)
        texts = [normalize_text(seg[1]) for seg in (result or [])]
        page_blocks.append([t for t in texts if t])
    return page_blocks


def parse_pdf(
    path: str | Path, work_id: str, ocr: bool = True, max_pages: int | None = None
) -> ParsedDocument:
    """PDF 解析：自动分流——文本型走文本块提取；扫描/图像型（文本提取量过低）走 OCR。

    ocr=False 时扫描件报错（不自动 OCR）；max_pages 限制处理页数（预览/验证用）。
    """
    import fitz  # PyMuPDF

    doc = fitz.open(str(path))
    title = (doc.metadata or {}).get("title") or Path(path).stem
    author = (doc.metadata or {}).get("author") or None
    n_pages = doc.page_count if max_pages is None else min(max_pages, doc.page_count)
    toc = doc.get_toc()

    page_blocks, total_chars = _pdf_text_blocks(doc, n_pages)
    is_scanned = total_chars < _PDF_MIN_CHARS_PER_PAGE * max(1, n_pages)
    if is_scanned:
        if not ocr:
            doc.close()
            raise ValueError(
                f"PDF 疑为扫描/图像件（提取文本仅 {total_chars} 字 / {n_pages} 页）：{path}。"
                "需 OCR（传 ocr=True 启用 RapidOCR）。"
            )
        page_blocks = _pdf_ocr_blocks(doc, n_pages)  # 自动 OCR
        toc = []  # 扫描件原书签不可靠，OCR 后按标题/兜底切章
    doc.close()

    page_blocks = _strip_running_headers(page_blocks)

    # 章节切分四级回退：① 书签 TOC（页范围）② 正文标题正则 ③ TXT 式单章兜底
    chapters = _split_pdf_by_toc(work_id, page_blocks, toc) if toc else []
    if not chapters:
        flat = [(t, f"pdf:p{i + 1}") for i, texts in enumerate(page_blocks) for t in texts]
        flat = suppress_toc_runs(flat)
        chapters = (
            _split_by_headings(work_id, flat)
            if _heading_count(flat) >= 2
            else _split_txt_fallback(work_id, flat)
        )
    return ParsedDocument(
        work_id=work_id, title=title, author=author, source_format="pdf", chapters=chapters
    )


def parse_document(path: str | Path, work_id: str) -> ParsedDocument:
    suffix = Path(path).suffix.lower()
    if suffix == ".epub":
        return parse_epub(path, work_id)
    if suffix == ".txt":
        return parse_txt(path, work_id)
    if suffix == ".pdf":
        return parse_pdf(path, work_id)
    raise ValueError(f"不支持的格式: {suffix}（支持 EPUB / TXT / PDF）")


def build_paragraph_spans(chapter: ParsedChapter) -> list[EvidenceSpan]:
    """为章节生成段落级 EvidenceSpan（句子级细化在抽取阶段按需进行）。"""
    spans = []
    for para in chapter.paragraphs:
        spans.append(
            EvidenceSpan(
                id=f"span_{para.id}",
                chapter_id=chapter.id,
                paragraph_id=para.id,
                char_start=para.char_start,
                char_end=para.char_end,
                epub_cfi=chapter.source,  # P0 用 href 伪定位，精确 CFI 推迟到前端阶段
                text_hash=para.text_hash,
                evidence_text=para.text,
            )
        )
    return spans


def parse_report(doc: ParsedDocument) -> dict:
    """解析质量报告（M9 验收时对照门禁）。"""
    body = doc.body_chapters()
    body_chars = sum(len(p.text) for c in body for p in c.paragraphs)
    other_chars = sum(
        len(p.text) for c in doc.chapters if c.is_front_matter for p in c.paragraphs
    )
    return {
        "title": doc.title,
        "source_format": doc.source_format,
        "total_chapters": len(doc.chapters),
        "body_chapters": len(body),
        "non_body_chapters": len(doc.chapters) - len(body),
        "paragraphs": sum(len(c.paragraphs) for c in doc.chapters),
        "body_chars": body_chars,
        "body_coverage": body_chars / (body_chars + other_chars) if body_chars + other_chars else 0.0,
        "empty_chapters": [c.title for c in body if not c.paragraphs],
    }
