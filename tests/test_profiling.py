"""P1.5：三轴画像分类器测试（mock ChatModel，不发真实请求；
真实模型验证用 scripts/probe_profile.py）。"""

from algorithm.common.enums import DiscourseMode, DocumentForm
from algorithm.common.exceptions import ProviderError
from algorithm.common.models import Paragraph, ParsedChapter, ParsedDocument
from algorithm.construction.profiling import (
    ChapterProfile,
    _aggregate,
    _sample_chapters,
    profile_document,
)
from infrastructure.llm.base import ModelResponse


def make_doc(n_chapters: int) -> ParsedDocument:
    chapters = []
    for i in range(n_chapters):
        para = Paragraph(
            id=f"ch{i:03d}_p0000",
            index=0,
            text=f"第{i}章正文内容。",
            char_start=0,
            char_end=8,
            text_hash="sha256:x",
        )
        chapters.append(
            ParsedChapter(id=f"ch{i:03d}", index=i, title=f"第{i}章", paragraphs=[para])
        )
    return ParsedDocument(work_id="w", title="测试书", source_format="txt", chapters=chapters)


class FakeChat:
    """按调用顺序依次返回预设的 ChapterProfile；profiles 用尽后循环复用末项。

    fail_on: 命中的调用序号（从 0 起）抛 ProviderError，模拟单章分类失败。
    """

    model = "fake-model"

    def __init__(self, profiles: list[ChapterProfile], fail_on: set[int] | None = None):
        self.profiles = profiles
        self.fail_on = fail_on or set()
        self.calls = 0

    async def generate(self, messages, response_schema=None, temperature=0.2, max_tokens=2048):
        i = self.calls
        self.calls += 1
        if i in self.fail_on:
            raise ProviderError("fake", "模拟分类失败", retryable=False)
        assert response_schema is ChapterProfile
        prof = self.profiles[min(i, len(self.profiles) - 1)]
        return ModelResponse(content=prof.model_dump_json(), parsed=prof)


def _prof(mode, secondary=None, form=DocumentForm.FICTION, domain="文学", conf=0.9):
    return ChapterProfile(
        document_form=form,
        domain=domain,
        discourse_mode=mode,
        secondary_mode=secondary,
        confidence=conf,
        rationale="测试",
    )


async def test_majority_single_mode():
    """全章 narrative → 话语模式集为 [narrative]，形态取多数。"""
    doc = make_doc(4)
    chat = FakeChat([_prof(DiscourseMode.NARRATIVE)] * 4)
    profile = await profile_document(chat, doc, sample_size=4)
    assert profile.discourse_modes == [DiscourseMode.NARRATIVE]
    assert profile.document_form == DocumentForm.FICTION
    assert profile.domain == "文学"


async def test_multimode_union():
    """概念为主、论证为辅的哲学书 → 两种模式都进入路由（多模式取并集）。"""
    doc = make_doc(4)
    chat = FakeChat(
        [
            _prof(DiscourseMode.CONCEPTUAL, DiscourseMode.ARGUMENTATIVE,
                  form=DocumentForm.SCHOLARLY_MONOGRAPH, domain="哲学")
        ]
        * 4
    )
    profile = await profile_document(chat, doc, sample_size=4)
    assert set(profile.discourse_modes) == {
        DiscourseMode.CONCEPTUAL,
        DiscourseMode.ARGUMENTATIVE,
    }
    assert profile.document_form == DocumentForm.SCHOLARLY_MONOGRAPH


async def test_unsupported_mode_filtered():
    """模型返回未实现提取器的模式（empirical）→ 过滤掉，兜底到支持模式。"""
    doc = make_doc(4)
    chat = FakeChat(
        [_prof(DiscourseMode.EMPIRICAL)] * 3 + [_prof(DiscourseMode.NARRATIVE)]
    )
    profile = await profile_document(chat, doc, sample_size=4)
    assert DiscourseMode.EMPIRICAL not in profile.discourse_modes
    assert profile.discourse_modes == [DiscourseMode.NARRATIVE]


async def test_partial_failure_skipped():
    """单章分类失败被跳过，其余正常聚合（不中断）。"""
    doc = make_doc(4)
    chat = FakeChat([_prof(DiscourseMode.NARRATIVE)] * 4, fail_on={1, 2})
    profile = await profile_document(chat, doc, sample_size=4)
    assert profile.votes["samples"] == 2
    assert profile.discourse_modes == [DiscourseMode.NARRATIVE]


async def test_all_failure_fallback():
    """全部采样章失败 → 兜底 narrative，不抛异常。"""
    doc = make_doc(3)
    chat = FakeChat([_prof(DiscourseMode.NARRATIVE)], fail_on={0, 1, 2})
    profile = await profile_document(chat, doc, sample_size=3)
    assert profile.discourse_modes == [DiscourseMode.NARRATIVE]
    assert profile.mean_confidence == 0.0
    assert profile.votes.get("note") == "all_samples_failed"


def test_sample_chapters_spread_and_cap():
    chapters = list(range(20))
    sampled = _sample_chapters(chapters, 8)
    assert len(sampled) == 8
    assert sampled[0] == 0  # 含首章
    assert sampled == sorted(sampled)  # 升序、均匀
    # 章节数不超 sample_size 时全取
    assert _sample_chapters([1, 2, 3], 8) == [1, 2, 3]


def test_aggregate_to_attributes():
    profiles = [_prof(DiscourseMode.NARRATIVE, conf=0.8), _prof(DiscourseMode.NARRATIVE, conf=1.0)]
    attrs = _aggregate(profiles).to_attributes()
    assert attrs["discourse_modes"] == ["narrative"]
    assert attrs["document_form"] == "FICTION"
    assert attrs["profile_confidence"] == 0.9
