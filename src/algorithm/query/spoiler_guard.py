"""防剧透第 2 层：模型裁决（P2.2）。

第 1 层（检索过滤）已把证据池硬限制在"读到第 K 章"以内（见 hybrid_retrieval 的
visible_until_chapter）。但两类泄漏第 1 层挡不住：
- LOCAL 兜底：回答模型可能凭推理/外部知识陈述后文才揭示的结论（即使引用的 span 都可见）；
- GLOBAL 唯一防线：社区摘要跨全图生成，天然含未来内容，无法在检索层过滤。

故输出前由 large 按"读者只读到第 K 章"边界复核答案，泄漏则删改/拒答。
结构化守卫，与防幻引同思路：程序兜底（解析失败/不可用 → 保守拒答，宁可少答不可剧透）。
"""

from pydantic import BaseModel, Field

from algorithm.common.exceptions import StructuredOutputError
from algorithm.query.answer_generation import Answer
from infrastructure.llm.base import ChatModel, Message

def _boundary_refusal(visible_until_chapter: int) -> str:
    """防剧透拒答的动态文案：以当前已读进度无法定论，提示可关闭防剧透模式获取完整回答。

    动态：嵌入读者已读到的章节号；用"若…可能"措辞兜底——拒答未必都源于章节边界
    （也可能本书根本未涉及），故不把"后文一定有答案"说死，避免误导与元信息泄漏。
    """
    return (
        f"根据你已读到的第 {visible_until_chapter} 章内容，目前还无法对这个问题得出结论。"
        "若答案可能出现在后续章节，可关闭防剧透模式后重新提问以获得完整回答。"
    )


class SpoilerVerdict(BaseModel):
    leaks: bool = Field(default=True, description="回答是否泄露了读者尚未读到的后文内容")
    safe_answer: str = Field(
        default="", description="若泄露：删去后文内容后的安全回答；若整体依赖后文则给出拒答说明"
    )
    reason: str = Field(default="", description="判断依据（泄露了哪一处后文）")


def _build_messages(question: str, answer_text: str, chapter_hint: str) -> list[Message]:
    system = (
        "你是防剧透审查员。读者正在按章节顺序阅读一本书，"
        f"目前只读到{chapter_hint}，尚未读到后续章节。\n"
        "判断「待发布回答」是否泄露了这本书在读者当前进度之后才出现的情节，按以下步骤：\n"
        "1. 先分辨问题与回答的性质：\n"
        "   (a) 关于「这本书的故事内容」——书中人物、地点、情节、结局、谜底等；\n"
        "   (b) 关于「现实世界的外部知识」——作者生平/获奖、文学常识、其他作品、时事新闻、"
        "科普事实等，与本书故事情节无关。\n"
        "2. 属于 (b) 外部知识：**一律不算剧透**，leaks=false、safe_answer 留空、原样放行——"
        "外部世界知识不会泄露这本书的情节，不要因为读者在读书就拦截它；\n"
        "3. 属于 (a) 书内故事：判断回答是否包含读者当前进度「之后」才出现的情节。"
        "是→leaks=true，在 safe_answer 给出删去后文后的安全版本"
        "（若主体依赖后文、删完几乎为空，则写明因尚未读到相关章节而无法回答）；"
        "否（属于已读范围或更早的内容）→leaks=false、safe_answer 留空；\n"
        "4. 仅当「确属本书后文情节」且拿不准时才从严判泄露；外部知识与已读范围内容不要从严。"
    )
    user = f"问题：{question}\n\n待发布回答：\n{answer_text}"
    return [Message(role="system", content=system), Message(role="user", content=user)]


async def guard_answer(
    question: str,
    answer: Answer,
    visible_until_chapter: int,
    chat: ChatModel,
    *,
    chapter_title: str | None = None,
) -> Answer:
    """按"读到第 K 章"边界复核答案，泄漏则删改/拒答。不泄漏则原样返回。

    保守原则：守卫模型解析失败/截断 → 拒答（宁可少答不可剧透）。
    """
    if not answer.text:
        return answer  # 无内容，无可处理
    if not answer.sufficient:
        # 外部知识答案不足（联网/世界知识没查到）与章节边界无关 → 保留真实说明，
        # 不误导用户"关闭防剧透"。纯书内不足（多因第 1 层滤掉后文证据）才归因边界改写。
        if answer.external:
            return answer
        return Answer(text=_boundary_refusal(visible_until_chapter), sufficient=False)

    chapter_hint = f"第 {visible_until_chapter} 章" + (f"（{chapter_title}）" if chapter_title else "")
    try:
        response = await chat.generate(
            _build_messages(question, answer.text, chapter_hint),
            response_schema=SpoilerVerdict,
            temperature=0.0,
            max_tokens=24576,  # 与回答生成同档，避免长推理截断
        )
    except StructuredOutputError as exc:
        if exc.truncated:
            return Answer(text=_boundary_refusal(visible_until_chapter), sufficient=False)
        raise

    verdict: SpoilerVerdict = response.parsed
    if not verdict.leaks:
        return answer
    safe = verdict.safe_answer.strip()
    if not safe:  # 整体依赖后文、无安全版本 → 边界拒答
        return Answer(text=_boundary_refusal(visible_until_chapter), sufficient=False)
    # 删去后文后仍有部分可答：保留安全版本，但清引用、降级（守卫产出非证据直引）
    return Answer(text=safe, sufficient=False, citations=[], invalid_citations=[])
