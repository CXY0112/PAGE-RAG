"""语言检测与语言槽工具（模板+语言槽架构的共享件）。

抽取/答案生成/社区摘要等提示词共用一套骨架，语言相关文本按 detect_language 的
结果从 {"zh": ..., "en": ...} 槽中取。检测以 CJK 占字母总量的比例为准。
"""

LANGS = ("zh", "en")


def detect_language(text: str) -> str:
    """粗判主语言以路由语言槽：CJK 占字母总量 ≥ 0.2 视为 zh，否则 en。"""
    cjk = sum("一" <= ch <= "鿿" for ch in text)
    latin = sum(ch.isascii() and ch.isalpha() for ch in text)
    total = cjk + latin
    if total == 0:
        return "zh"
    return "zh" if cjk / total >= 0.2 else "en"


def slot(d: dict, language: str) -> object:
    """从语言槽字典取值，未知语言回退 zh。"""
    return d.get(language if language in d else "zh")
