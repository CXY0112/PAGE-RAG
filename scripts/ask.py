"""问答 CLI：对已构图的作品提问，输出带引用的回答与原文定位。

用法：
    python scripts/ask.py <work_id> "<问题>" [--max-hops 2] [--max-spans 12]
    python scripts/ask.py <work_id> "<问题>" --visible-until-chapter 10   # 只用前 10 章证据
"""

import argparse
import asyncio
import sys

from application.ask_question import ask_question_use_case


def main() -> int:
    parser = argparse.ArgumentParser(description="知识图谱问答")
    parser.add_argument("work_id")
    parser.add_argument("question")
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--max-spans", type=int, default=12)
    parser.add_argument(
        "--visible-until-chapter", type=int, default=None,
        help="仅使用第 K 章及以前的证据",
    )
    args = parser.parse_args()

    result = asyncio.run(
        ask_question_use_case(
            args.question, args.work_id, max_hops=args.max_hops, max_spans=args.max_spans,
            visible_until_chapter=args.visible_until_chapter,
        )
    )

    print(f"问题: {result.question}")
    print(f"\n链接实体: " + ", ".join(f"{e.canonical_name}({e.kind})" for e in result.linked))
    print(f"局部子图: {len(result.subgraph.nodes)} 节点 / {len(result.subgraph.edges)} 边 | 候选证据 {len(result.evidence)} 条")

    answer = result.answer
    print(f"\n{'=' * 50}")
    tag = "" if answer.sufficient else "（证据不足）"
    print(f"回答{tag}:\n{answer.text}")
    if answer.notice:
        print(f"\n[i] {answer.notice}")
    if answer.invalid_citations:
        print(f"\n[!] 已剔除幻引: {answer.invalid_citations}")

    if result.cited_evidence:
        print(f"\n引用原文:")
        for e in result.cited_evidence:
            preview = e.span.evidence_text[:80] + ("…" if len(e.span.evidence_text) > 80 else "")
            print(f"  [{e.citation_id}] {e.span.chapter_id} 偏移 {e.span.char_start}-{e.span.char_end}")
            print(f"      {preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
