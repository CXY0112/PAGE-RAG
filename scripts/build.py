"""构图 CLI：把一本书构建为可查询知识图谱。

用法：
    python scripts/build.py "测试用例/One Hundred Years of Solitude_cn.epub" ^
        --work-id solitude --work-status COMPLETED
默认自动三轴画像推断话语模式（P1.5）；如需人工覆盖：--discourse-mode narrative（可多次）。
可选：--max-chunks N（部分构建调试）、--skip-embeddings、--concurrency N
"""

import argparse
import asyncio
import sys

from algorithm.common.enums import DiscourseMode, WorkStatus
from application.build_graph import build_graph_use_case


def main() -> int:
    parser = argparse.ArgumentParser(description="构建知识图谱")
    parser.add_argument("path", help="EPUB/TXT 文件路径")
    parser.add_argument("--work-id", required=True)
    parser.add_argument(
        "--work-status",
        required=True,
        choices=[s.value for s in WorkStatus],
        help="构图前必须显式确认：COMPLETED 或 SERIALIZED",
    )
    parser.add_argument(
        "--discourse-mode",
        action="append",
        default=None,
        choices=[m.value for m in DiscourseMode],
        help="人工覆盖话语模式（可多次）；不指定则自动三轴画像推断（P1.5）",
    )
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    report = asyncio.run(
        build_graph_use_case(
            args.path,
            args.work_id,
            WorkStatus(args.work_status),
            [DiscourseMode(m) for m in args.discourse_mode] if args.discourse_mode else None,
            max_chunks=args.max_chunks,
            skip_embeddings=args.skip_embeddings,
            concurrency=args.concurrency,
        )
    )

    graph = report.graph
    print(f"\n=== 构图完成: {graph.title} ({graph.work_id}, {graph.work_status}) ===")
    if graph.profile is not None:
        print(f"自动画像: {graph.profile}")
    print(f"章节 {graph.chapters} | chunk {graph.chunks} | 证据 span {graph.spans}")
    print(f"抽取: {graph.extracted_nodes} 节点 / {graph.extracted_edges} 边 (缓存命中 {graph.cache_hits})")
    if graph.failed_chunks:
        print(f"失败 chunk {len(graph.failed_chunks)} 个（重跑可凭缓存补抽）:")
        for chunk_id, reason in graph.failed_chunks.items():
            print(f"  - {chunk_id}: {reason[:120]}")
    if graph.violations_by_rule:
        print("规则处置:", ", ".join(f"{k}={v}" for k, v in graph.violations_by_rule.items()))
    print(f"对齐: 合并组 {graph.merge_groups} | 模糊候选 {graph.merge_candidates} | 别名冲突 {graph.alias_conflicts}")
    print(f"入图节点: {graph.node_status} | 入图边: {graph.edge_status}")
    print(f"embedding: 实体 {graph.embedded_nodes} | 证据 span {graph.embedded_spans}")
    print(f"社区: {report.community_count} 个 | 摘要 {report.summarized_communities} 个 | modularity {report.community_modularity}")
    print("耗时:", ", ".join(f"{k}={v}s" for k, v in graph.stage_seconds.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
