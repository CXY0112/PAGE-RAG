"""连载增量构图 CLI（P2.1）：把一期新章节增量并入既有图谱。

用法：
    python scripts/release.py "测试用例/One Hundred Years of Solitude_cn.epub" \
        --work-id solitude_serial --release-id r1 --chapters 1-5
    # 接着喂下一期：--release-id r2 --chapters 6-10 ...
--chapters 为 1-based 正文章节闭区间；不传 --discourse-mode 则自动画像。
"""

import argparse
import asyncio
import sys

from algorithm.common.enums import DiscourseMode
from application.update_graph import build_release_use_case


def _parse_chapters(spec: str) -> list[int]:
    """'1-5' → [0,1,2,3,4]（1-based 闭区间 → 0-based 下标）；'3' → [2]。"""
    spec = spec.strip()
    if "-" in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a) - 1, int(b)))
    return [int(spec) - 1]


def main() -> int:
    parser = argparse.ArgumentParser(description="连载增量构图（一期）")
    parser.add_argument("path", help="EPUB/TXT/PDF 文件路径")
    parser.add_argument("--work-id", required=True)
    parser.add_argument("--release-id", required=True, help="本期标识，如 r1/r2")
    parser.add_argument("--chapters", required=True, help="本期正文章节，1-based 闭区间，如 1-5")
    parser.add_argument(
        "--discourse-mode", action="append", default=None,
        choices=[m.value for m in DiscourseMode], help="人工指定话语模式（可多次）；默认自动画像",
    )
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    report = asyncio.run(
        build_release_use_case(
            args.path,
            args.work_id,
            args.release_id,
            _parse_chapters(args.chapters),
            discourse_modes=[DiscourseMode(m) for m in args.discourse_mode] if args.discourse_mode else None,
            skip_embeddings=args.skip_embeddings,
            concurrency=args.concurrency,
        )
    )

    print(f"\n=== 连载增量完成: {report.work_id} / {report.release_id} ===")
    print(f"本期章节 {report.chapters}")
    print(f"本期 chunk {report.new_chunks} (缓存命中 {report.cache_hits}) | 抽取 {report.extracted_nodes} 节点 / {report.extracted_edges} 边")
    if report.failed_chunks:
        print(f"失败 chunk {len(report.failed_chunks)} 个")
    print(f"节点: 新增 {report.new_nodes} | 跨 release 合并入既有 {report.merged_into_existing_nodes}")
    print(f"边: 新增 {report.new_edges} | 跨 release 合并入既有 {report.merged_into_existing_edges}")
    print(
        "生命周期: "
        f"确认 节点{report.confirmed_nodes}/边{report.confirmed_edges} | "
        f"裁决 {report.lifecycle_adjudications} "
        f"(coexist {report.lifecycle_coexist}, uncertain {report.lifecycle_uncertain}, "
        f"suggest_supersede {report.lifecycle_suggested_supersede}, "
        f"suggest_contradict {report.lifecycle_suggested_contradict}) | "
        f"supersede {report.superseded_edges} | contradict {report.contradicted_edges}"
    )
    print(f"入图节点状态: {report.node_status}")
    print("耗时:", ", ".join(f"{k}={v}s" for k, v in report.stage_seconds.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
