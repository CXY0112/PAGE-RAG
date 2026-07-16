"""置信度加权模型与阈值路由（白皮书 §5.5 的 P0 子集实现）。

P0 只使用当前管线可观测的特征，权重为白皮书完整模型的重整化子集；
Logistic/Isotonic 校准依赖标注数据，推迟到 P1。

阈值偏离说明（已记入开发计划决策记录）：白皮书的 0.90/0.45 假设的是
**校准后**概率；P0 的原始加权分上界约 0.95、典型单 chunk 事实约 0.78，
照搬 0.90 会拒绝几乎所有事实。P0 采用 0.70/0.40，P1 校准后回归白皮书值。
"""

from dataclasses import dataclass

from algorithm.common.enums import FactStatus

ACCEPT_THRESHOLD = 0.70  # P1 校准后回归 0.90
REJECT_THRESHOLD = 0.40  # P1 校准后回归 0.45


@dataclass(frozen=True)
class ConfidenceFeatures:
    """P0 可观测特征。

    model_confidence    小模型自报置信度（不可单独信任，白皮书 §5.5）
    evidence_explicit   引语精确命中段落 span（True）还是回退整 chunk（False）
    support_count       去重/合并后支持该事实的独立候选数（跨 chunk 支持）
    type_constraint_ok  是否通过 domain/range 校验（被降级的边为 False）
    pattern_strength    模式信号：因果标记命中 1.0 / 有原文谓词 0.7 / 默认 0.5
    ambiguity_penalty   歧义罚分 [0,1]：别名冲突、模糊簇成员等
    """

    model_confidence: float
    evidence_explicit: bool = True
    support_count: int = 1
    type_constraint_ok: bool = True
    pattern_strength: float = 0.5
    ambiguity_penalty: float = 0.0


def confidence_score(f: ConfidenceFeatures) -> float:
    evidence = 1.0 if f.evidence_explicit else 0.3
    support = min(1.0, max(0, f.support_count - 1) / 2)  # 1→0, 2→0.5, ≥3→1.0
    raw = (
        0.40 * f.model_confidence
        + 0.25 * evidence
        + 0.15 * support
        + 0.10 * (1.0 if f.type_constraint_ok else 0.0)
        + 0.10 * f.pattern_strength
        - 0.20 * f.ambiguity_penalty
    )
    return max(0.0, min(1.0, raw))


def route(score: float) -> FactStatus:
    """阈值路由：接受 / 保留待裁决 / 拒绝。"""
    if score >= ACCEPT_THRESHOLD:
        return FactStatus.ACCEPTED
    if score >= REJECT_THRESHOLD:
        return FactStatus.UNCERTAIN
    return FactStatus.REJECTED


def weighted_rrf(
    rankings: dict[str, list[str]],
    weights: dict[str, float] | None = None,
    k: int = 60,
) -> dict[str, float]:
    """Weighted Reciprocal Rank Fusion（核心规格 §4.3）。

    rankings: 检索源名 → 按相关性降序的条目 id 列表；
    weights:  检索源权重，缺省 1.0；k=60 为白皮书建议初值。
    """
    weights = weights or {}
    scores: dict[str, float] = {}
    for source, ranking in rankings.items():
        weight = weights.get(source, 1.0)
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank + 1)
    return scores
