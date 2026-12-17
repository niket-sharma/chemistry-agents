"""Rank and filter mined MMPs into human-readable medicinal-chemistry design rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence

from ..design.mmp import MinedMMPTransform
from .mmp_mine import MinedMMPStats


@dataclass
class DesignRule:
    """Ranked, statistically supported medchem design rule with 95% CI."""

    rule_id: str
    lhs: str
    rhs: str
    smarts: str
    property_name: str
    support: int
    mean_delta: float
    std_delta: float
    ci_low: float
    ci_high: float
    scaffold_context: str
    statement: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_mined_transform(self) -> MinedMMPTransform:
        return MinedMMPTransform(
            name=self.rule_id,
            smarts=self.smarts,
            property_name=self.property_name,
            support=self.support,
            mean_delta=self.mean_delta,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            scaffold_context=self.scaffold_context,
        )


def extract_design_rules(
    mined_mmps: Sequence[MinedMMPStats],
    *,
    min_support: int = 3,
    min_mean_delta: float = 0.05,
    require_positive_ci: bool = False,
    top_k: int = 50,
) -> List[DesignRule]:
    """Filter mined MMPs by support/effect size and format human-readable rules."""
    filtered: List[MinedMMPStats] = []
    for m in mined_mmps:
        if m.support < min_support:
            continue
        if m.mean_delta < min_mean_delta:
            continue
        if require_positive_ci and m.ci_low <= 0.0:
            continue
        filtered.append(m)

    # Rank by conservative lower bound (mean - SE), breaking ties by support and mean delta
    filtered.sort(key=lambda m: (-m.ci_low, -m.mean_delta, -m.support, m.lhs, m.rhs))

    rules: List[DesignRule] = []
    for idx, m in enumerate(filtered[:top_k], start=1):
        rule_id = f"mmp_{m.property_name}_{idx:03d}"
        half_w = round((m.ci_high - m.ci_low) / 2.0, 3)
        ctx = m.scaffold_context if len(m.scaffold_context) <= 40 else m.scaffold_context[:37] + "..."
        stmt = (
            f"Transform `{m.lhs} -> {m.rhs}` shifts `{m.property_name}` by "
            f"{m.mean_delta:+.3f} ± {half_w:.3f} (95% CI [{m.ci_low:+.3f}, {m.ci_high:+.3f}]) "
            f"across n={m.support} pairs (top scaffold: `{ctx}`)"
        )
        rules.append(
            DesignRule(
                rule_id=rule_id,
                lhs=m.lhs,
                rhs=m.rhs,
                smarts=m.smarts,
                property_name=m.property_name,
                support=m.support,
                mean_delta=m.mean_delta,
                std_delta=m.std_delta,
                ci_low=m.ci_low,
                ci_high=m.ci_high,
                scaffold_context=m.scaffold_context,
                statement=stmt,
            )
        )
    return rules
