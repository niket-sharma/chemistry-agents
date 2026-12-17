"""Matched Molecular Pair (MMP) designer scaffold (populated by Phase 6 mining)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .rdkit_transforms import RDKitTransformDesigner, TransformRule, load_transforms


@dataclass
class MinedMMPTransform:
    """Data-mined MMP transform with support count and confidence interval."""

    name: str
    smarts: str
    property_name: str
    support: int
    mean_delta: float
    ci_low: float
    ci_high: float
    scaffold_context: str = "global"

    def to_transform_rule(self) -> TransformRule:
        return TransformRule(
            name=self.name,
            smarts=self.smarts,
            category="mmp_mined",
            description=(
                f"Mined MMP ({self.property_name}: {self.mean_delta:+.3f} "
                f"[{self.ci_low:+.3f}, {self.ci_high:+.3f}], n={self.support}, ctx={self.scaffold_context})"
            ),
            strategy_tags=[self.property_name],
            metadata={
                "property_name": self.property_name,
                "support": self.support,
                "mean_delta": self.mean_delta,
                "ci_low": self.ci_low,
                "ci_high": self.ci_high,
                "scaffold_context": self.scaffold_context,
            },
        )


class MMPDesigner(RDKitTransformDesigner):
    """Applies data-mined matched molecular pair transforms (populated in Phase 6)."""

    name = "mmp_designer"

    def __init__(
        self,
        mined_transforms: Optional[Sequence[MinedMMPTransform]] = None,
        *,
        transforms_path: Optional[Path | str] = None,
        apply_filters: bool = True,
    ) -> None:
        rules: List[TransformRule]
        if mined_transforms is not None:
            rules = [m.to_transform_rule() for m in mined_transforms]
        elif transforms_path is not None:
            rules = load_transforms(transforms_path)
        else:
            rules = []
        super().__init__(rules=rules, apply_filters=apply_filters)
