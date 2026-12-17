"""Deterministic medicinal-chemistry RDKit reaction-SMARTS transform designer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem
import yaml

from ..telemetry.chem import canonical
from ..telemetry.recorder import TrajectoryRecorder
from .base import DesignBatchStats, DesignConstraints, Designer, Proposal
from .filters import filter_proposals

DEFAULT_TRANSFORMS_PATH = Path(__file__).resolve().parent.parent / "data" / "transforms.yaml"


@dataclass
class TransformRule:
    """Single RDKit reaction-SMARTS structural transform."""

    name: str
    smarts: str
    category: str = "general"
    description: str = ""
    strategy_tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def compile(self) -> Any:
        rxn = AllChem.ReactionFromSmarts(self.smarts)
        if rxn is None:
            raise ValueError(f"Invalid transform SMARTS for {self.name!r}: {self.smarts}")
        return rxn


def load_transforms(path: Path | str = DEFAULT_TRANSFORMS_PATH) -> List[TransformRule]:
    """Load curated or mined transform rules from a YAML file."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    rules: List[TransformRule] = []
    for item in payload.get("transforms", []):
        rules.append(
            TransformRule(
                name=str(item["name"]),
                smarts=str(item["smarts"]),
                category=str(item.get("category", "general")),
                description=str(item.get("description", "")),
                strategy_tags=list(item.get("strategy_tags", [])),
                metadata={
                    k: v
                    for k, v in item.items()
                    if k not in {"name", "smarts", "category", "description", "strategy_tags"}
                },
            )
        )
    return rules


class RDKitTransformDesigner(Designer):
    """Deterministic analog generator applying curated RDKit SMARTS transforms."""

    name = "rdkit_transforms"

    def __init__(
        self,
        transforms_path: Optional[Path | str] = None,
        *,
        rules: Optional[Sequence[TransformRule]] = None,
        extra_rules: Optional[Sequence[TransformRule]] = None,
        apply_filters: bool = True,
    ) -> None:
        base_rules = list(rules) if rules is not None else load_transforms(transforms_path or DEFAULT_TRANSFORMS_PATH)
        if extra_rules:
            base_rules.extend(extra_rules)
        self.rules: List[TransformRule] = base_rules
        self._compiled: List[Tuple[TransformRule, Any]] = [(r, r.compile()) for r in self.rules]
        self.apply_filters = apply_filters

    def apply_rule(self, parent_smiles: str, rule: TransformRule, rxn: Any) -> List[Proposal]:
        """Apply a single compiled transform rule to ``parent_smiles``."""
        parent_canon = canonical(parent_smiles)
        if parent_canon is None:
            return []
        mol = Chem.MolFromSmiles(parent_canon)
        if mol is None:
            return []

        seen_local: Set[str] = set()
        proposals: List[Proposal] = []
        try:
            product_sets = rxn.RunReactants((mol,))
        except Exception:
            return []

        for pset in product_sets:
            if not pset:
                continue
            pmol = pset[0]
            try:
                Chem.SanitizeMol(pmol)
                prod_smiles = canonical(Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=True))
            except Exception:
                continue
            if prod_smiles is None or prod_smiles == parent_canon or prod_smiles in seen_local:
                continue
            seen_local.add(prod_smiles)
            proposals.append(
                Proposal(
                    smiles=prod_smiles,
                    parent_smiles=parent_canon,
                    transform_name=rule.name,
                    provenance=f"{self.name}:{rule.category}:{rule.name}",
                    route=None,
                    metadata={"category": rule.category, **rule.metadata},
                )
            )
        return proposals

    def _ordered_rules(self, constraints: Optional[DesignConstraints], seed: int) -> List[Tuple[TransformRule, Any]]:
        """Prioritize rules matching strategy_tags (if given), deterministically ordered."""
        priority_tags = set(constraints.strategy_tags or []) if constraints else set()
        if priority_tags:
            prioritized = [pair for pair in self._compiled if priority_tags.intersection(pair[0].strategy_tags)]
            others = [pair for pair in self._compiled if not priority_tags.intersection(pair[0].strategy_tags)]
            if seed != 0:
                rng = random.Random(seed)
                rng.shuffle(prioritized)
                rng.shuffle(others)
            return prioritized + others

        ordered = list(self._compiled)
        if seed != 0:
            random.Random(seed).shuffle(ordered)
        return ordered

    def _propose_impl(
        self,
        parents: List[str],
        n: int,
        constraints: Optional[DesignConstraints],
        *,
        seed: int = 0,
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> Tuple[List[Proposal], DesignBatchStats]:
        ordered_rules = self._ordered_rules(constraints, seed)
        seen_global: Set[str] = set(parents)
        if constraints is not None:
            seen_global.update(constraints.normalized_seen())

        raw_proposals: List[Proposal] = []
        for parent in parents:
            for rule, rxn in ordered_rules:
                for prop in self.apply_rule(parent, rule, rxn):
                    if prop.smiles not in seen_global:
                        seen_global.add(prop.smiles)
                        raw_proposals.append(prop)

        if self.apply_filters and constraints is not None:
            report = filter_proposals(raw_proposals, constraints)
            kept = report.kept[:n]
        else:
            kept = raw_proposals[:n]

        n_raw = len(raw_proposals)
        stats = DesignBatchStats(
            designer_name=self.name,
            n_requested=n,
            n_raw=n_raw,
            n_valid=n_raw,
            n_invalid=0,
            n_returned=len(kept),
            validity_rate=1.0,
            invalid_generations=[],
        )
        return kept, stats
