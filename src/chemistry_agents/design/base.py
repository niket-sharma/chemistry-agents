"""Base abstractions for molecular designers, proposals, routes, and constraints."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..telemetry.chem import canonical
from ..telemetry.recorder import TrajectoryRecorder, get_active_recorder


@dataclass
class SynthesisRoute:
    """Explicit reaction route proving synthesizability by construction."""

    reaction_name: str
    reaction_smarts: str
    reactants: List[str]
    depth: int = 1
    building_block_ids: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reaction_name": self.reaction_name,
            "reaction_smarts": self.reaction_smarts,
            "reactants": list(self.reactants),
            "depth": int(self.depth),
            "building_block_ids": list(self.building_block_ids) if self.building_block_ids else None,
        }


@dataclass
class Proposal:
    """A single candidate molecule proposed by a Designer."""

    smiles: str
    parent_smiles: str
    transform_name: str
    provenance: str
    route: Optional[SynthesisRoute] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_route_backed(self) -> bool:
        return self.route is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "smiles": self.smiles,
            "parent_smiles": self.parent_smiles,
            "transform_name": self.transform_name,
            "provenance": self.provenance,
            "route": self.route.to_dict() if self.route is not None else None,
            "metadata": dict(self.metadata),
        }


@dataclass
class DesignConstraints:
    """Constraints applied to proposed molecules."""

    mw_range: Tuple[float, float] = (100.0, 600.0)
    logp_range: Tuple[float, float] = (-2.0, 5.5)
    tpsa_range: Tuple[float, float] = (0.0, 150.0)
    hbd_max: int = 5
    hba_max: int = 10
    rotbonds_max: int = 10
    exclude_pains: bool = True
    exclude_reos: bool = False
    require_route: bool = False
    seen_smiles: Set[str] = field(default_factory=set)
    strategy_tags: Optional[List[str]] = None

    def normalized_seen(self) -> Set[str]:
        out: Set[str] = set()
        for s in self.seen_smiles:
            c = canonical(s)
            if c is not None:
                out.add(c)
        return out


@dataclass
class DesignBatchStats:
    """Audit statistics logged per Designer.propose() call."""

    designer_name: str
    n_requested: int
    n_raw: int
    n_valid: int
    n_invalid: int
    n_returned: int
    validity_rate: float
    invalid_generations: List[Dict[str, Any]] = field(default_factory=list)


class Designer(ABC):
    """Abstract base class for all molecular analog/library designers.

    Subclasses implement ``_propose_impl`` returning ``(proposals, stats)``;
    ``propose()`` wraps execution in a ``Step(kind="design")`` on any active
    ``TrajectoryRecorder`` so every batch's validity rate and invalid
    generations are audited automatically.
    """

    name: str = "designer"

    def propose(
        self,
        parents: Sequence[str],
        n: int,
        constraints: Optional[DesignConstraints] = None,
        *,
        seed: int = 0,
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> List[Proposal]:
        """Generate up to ``n`` candidate proposals from ``parents``."""
        active = recorder or get_active_recorder()
        canon_parents = [c for p in parents if (c := canonical(p)) is not None]
        self.last_stats: Optional[DesignBatchStats] = None

        if active is not None and active.is_running:
            with active.step(
                "design",
                inputs={
                    "designer": self.name,
                    "n_requested": n,
                    "seed": seed,
                    "parents": canon_parents,
                },
            ) as handle:
                proposals, stats = self._propose_impl(canon_parents, n, constraints, seed=seed, recorder=active)
                self.last_stats = stats
                handle.set_outputs(
                    {
                        "designer": stats.designer_name,
                        "n_raw": stats.n_raw,
                        "n_valid": stats.n_valid,
                        "n_invalid": stats.n_invalid,
                        "n_returned": stats.n_returned,
                        "validity_rate": stats.validity_rate,
                        "invalid_generations": stats.invalid_generations,
                        "n_route_backed": sum(1 for p in proposals if p.is_route_backed),
                        "proposed_smiles": [p.smiles for p in proposals],
                    }
                )
                return proposals

        proposals, stats = self._propose_impl(canon_parents, n, constraints, seed=seed, recorder=None)
        self.last_stats = stats
        return proposals

    @abstractmethod
    def _propose_impl(
        self,
        parents: List[str],
        n: int,
        constraints: Optional[DesignConstraints],
        *,
        seed: int = 0,
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> Tuple[List[Proposal], DesignBatchStats]:
        """Subclass-specific proposal generation returning ``(proposals, stats)``."""
