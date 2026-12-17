"""Configuration dataclasses and YAML loader for DMTA optimization loops."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from ..design.base import DesignConstraints


@dataclass(frozen=True)
class ObjectiveSpec:
    """Single optimization objective mapped into [0, 1] desirability."""

    property_name: str
    direction: str  # "maximize" | "minimize" | "range"
    low: float
    high: float
    weight: float = 1.0
    hard_min: Optional[float] = None
    hard_max: Optional[float] = None

    def __post_init__(self) -> None:
        if self.direction not in {"maximize", "minimize", "range"}:
            raise ValueError(f"Invalid objective direction: {self.direction!r}")
        if self.low >= self.high:
            raise ValueError(f"Objective {self.property_name!r} requires low < high ({self.low} >= {self.high})")
        if self.weight <= 0.0:
            raise ValueError(f"Objective {self.property_name!r} requires weight > 0")


@dataclass
class DMTAConfig:
    """Full configuration for a closed-loop DMTA campaign."""

    target_id: str
    starting_series: List[str]
    objectives: List[ObjectiveSpec]
    max_cycles: int = 5
    n_proposals_per_cycle: int = 24
    oracle_budget: int = 200
    cost_budget_usd: float = 1.0
    review_mode: str = "auto"  # "auto" | "gated"
    designer_mix: Dict[str, float] = field(
        default_factory=lambda: {
            "rdkit_transforms": 0.6,
            "synthesizable": 0.4,
        }
    )
    patience_cycles: int = 2
    seed: int = 0
    runs_dir: str = "runs"
    constraints: DesignConstraints = field(default_factory=DesignConstraints)
    enable_3d_strain_check: bool = False
    top_k_validate: int = 3
    review_poll_s: float = 0.05
    review_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if self.review_mode not in {"auto", "gated"}:
            raise ValueError(f"review_mode must be 'auto' or 'gated', got {self.review_mode!r}")
        if not self.starting_series:
            raise ValueError("starting_series must contain at least one SMILES.")
        if not self.objectives:
            raise ValueError("objectives must contain at least one ObjectiveSpec.")
        if self.max_cycles < 1:
            raise ValueError("max_cycles must be >= 1.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_id": self.target_id,
            "starting_series": list(self.starting_series),
            "objectives": [asdict(o) for o in self.objectives],
            "max_cycles": self.max_cycles,
            "n_proposals_per_cycle": self.n_proposals_per_cycle,
            "oracle_budget": self.oracle_budget,
            "cost_budget_usd": self.cost_budget_usd,
            "review_mode": self.review_mode,
            "designer_mix": dict(self.designer_mix),
            "patience_cycles": self.patience_cycles,
            "seed": self.seed,
            "runs_dir": self.runs_dir,
            "constraints": {
                "mw_range": list(self.constraints.mw_range),
                "logp_range": list(self.constraints.logp_range),
                "tpsa_range": list(self.constraints.tpsa_range),
                "hbd_max": self.constraints.hbd_max,
                "hba_max": self.constraints.hba_max,
                "rotbonds_max": self.constraints.rotbonds_max,
                "exclude_pains": self.constraints.exclude_pains,
                "exclude_reos": self.constraints.exclude_reos,
                "require_route": self.constraints.require_route,
            },
            "enable_3d_strain_check": self.enable_3d_strain_check,
            "top_k_validate": self.top_k_validate,
        }

    def config_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_yaml(cls, path: Path | str) -> "DMTAConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        objectives = [ObjectiveSpec(**obj) for obj in raw["objectives"]]
        c_raw = raw.get("constraints", {})
        constraints = DesignConstraints(
            mw_range=_pair(c_raw.get("mw_range", (100.0, 600.0))),
            logp_range=_pair(c_raw.get("logp_range", (-2.0, 5.5))),
            tpsa_range=_pair(c_raw.get("tpsa_range", (0.0, 150.0))),
            hbd_max=int(c_raw.get("hbd_max", 5)),
            hba_max=int(c_raw.get("hba_max", 10)),
            rotbonds_max=int(c_raw.get("rotbonds_max", 10)),
            exclude_pains=bool(c_raw.get("exclude_pains", True)),
            exclude_reos=bool(c_raw.get("exclude_reos", False)),
            require_route=bool(c_raw.get("require_route", False)),
        )
        return cls(
            target_id=str(raw["target_id"]),
            starting_series=list(raw["starting_series"]),
            objectives=objectives,
            max_cycles=int(raw.get("max_cycles", 5)),
            n_proposals_per_cycle=int(raw.get("n_proposals_per_cycle", 24)),
            oracle_budget=int(raw.get("oracle_budget", 200)),
            cost_budget_usd=float(raw.get("cost_budget_usd", 1.0)),
            review_mode=str(raw.get("review_mode", "auto")),
            designer_mix=dict(raw.get("designer_mix", {"rdkit_transforms": 0.6, "synthesizable": 0.4})),
            patience_cycles=int(raw.get("patience_cycles", 2)),
            seed=int(raw.get("seed", 0)),
            runs_dir=str(raw.get("runs_dir", "runs")),
            constraints=constraints,
            enable_3d_strain_check=bool(raw.get("enable_3d_strain_check", False)),
            top_k_validate=int(raw.get("top_k_validate", 3)),
        )


def _pair(vals: Any) -> Tuple[float, float]:
    return (float(vals[0]), float(vals[1]))
