"""Closed-loop DMTA orchestrator, multi-objective Pareto scoring, and reporting (v2 Phase 3)."""

from .config import DMTAConfig, ObjectiveSpec
from .objectives import (
    check_hard_constraints,
    desirability_for_objective,
    dominated_hypervolume,
    pareto_front_indices,
    score_properties,
    scorer_hash,
)
from .orchestrator import (
    CompoundRecord,
    CycleSummary,
    DMTALoop,
    LoopResult,
    builtin_property_predictors,
)
from .report import build_report_payload, render_report_markdown, write_run_report

__all__ = [
    "ObjectiveSpec",
    "DMTAConfig",
    "scorer_hash",
    "desirability_for_objective",
    "check_hard_constraints",
    "score_properties",
    "pareto_front_indices",
    "dominated_hypervolume",
    "builtin_property_predictors",
    "CompoundRecord",
    "CycleSummary",
    "LoopResult",
    "DMTALoop",
    "build_report_payload",
    "render_report_markdown",
    "write_run_report",
]
