"""Agent-level evaluation harness, trajectory checks, failure taxonomy, and routing eval (v2 Phase 4)."""

from .checks import (
    check_budget_honesty,
    check_constraint_respect,
    check_convergence_and_budget_stops,
    check_determinism,
    check_no_phantom_properties,
    check_route_integrity,
    check_scorer_identity,
    check_smiles_validity,
    check_tool_argument_fidelity,
    check_tool_errors,
    evaluate_run_dir,
)
from .routing_eval import (
    DEFAULT_ROUTING_DATASET,
    ROUTING_LABELS,
    RoutingExample,
    evaluate_routing,
    load_routing_dataset,
)
from .runner import discover_run_dirs, evaluate_runs, render_summary_markdown
from .taxonomy import CheckFailure, CheckResult, FAILURE_CATEGORIES, VALID_FAILURE_CATEGORIES, aggregate_taxonomy

__all__ = [
    "FAILURE_CATEGORIES",
    "VALID_FAILURE_CATEGORIES",
    "CheckFailure",
    "CheckResult",
    "aggregate_taxonomy",
    "check_smiles_validity",
    "check_tool_argument_fidelity",
    "check_tool_errors",
    "check_scorer_identity",
    "check_constraint_respect",
    "check_budget_honesty",
    "check_no_phantom_properties",
    "check_route_integrity",
    "check_convergence_and_budget_stops",
    "check_determinism",
    "evaluate_run_dir",
    "ROUTING_LABELS",
    "DEFAULT_ROUTING_DATASET",
    "RoutingExample",
    "load_routing_dataset",
    "evaluate_routing",
    "discover_run_dirs",
    "evaluate_runs",
    "render_summary_markdown",
]
