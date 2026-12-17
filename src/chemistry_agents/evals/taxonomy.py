"""Failure taxonomy classification and aggregate statistics for agent evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

FAILURE_CATEGORIES = (
    "invalid_generation",
    "hallucinated_property",
    "ignored_constraint",
    "premature_convergence",
    "budget_exhaustion",
    "tool_error",
    "routing_error",
    "scorer_mismatch",
    "route_break",
    "nondeterminism",
)

VALID_FAILURE_CATEGORIES = frozenset(FAILURE_CATEGORIES)


@dataclass
class CheckFailure:
    """Single localized failure pointing to an exact offending step in a trajectory."""

    check_name: str
    category: str
    run_id: str
    step_index: Optional[int]
    message: str
    excerpt: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.category not in VALID_FAILURE_CATEGORIES:
            raise ValueError(
                f"Unknown failure category {self.category!r}; expected one of {FAILURE_CATEGORIES}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_name": self.check_name,
            "category": self.category,
            "run_id": self.run_id,
            "step_index": self.step_index,
            "message": self.message,
            "excerpt": self.excerpt,
        }


@dataclass
class CheckResult:
    """Result of running one trajectory check on a run or run group."""

    check_name: str
    run_id: str
    passed: bool
    failures: List[CheckFailure] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_name": self.check_name,
            "run_id": self.run_id,
            "passed": self.passed,
            "n_failures": len(self.failures),
            "failures": [f.to_dict() for f in self.failures],
            "metrics": dict(self.metrics),
        }


def aggregate_taxonomy(
    check_results: Sequence[CheckResult],
    *,
    n_runs: int,
) -> Dict[str, Any]:
    """Compute per-category failure counts, per-run rates, and worked examples."""
    counts: Dict[str, int] = {cat: 0 for cat in FAILURE_CATEGORIES}
    runs_affected: Dict[str, set[str]] = {cat: set() for cat in FAILURE_CATEGORIES}
    examples: Dict[str, List[Dict[str, Any]]] = {cat: [] for cat in FAILURE_CATEGORIES}

    total_failures = 0
    for res in check_results:
        for fail in res.failures:
            counts[fail.category] += 1
            runs_affected[fail.category].add(fail.run_id)
            total_failures += 1
            if len(examples[fail.category]) < 3:
                examples[fail.category].append(fail.to_dict())

    denom_runs = max(1, n_runs)
    per_category: Dict[str, Dict[str, Any]] = {}
    for cat in FAILURE_CATEGORIES:
        n_affected = len(runs_affected[cat])
        per_category[cat] = {
            "count": counts[cat],
            "runs_affected": n_affected,
            "run_rate": round(n_affected / denom_runs, 4),
            "examples": examples[cat],
        }

    return {
        "n_runs": n_runs,
        "total_checks": len(check_results),
        "failed_checks": sum(1 for r in check_results if not r.passed),
        "total_failures": total_failures,
        "categories": per_category,
    }
