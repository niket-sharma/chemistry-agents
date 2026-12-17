"""Release criteria evaluation gate for CI and nightly regression checks (Phase 8).

Usage:
    python -m chemistry_agents.evals.gate \
        --criteria configs/release_criteria.yaml \
        --out eval_results/smoke
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import yaml

from ..chemstore.tanimoto import C_EXTENSION_AVAILABLE, topk
from ..loop.config import DMTAConfig
from ..loop.orchestrator import DMTALoop
from .runner import evaluate_runs


@dataclass
class CriterionResult:
    """Pass/fail record for one release criterion."""

    name: str
    passed: bool
    measured: Any
    threshold: Any
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GateReport:
    """Aggregated release-gate report suitable for JSON artifacts and PR comments."""

    evaluated_at: str
    criteria_path: str
    all_passed: bool
    chemstore_backend: str
    criteria: List[CriterionResult] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluated_at": self.evaluated_at,
            "criteria_path": self.criteria_path,
            "all_passed": self.all_passed,
            "chemstore_backend": self.chemstore_backend,
            "metrics": self.metrics,
            "criteria": [c.to_dict() for c in self.criteria],
        }


def _benchmark_chemstore_t0_p95(n_rows: int = 10_000, n_queries: int = 20, seed: int = 0) -> tuple[str, float]:
    """Measure T0 (10^4 packed fingerprints, k=100) similarity search p95 latency in ms."""
    rng = np.random.default_rng(seed)
    db = rng.integers(0, 1 << 64, size=(n_rows, 32), dtype=np.uint64)
    q = rng.integers(0, 1 << 64, size=(32,), dtype=np.uint64)
    backend = "c" if C_EXTENSION_AVAILABLE else "numpy"

    # Warmup
    topk(q, db, k=100, backend=backend)

    latencies_ms: List[float] = []
    for _ in range(n_queries):
        t0 = time.perf_counter()
        topk(q, db, k=100, backend=backend)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return backend, round(float(np.percentile(latencies_ms, 95)), 4)


def _extract_check_rates(summary: Dict[str, Any]) -> Dict[str, float]:
    """Extract aggregate validity, tool fidelity, budget honesty, route integrity, and max cost."""
    validity_rates: List[float] = []
    tool_pass_flags: List[float] = []
    budget_pass_flags: List[float] = []
    route_pass_flags: List[float] = []
    max_cost_usd = 0.0

    for run_info in summary.get("runs", {}).values():
        for chk in run_info.get("checks", []):
            name = chk.get("check_name")
            metrics = chk.get("metrics", {}) or {}
            if name == "smiles_validity":
                validity_rates.append(float(metrics.get("validity_rate", 1.0 if chk.get("passed") else 0.0)))
            elif name == "tool_argument_fidelity":
                tool_pass_flags.append(1.0 if chk.get("passed") else 0.0)
            elif name == "budget_honesty":
                budget_pass_flags.append(1.0 if chk.get("passed") else 0.0)
                cost = metrics.get("recorded_cost_usd")
                if isinstance(cost, (int, float)):
                    max_cost_usd = max(max_cost_usd, float(cost))
            elif name == "route_integrity":
                route_pass_flags.append(1.0 if chk.get("passed") else 0.0)

    return {
        "smiles_validity": round(min(validity_rates) if validity_rates else 1.0, 4),
        "tool_argument_fidelity": round(min(tool_pass_flags) if tool_pass_flags else 1.0, 4),
        "budget_honesty": round(min(budget_pass_flags) if budget_pass_flags else 1.0, 4),
        "route_integrity": round(min(route_pass_flags) if route_pass_flags else 1.0, 4),
        "max_loop_cost_usd": round(max_cost_usd, 6),
    }


def render_gate_markdown(report: GateReport) -> str:
    """Render concise Markdown summary suitable for CI logs and PR comments."""
    status_badge = "PASS" if report.all_passed else "FAIL"
    lines = [
        f"## Release Criteria Gate — **{status_badge}**",
        "",
        f"- **Evaluated at (UTC):** `{report.evaluated_at}`",
        f"- **Criteria config:** `{report.criteria_path}`",
        f"- **ChemStore backend:** `{report.chemstore_backend}`",
        "",
        "| Criterion | Status | Measured | Threshold | Details |",
        "|---|---|---:|---:|---|",
    ]
    for c in report.criteria:
        st = "PASS" if c.passed else "FAIL"
        lines.append(f"| `{c.name}` | **{st}** | `{c.measured}` | `{c.threshold}` | {c.message} |")
    lines.append("")
    return "\n".join(lines)


def evaluate_release_gate(
    criteria_path: Path | str = "configs/release_criteria.yaml",
    *,
    out_dir: Optional[Path | str] = None,
    runs_dir: Optional[Path | str] = None,
    metric_overrides: Optional[Dict[str, Any]] = None,
    scorer_fn: Optional[Callable[[Any], Any]] = None,
) -> GateReport:
    """Execute smoke DMTA runs, routing eval, T0 search latency check, and model-card gate.

    ``metric_overrides`` is supported for deterministic regression testing (verifying the gate
    blocks degraded metrics with readable failure reasons).
    """
    c_path = Path(criteria_path)
    cfg = yaml.safe_load(c_path.read_text(encoding="utf-8")) or {}
    fixtures = cfg.get("fixtures", {})
    th = cfg.get("thresholds", {})

    smoke_cfg_path = Path(fixtures.get("dmta_smoke_config", "data/evals/smoke/dmta_smoke.yaml"))
    routing_path = Path(fixtures.get("routing_dataset", "data/evals/routing_v1.jsonl"))
    cards_dir = Path(fixtures.get("model_cards_dir", "docs/v2/model_cards"))

    # 1. Run two identical deterministic smoke DMTA runs (verifies determinism + all trajectory checks)
    tmp_ctx = tempfile.TemporaryDirectory() if runs_dir is None else None
    active_runs_dir = Path(runs_dir) if runs_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
    try:
        if runs_dir is None or not any(active_runs_dir.glob("*/manifest.json")):
            for run_idx in range(2):
                camp_cfg = DMTAConfig.from_yaml(smoke_cfg_path)
                camp_cfg.runs_dir = str(active_runs_dir)
                orch = DMTALoop(camp_cfg, predictors=scorer_fn() if scorer_fn else None)
                orch.run(run_id=f"smoke_det_{run_idx}")

        eval_summary = evaluate_runs(
            active_runs_dir,
            routing_dataset=routing_path,
            min_routing_accuracy=float(th.get("routing_accuracy_min", 0.95)),
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    rates = _extract_check_rates(eval_summary)
    det_checks = eval_summary.get("determinism", [])
    det_passed = bool(det_checks) and all(c.get("passed", False) for c in det_checks)
    routing_acc = float((eval_summary.get("routing") or {}).get("accuracy", 0.0))

    # 2. Measure ChemStore T0 search latency
    backend, t0_p95_ms = _benchmark_chemstore_t0_p95()
    latency_limit = float(
        th.get("chemstore_t0_p95_ms_c", 1.0) if backend == "c" else th.get("chemstore_t0_p95_ms_numpy", 45.0)
    )

    # 3. Verify required production model cards exist and are non-empty
    required_cards = list(th.get("required_production_model_cards", []))
    missing_cards = [
        name for name in required_cards if not (cards_dir / name).is_file() or (cards_dir / name).stat().st_size == 0
    ]
    cards_ok = len(missing_cards) == 0

    measured: Dict[str, Any] = {
        "smiles_validity": rates["smiles_validity"],
        "tool_argument_fidelity": rates["tool_argument_fidelity"],
        "budget_honesty": rates["budget_honesty"],
        "route_integrity": rates["route_integrity"],
        "routing_accuracy": round(routing_acc, 4),
        "determinism_passed": det_passed,
        "max_loop_cost_usd": rates["max_loop_cost_usd"],
        "chemstore_t0_p95_ms": t0_p95_ms,
        "missing_model_cards": missing_cards,
        "model_cards_ok": cards_ok,
    }
    if metric_overrides:
        measured.update(metric_overrides)

    # 4. Compare measured values against declared thresholds
    criteria_results: List[CriterionResult] = []

    def _check_min(name: str, val: float, limit: float) -> None:
        ok = val >= limit
        msg = "meets minimum" if ok else f"{name}={val:.4f} dropped below minimum {limit:.4f}"
        criteria_results.append(CriterionResult(name, ok, val, f">= {limit}", msg))

    def _check_max(name: str, val: float, limit: float) -> None:
        ok = val <= limit
        msg = "within ceiling" if ok else f"{name}={val:.4f} exceeded ceiling {limit:.4f}"
        criteria_results.append(CriterionResult(name, ok, val, f"<= {limit}", msg))

    _check_min("smiles_validity", float(measured["smiles_validity"]), float(th.get("smiles_validity_min", 0.99)))
    _check_min(
        "tool_argument_fidelity",
        float(measured["tool_argument_fidelity"]),
        float(th.get("tool_argument_fidelity_min", 1.0)),
    )
    _check_min("budget_honesty", float(measured["budget_honesty"]), float(th.get("budget_honesty_min", 1.0)))
    _check_min("route_integrity", float(measured["route_integrity"]), float(th.get("route_integrity_min", 1.0)))
    _check_min("routing_accuracy", float(measured["routing_accuracy"]), float(th.get("routing_accuracy_min", 0.95)))

    det_req = bool(th.get("determinism_required", True))
    det_val = bool(measured["determinism_passed"])
    criteria_results.append(
        CriterionResult(
            "determinism",
            (det_val or not det_req),
            "pass" if det_val else "fail",
            "pass" if det_req else "optional",
            "identical trajectories across seed=0 runs" if det_val else "non-deterministic divergence detected",
        )
    )

    _check_max("max_loop_cost_usd", float(measured["max_loop_cost_usd"]), float(th.get("max_loop_cost_usd", 0.10)))
    _check_max("chemstore_t0_p95_ms", float(measured["chemstore_t0_p95_ms"]), latency_limit)

    cards_req = bool(th.get("require_model_cards_for_production", True))
    cards_val = bool(measured["model_cards_ok"])
    missing = measured.get("missing_model_cards", [])
    criteria_results.append(
        CriterionResult(
            "production_model_cards",
            (cards_val or not cards_req),
            "present" if cards_val else f"missing: {missing}",
            "required" if cards_req else "optional",
            f"verified {len(required_cards)} model card(s)" if cards_val else f"missing model cards: {missing}",
        )
    )

    all_passed = all(c.passed for c in criteria_results)
    report = GateReport(
        evaluated_at=datetime.now(timezone.utc).isoformat(),
        criteria_path=str(c_path),
        all_passed=all_passed,
        chemstore_backend=backend,
        criteria=criteria_results,
        metrics=measured,
    )

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "gate_report.json").write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        (out_p / "gate_summary.md").write_text(render_gate_markdown(report), encoding="utf-8")

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Enforce declared release criteria against smoke evaluation suite.")
    parser.add_argument("--criteria", default="configs/release_criteria.yaml", help="Path to release_criteria.yaml")
    parser.add_argument("--out", default="eval_results/smoke", help="Output directory for gate_report.json/md")
    parser.add_argument("--runs-dir", default=None, help="Optional existing runs directory (otherwise runs smoke)")
    args = parser.parse_args(argv)

    report = evaluate_release_gate(args.criteria, out_dir=args.out, runs_dir=args.runs_dir)
    if not report.all_passed:
        print("RELEASE GATE FAILED:", file=sys.stderr)
        for c in report.criteria:
            if not c.passed:
                print(f"  - {c.name}: {c.message} (measured={c.measured}, threshold={c.threshold})", file=sys.stderr)
        return 1

    print(
        f"RELEASE GATE PASSED ({len(report.criteria)}/{len(report.criteria)} criteria, "
        f"backend={report.chemstore_backend}) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
