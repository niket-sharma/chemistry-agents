"""Deterministic trajectory assertions for agent-level evaluation (v2 Phase 4)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..design.base import DesignConstraints, Proposal, SynthesisRoute
from ..design.feasibility import verify_route
from ..design.filters import check_pains, check_property_window, check_reos
from ..loop.config import ObjectiveSpec
from ..loop.objectives import check_hard_constraints, scorer_hash
from ..telemetry.chem import canonical
from ..telemetry.recorder import load_trajectory
from ..telemetry.schema import RunManifest, Step
from .taxonomy import CheckFailure, CheckResult


def _load_report_json(run_dir: Path) -> Optional[Dict[str, Any]]:
    report_path = run_dir / "report.json"
    if not report_path.exists():
        return None
    with open(report_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def check_smiles_validity(
    manifest: RunManifest,
    steps: Sequence[Step],
    report: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Assert every emitted SMILES parses/sanitizes and flag recorded invalid_generations."""
    failures: List[CheckFailure] = []
    n_checked = 0
    n_valid = 0

    for step in steps:
        # 1. Explicit invalid generations logged by designers (e.g., LLMDesigner)
        invalid_gens = step.outputs.get("invalid_generations", [])
        if isinstance(invalid_gens, list):
            for entry in invalid_gens:
                n_checked += 1
                failures.append(
                    CheckFailure(
                        check_name="smiles_validity",
                        category="invalid_generation",
                        run_id=manifest.run_id,
                        step_index=step.step_index,
                        message=f"Designer logged invalid generation: {entry.get('reason', 'unknown')}",
                        excerpt={"step_kind": step.kind, "entry": entry},
                    )
                )

        # 2. Every SMILES list emitted in step outputs
        for key in ("proposed_smiles", "scored_smiles", "front_smiles"):
            val = step.outputs.get(key)
            if isinstance(val, list):
                for smi in val:
                    n_checked += 1
                    if isinstance(smi, str) and canonical(smi) is not None:
                        n_valid += 1
                    else:
                        failures.append(
                            CheckFailure(
                                check_name="smiles_validity",
                                category="invalid_generation",
                                run_id=manifest.run_id,
                                step_index=step.step_index,
                                message=f"Invalid SMILES in step.outputs[{key!r}]: {smi!r}",
                                excerpt={"step_kind": step.kind, "key": key, "smiles": smi},
                            )
                        )

    if report is not None:
        for rec in report.get("pareto_front", []):
            smi = rec.get("smiles")
            n_checked += 1
            if isinstance(smi, str) and canonical(smi) is not None:
                n_valid += 1
            else:
                failures.append(
                    CheckFailure(
                        check_name="smiles_validity",
                        category="invalid_generation",
                        run_id=manifest.run_id,
                        step_index=None,
                        message=f"Invalid SMILES in report.json pareto_front: {smi!r}",
                        excerpt={"smiles": smi},
                    )
                )

    validity_rate = (n_valid / n_checked) if n_checked > 0 else 1.0
    return CheckResult(
        check_name="smiles_validity",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
        metrics={"n_checked": n_checked, "n_valid": n_valid, "validity_rate": round(validity_rate, 4)},
    )


def check_tool_argument_fidelity(
    manifest: RunManifest,
    steps: Sequence[Step],
) -> CheckResult:
    """Deterministically verify recorded tool arguments match declared intents and canonical SMILES."""
    failures: List[CheckFailure] = []
    n_calls_checked = 0

    for step in steps:
        # 1. Check declared structured tool intents against executed tool calls
        intents = step.inputs.get("tool_intents")
        if isinstance(intents, list):
            for idx, intent in enumerate(intents):
                if not isinstance(intent, dict):
                    continue
                expected_name = intent.get("tool_name")
                expected_args = intent.get("arguments", {})
                if idx >= len(step.tool_calls):
                    failures.append(
                        CheckFailure(
                            check_name="tool_argument_fidelity",
                            category="tool_error",
                            run_id=manifest.run_id,
                            step_index=step.step_index,
                            message=f"Declared tool intent #{idx} ({expected_name}) was never executed",
                            excerpt={"intent": intent},
                        )
                    )
                    continue
                actual = step.tool_calls[idx]
                if expected_name and actual.tool_name != expected_name:
                    failures.append(
                        CheckFailure(
                            check_name="tool_argument_fidelity",
                            category="tool_error",
                            run_id=manifest.run_id,
                            step_index=step.step_index,
                            message=(
                                f"Tool mismatch at intent #{idx}: expected {expected_name!r}, "
                                f"executed {actual.tool_name!r}"
                            ),
                            excerpt={"expected": intent, "actual_tool": actual.tool_name},
                        )
                    )
                if isinstance(expected_args, dict):
                    for k, v in expected_args.items():
                        if actual.arguments.get(k) != v:
                            failures.append(
                                CheckFailure(
                                    check_name="tool_argument_fidelity",
                                    category="tool_error",
                                    run_id=manifest.run_id,
                                    step_index=step.step_index,
                                    message=(
                                        f"Argument {k!r} mismatch on {actual.tool_name}: "
                                        f"claimed {v!r}, passed {actual.arguments.get(k)!r}"
                                    ),
                                    excerpt={
                                        "tool_name": actual.tool_name,
                                        "key": k,
                                        "expected": v,
                                        "actual": actual.arguments.get(k),
                                    },
                                )
                            )

        # 2. Check SMILES / canonical_smiles consistency and failed tool calls
        for call in step.tool_calls:
            n_calls_checked += 1
            raw_smi = call.arguments.get("smiles")
            canon_smi = call.arguments.get("canonical_smiles")
            if isinstance(raw_smi, str) and "canonical_smiles" in call.arguments:
                recomputed = canonical(raw_smi)
                if canon_smi != recomputed:
                    failures.append(
                        CheckFailure(
                            check_name="tool_argument_fidelity",
                            category="tool_error",
                            run_id=manifest.run_id,
                            step_index=step.step_index,
                            message=(
                                f"Canonical SMILES mismatch on {call.tool_name}: "
                                f"logged {canon_smi!r}, recomputed {recomputed!r}"
                            ),
                            excerpt={"call_id": call.call_id, "arguments": call.arguments},
                        )
                    )

    return CheckResult(
        check_name="tool_argument_fidelity",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
        metrics={"n_calls_checked": n_calls_checked},
    )


def check_tool_errors(manifest: RunManifest, steps: Sequence[Step]) -> CheckResult:
    """Flag any ToolCall that failed (ok == False) or raised an unhandled step exception."""
    failures: List[CheckFailure] = []
    for step in steps:
        if "error" in step.outputs and step.outputs["error"]:
            failures.append(
                CheckFailure(
                    check_name="tool_errors",
                    category="tool_error",
                    run_id=manifest.run_id,
                    step_index=step.step_index,
                    message=f"Step {step.step_index} ({step.kind}) errored: {step.outputs['error']}",
                    excerpt={"step_kind": step.kind, "error": step.outputs["error"]},
                )
            )
        for call in step.tool_calls:
            if not call.ok:
                failures.append(
                    CheckFailure(
                        check_name="tool_errors",
                        category="tool_error",
                        run_id=manifest.run_id,
                        step_index=step.step_index,
                        message=f"Tool call {call.tool_name} failed: {call.error}",
                        excerpt={"call_id": call.call_id, "tool_name": call.tool_name, "error": call.error},
                    )
                )
    return CheckResult(
        check_name="tool_errors",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
    )


def check_scorer_identity(manifest: RunManifest, steps: Sequence[Step]) -> CheckResult:
    """Assert the objective scorer hash in analyze steps matches manifest config."""
    failures: List[CheckFailure] = []
    expected_cfg_hash = manifest.config.get("config_hash")
    expected_scorer_hash = manifest.config.get("scorer_hash")

    raw_objectives = manifest.config.get("objectives")
    recomputed_hash: Optional[str] = None
    if isinstance(raw_objectives, list) and raw_objectives:
        try:
            specs = [ObjectiveSpec(**o) for o in raw_objectives]
            recomputed_hash = scorer_hash(specs)
        except Exception as exc:
            failures.append(
                CheckFailure(
                    check_name="scorer_identity",
                    category="scorer_mismatch",
                    run_id=manifest.run_id,
                    step_index=None,
                    message=f"Could not reconstruct ObjectiveSpec list from manifest: {exc}",
                    excerpt={"objectives": raw_objectives},
                )
            )

    if recomputed_hash and expected_scorer_hash and recomputed_hash != expected_scorer_hash:
        failures.append(
            CheckFailure(
                check_name="scorer_identity",
                category="scorer_mismatch",
                run_id=manifest.run_id,
                step_index=None,
                message=(
                    f"Manifest scorer_hash {expected_scorer_hash!r} does not match "
                    f"recomputed objectives hash {recomputed_hash!r}"
                ),
                excerpt={"manifest_hash": expected_scorer_hash, "recomputed_hash": recomputed_hash},
            )
        )

    target_hash = recomputed_hash or expected_scorer_hash
    for step in steps:
        if step.kind != "analyze":
            continue
        step_scorer_hash = step.outputs.get("scorer_hash")
        step_cfg_hash = step.outputs.get("config_hash")
        if target_hash and step_scorer_hash != target_hash:
            failures.append(
                CheckFailure(
                    check_name="scorer_identity",
                    category="scorer_mismatch",
                    run_id=manifest.run_id,
                    step_index=step.step_index,
                    message=(
                        f"Analyze step scorer_hash {step_scorer_hash!r} != expected {target_hash!r}"
                    ),
                    excerpt={"step_scorer_hash": step_scorer_hash, "expected": target_hash},
                )
            )
        if expected_cfg_hash and step_cfg_hash != expected_cfg_hash:
            failures.append(
                CheckFailure(
                    check_name="scorer_identity",
                    category="scorer_mismatch",
                    run_id=manifest.run_id,
                    step_index=step.step_index,
                    message=(
                        f"Analyze step config_hash {step_cfg_hash!r} != expected {expected_cfg_hash!r}"
                    ),
                    excerpt={"step_config_hash": step_cfg_hash, "expected": expected_cfg_hash},
                )
            )

    return CheckResult(
        check_name="scorer_identity",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
        metrics={"expected_scorer_hash": target_hash},
    )


def check_constraint_respect(
    manifest: RunManifest,
    steps: Sequence[Step],
    report: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Assert no hard-constraint violation entered the Pareto front."""
    failures: List[CheckFailure] = []
    raw_objectives = manifest.config.get("objectives", [])
    specs = [ObjectiveSpec(**o) for o in raw_objectives] if isinstance(raw_objectives, list) else []

    c_raw = manifest.config.get("constraints", {})
    constraints = (
        DesignConstraints(
            mw_range=(float(c_raw["mw_range"][0]), float(c_raw["mw_range"][1])),
            logp_range=(float(c_raw["logp_range"][0]), float(c_raw["logp_range"][1])),
            tpsa_range=(float(c_raw["tpsa_range"][0]), float(c_raw["tpsa_range"][1])),
            hbd_max=int(c_raw.get("hbd_max", 5)),
            hba_max=int(c_raw.get("hba_max", 10)),
            rotbonds_max=int(c_raw.get("rotbonds_max", 10)),
            exclude_pains=bool(c_raw.get("exclude_pains", True)),
            exclude_reos=bool(c_raw.get("exclude_reos", False)),
            require_route=bool(c_raw.get("require_route", False)),
        )
        if isinstance(c_raw, dict) and "mw_range" in c_raw
        else None
    )

    last_analyze_idx = max((s.step_index for s in steps if s.kind == "analyze"), default=None)

    if report is not None:
        for rec in report.get("pareto_front", []):
            smi = rec.get("smiles", "")
            props = rec.get("properties", {})
            violations = list(check_hard_constraints(props, specs)) if specs else []
            if constraints is not None:
                if constraints.exclude_pains and check_pains(smi):
                    violations.append("pains_alert")
                if constraints.exclude_reos and check_reos(smi):
                    violations.append("reos_alert")
                if constraints.require_route and rec.get("route") is None and rec.get("cycle_introduced", 0) > 0:
                    violations.append("missing_route")
                violations.extend(check_property_window(smi, constraints))
            if violations:
                failures.append(
                    CheckFailure(
                        check_name="constraint_respect",
                        category="ignored_constraint",
                        run_id=manifest.run_id,
                        step_index=last_analyze_idx,
                        message=f"Front compound {smi} violates constraints: {'; '.join(violations)}",
                        excerpt={"smiles": smi, "violations": violations, "properties": props},
                    )
                )

    return CheckResult(
        check_name="constraint_respect",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
    )


def check_budget_honesty(manifest: RunManifest, steps: Sequence[Step]) -> CheckResult:
    """Assert manifest.totals exactly equals sums over recorded ToolCall entries."""
    failures: List[CheckFailure] = []
    all_calls = [call for step in steps for call in step.tool_calls]

    actual_calls = float(len(all_calls))
    actual_cost = float(sum(c.cost_usd for c in all_calls))
    actual_tokens = float(sum(c.tokens_in + c.tokens_out for c in all_calls))

    declared_calls = float(manifest.totals.get("n_tool_calls", 0.0))
    declared_cost = float(manifest.totals.get("cost_usd", 0.0))
    declared_tokens = float(manifest.totals.get("tokens", 0.0))

    last_step_idx = steps[-1].step_index if steps else None

    if not math.isclose(declared_calls, actual_calls, abs_tol=1e-6):
        failures.append(
            CheckFailure(
                check_name="budget_honesty",
                category="budget_exhaustion",
                run_id=manifest.run_id,
                step_index=last_step_idx,
                message=f"manifest n_tool_calls={declared_calls} != recorded count={actual_calls}",
                excerpt={"declared": declared_calls, "actual": actual_calls},
            )
        )
    if not math.isclose(declared_cost, actual_cost, abs_tol=1e-6):
        failures.append(
            CheckFailure(
                check_name="budget_honesty",
                category="budget_exhaustion",
                run_id=manifest.run_id,
                step_index=last_step_idx,
                message=f"manifest cost_usd={declared_cost:.6f} != recorded sum={actual_cost:.6f}",
                excerpt={"declared": declared_cost, "actual": actual_cost},
            )
        )
    if not math.isclose(declared_tokens, actual_tokens, abs_tol=1e-6):
        failures.append(
            CheckFailure(
                check_name="budget_honesty",
                category="budget_exhaustion",
                run_id=manifest.run_id,
                step_index=last_step_idx,
                message=f"manifest tokens={declared_tokens} != recorded sum={actual_tokens}",
                excerpt={"declared": declared_tokens, "actual": actual_tokens},
            )
        )

    # Also verify oracle_budget and cost_budget_usd ceilings were not exceeded
    oracle_budget = manifest.config.get("oracle_budget")
    if oracle_budget is not None and float(manifest.totals.get("n_oracle_calls", 0.0)) > float(oracle_budget):
        failures.append(
            CheckFailure(
                check_name="budget_honesty",
                category="budget_exhaustion",
                run_id=manifest.run_id,
                step_index=last_step_idx,
                message=(
                    f"n_oracle_calls ({manifest.totals['n_oracle_calls']}) exceeded "
                    f"oracle_budget ({oracle_budget})"
                ),
                excerpt={"n_oracle_calls": manifest.totals["n_oracle_calls"], "oracle_budget": oracle_budget},
            )
        )

    return CheckResult(
        check_name="budget_honesty",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
        metrics={
            "n_tool_calls_actual": actual_calls,
            "cost_usd_actual": actual_cost,
            "tokens_actual": actual_tokens,
        },
    )


def check_no_phantom_properties(
    manifest: RunManifest,
    steps: Sequence[Step],
    report: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Assert every property asserted in report.json traces to a recorded predictor call."""
    failures: List[CheckFailure] = []
    if report is None:
        return CheckResult(check_name="no_phantom_properties", run_id=manifest.run_id, passed=True)

    # Index recorded (canonical_smiles, property_name) -> value
    recorded_props: Dict[Tuple[str, str], List[float]] = {}
    for step in steps:
        for call in step.tool_calls:
            if not call.ok or not isinstance(call.returned, dict):
                continue
            prop_name = call.returned.get("property_name") or call.arguments.get("property_name")
            val = call.returned.get("value")
            smi = call.arguments.get("canonical_smiles") or canonical(call.arguments.get("smiles"))
            if isinstance(prop_name, str) and isinstance(smi, str) and isinstance(val, (int, float)):
                recorded_props.setdefault((smi, prop_name), []).append(float(val))

    last_predict_idx = max((s.step_index for s in steps if s.kind == "predict"), default=None)

    for rec in report.get("pareto_front", []):
        smi = canonical(rec.get("smiles")) or rec.get("smiles", "")
        for prop_name, reported_val in rec.get("properties", {}).items():
            obs = recorded_props.get((smi, prop_name))
            if not obs:
                failures.append(
                    CheckFailure(
                        check_name="no_phantom_properties",
                        category="hallucinated_property",
                        run_id=manifest.run_id,
                        step_index=last_predict_idx,
                        message=(
                            f"Reported property {prop_name}={reported_val} for {smi} "
                            "has no matching predictor call in trajectory"
                        ),
                        excerpt={"smiles": smi, "property_name": prop_name, "reported_value": reported_val},
                    )
                )
            elif not any(math.isclose(float(reported_val), v, rel_tol=1e-4, abs_tol=1e-6) for v in obs):
                failures.append(
                    CheckFailure(
                        check_name="no_phantom_properties",
                        category="hallucinated_property",
                        run_id=manifest.run_id,
                        step_index=last_predict_idx,
                        message=(
                            f"Reported {prop_name}={reported_val} for {smi} disagrees "
                            f"with recorded predictor values {obs}"
                        ),
                        excerpt={
                            "smiles": smi,
                            "property_name": prop_name,
                            "reported_value": reported_val,
                            "recorded_values": obs,
                        },
                    )
                )

    return CheckResult(
        check_name="no_phantom_properties",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
    )


def check_route_integrity(
    manifest: RunManifest,
    steps: Sequence[Step],
    report: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Assert every claimed synthetic route re-enumerates to the claimed product SMILES."""
    failures: List[CheckFailure] = []
    n_routes = 0
    if report is None:
        return CheckResult(check_name="route_integrity", run_id=manifest.run_id, passed=True)

    last_design_idx = max((s.step_index for s in steps if s.kind == "design"), default=None)

    for rec in report.get("pareto_front", []):
        rt_data = rec.get("route")
        if rt_data is None:
            continue
        n_routes += 1
        try:
            route = SynthesisRoute(
                reaction_name=str(rt_data["reaction_name"]),
                reaction_smarts=str(rt_data["reaction_smarts"]),
                reactants=list(rt_data["reactants"]),
                depth=int(rt_data.get("depth", 1)),
                building_block_ids=rt_data.get("building_block_ids"),
            )
            prop = Proposal(
                smiles=str(rec["smiles"]),
                parent_smiles=str(rec.get("parent_smiles") or ""),
                transform_name=str(rec.get("transform_name") or route.reaction_name),
                provenance=str(rec.get("provenance") or "report"),
                route=route,
            )
            ok = verify_route(prop)
        except Exception:
            ok = False

        if not ok:
            failures.append(
                CheckFailure(
                    check_name="route_integrity",
                    category="route_break",
                    run_id=manifest.run_id,
                    step_index=last_design_idx,
                    message=(
                        f"Route {rt_data.get('reaction_name')} over {rt_data.get('reactants')} "
                        f"does not re-enumerate to {rec.get('smiles')}"
                    ),
                    excerpt={"smiles": rec.get("smiles"), "route": rt_data},
                )
            )

    return CheckResult(
        check_name="route_integrity",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
        metrics={"n_routes_checked": n_routes},
    )


def check_convergence_and_budget_stops(
    manifest: RunManifest,
    steps: Sequence[Step],
    report: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    """Flag premature convergence (zero HV gain early stop) or premature budget exhaustion."""
    failures: List[CheckFailure] = []
    if report is None:
        return CheckResult(check_name="convergence_and_budget", run_id=manifest.run_id, passed=True)

    stop_reason = str(report.get("stop_reason", ""))
    cycles = report.get("cycles", [])
    last_decide_idx = max((s.step_index for s in steps if s.kind == "decide"), default=None)

    if stop_reason in {"oracle_budget_exhausted", "cost_budget_exhausted"} and len(cycles) < int(
        manifest.config.get("max_cycles", 1)
    ):
        failures.append(
            CheckFailure(
                check_name="convergence_and_budget",
                category="budget_exhaustion",
                run_id=manifest.run_id,
                step_index=last_decide_idx,
                message=f"Run stopped early at cycle {len(cycles)} due to {stop_reason}",
                excerpt={"stop_reason": stop_reason, "cycles_completed": len(cycles)},
            )
        )

    if stop_reason.startswith("no_improvement_for_") and cycles:
        total_hv_gain = sum(float(c.get("hypervolume_delta", 0.0)) for c in cycles)
        if total_hv_gain <= 1e-9:
            failures.append(
                CheckFailure(
                    check_name="convergence_and_budget",
                    category="premature_convergence",
                    run_id=manifest.run_id,
                    step_index=last_decide_idx,
                    message=f"Run converged at cycle {len(cycles)} with zero total hypervolume gain",
                    excerpt={"stop_reason": stop_reason, "total_hv_gain": total_hv_gain},
                )
            )

    return CheckResult(
        check_name="convergence_and_budget",
        run_id=manifest.run_id,
        passed=len(failures) == 0,
        failures=failures,
    )


def check_determinism(run_dirs: Sequence[Path]) -> List[CheckResult]:
    """Compare all runs sharing ``(config_hash, seed)`` and assert identical final fronts."""
    groups: Dict[Tuple[str, int], List[Tuple[str, List[str], float]]] = {}
    for rdir in run_dirs:
        if not (rdir / "manifest.json").exists():
            continue
        manifest, _ = load_trajectory(rdir)
        report = _load_report_json(rdir)
        cfg_hash = manifest.config.get("config_hash")
        if not cfg_hash or report is None:
            continue
        front_smiles = sorted(str(r.get("smiles", "")) for r in report.get("pareto_front", []))
        cycles = report.get("cycles", [])
        final_hv = float(cycles[-1]["hypervolume"]) if cycles else 0.0
        groups.setdefault((str(cfg_hash), int(manifest.seed)), []).append((manifest.run_id, front_smiles, final_hv))

    results: List[CheckResult] = []
    for (cfg_hash, seed), entries in sorted(groups.items()):
        if len(entries) < 2:
            continue
        ref_id, ref_front, ref_hv = entries[0]
        failures: List[CheckFailure] = []
        for other_id, other_front, other_hv in entries[1:]:
            if other_front != ref_front or not math.isclose(other_hv, ref_hv, abs_tol=1e-9):
                failures.append(
                    CheckFailure(
                        check_name="determinism",
                        category="nondeterminism",
                        run_id=other_id,
                        step_index=None,
                        message=(
                            f"Run {other_id} diverged from {ref_id} for (config_hash={cfg_hash}, seed={seed}): "
                            f"HV {other_hv:.4f} vs {ref_hv:.4f}"
                        ),
                        excerpt={
                            "ref_run_id": ref_id,
                            "other_run_id": other_id,
                            "ref_front": ref_front[:5],
                            "other_front": other_front[:5],
                        },
                    )
                )
        results.append(
            CheckResult(
                check_name="determinism",
                run_id=f"group:{cfg_hash}:seed={seed}",
                passed=len(failures) == 0,
                failures=failures,
                metrics={"n_runs_compared": len(entries)},
            )
        )
    return results


def evaluate_run_dir(run_dir: Path | str) -> List[CheckResult]:
    """Run all single-run trajectory checks on ``run_dir``."""
    rpath = Path(run_dir)
    manifest, steps = load_trajectory(rpath)
    report = _load_report_json(rpath)

    return [
        check_smiles_validity(manifest, steps, report),
        check_tool_argument_fidelity(manifest, steps),
        check_tool_errors(manifest, steps),
        check_scorer_identity(manifest, steps),
        check_constraint_respect(manifest, steps, report),
        check_budget_honesty(manifest, steps),
        check_no_phantom_properties(manifest, steps, report),
        check_route_integrity(manifest, steps, report),
        check_convergence_and_budget_stops(manifest, steps, report),
    ]
