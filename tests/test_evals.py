"""Tests for Phase 4 agent-level evaluation harness, trajectory checks, taxonomy, and routing eval."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from chemistry_agents.evals import (
    DEFAULT_ROUTING_DATASET,
    FAILURE_CATEGORIES,
    check_budget_honesty,
    check_constraint_respect,
    check_determinism,
    check_no_phantom_properties,
    check_route_integrity,
    check_scorer_identity,
    check_smiles_validity,
    check_tool_argument_fidelity,
    check_tool_errors,
    evaluate_routing,
    evaluate_runs,
    load_routing_dataset,
)
from chemistry_agents.evals.run import main as eval_cli_main
from chemistry_agents.loop import DMTAConfig, DMTALoop, ObjectiveSpec
from chemistry_agents.telemetry import TrajectoryRecorder, load_trajectory


def _make_clean_run(tmp_path: Path, run_id: str = "clean_run", seed: int = 0) -> Path:
    cfg = DMTAConfig(
        target_id="eval_test",
        starting_series=["CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CC(=O)Oc1ccccc1C(=O)O"],
        objectives=[
            ObjectiveSpec("qed", "maximize", 0.3, 0.95, weight=1.5, hard_min=0.2),
            ObjectiveSpec("solubility", "maximize", -5.0, -1.0, weight=1.0),
            ObjectiveSpec("sa_score", "minimize", 1.5, 5.0, weight=1.0, hard_max=5.5),
        ],
        max_cycles=1,
        n_proposals_per_cycle=10,
        oracle_budget=200,
        seed=seed,
        runs_dir=str(tmp_path),
    )
    return DMTALoop(cfg).run(run_id=run_id).run_dir


class TestCleanRunPassesAllChecks:
    """Verify clean Phase 3 runs pass every trajectory check and determinism."""

    def test_clean_runs_pass_cli_and_emit_summary(self, tmp_path, capsys):
        runs_dir = tmp_path / "runs"
        out_dir = tmp_path / "eval_results"
        _make_clean_run(runs_dir, run_id="run_a", seed=0)
        _make_clean_run(runs_dir, run_id="run_b", seed=0)

        rc = eval_cli_main(["--runs", str(runs_dir), "--out", str(out_dir)])
        assert rc == 0
        assert "PASS:" in capsys.readouterr().out

        summary_json = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary_json["all_passed"] is True
        assert summary_json["n_runs"] == 2
        assert set(summary_json["taxonomy"]["categories"].keys()) == set(FAILURE_CATEGORIES)
        assert summary_json["taxonomy"]["total_failures"] == 0
        assert (out_dir / "summary.md").exists()


class TestSabotagedTrajectoriesCaught:
    """Each trajectory check must fail and point to the exact offending step_index on sabotage."""

    def test_smiles_validity_catches_invalid_smiles_in_step(self, tmp_path):
        rec = TrajectoryRecorder(runs_dir=tmp_path)
        rec.start_run(run_id="bad_smiles", seed=0)
        with rec.step("design", inputs={}) as h:
            h.set_outputs({"proposed_smiles": ["CCO", "NOT_A_SMILES((("]})
        rec.finish_run()

        manifest, steps = load_trajectory(tmp_path / "bad_smiles")
        res = check_smiles_validity(manifest, steps)
        assert not res.passed
        assert res.failures[0].category == "invalid_generation"
        assert res.failures[0].step_index == 0

    def test_tool_argument_fidelity_catches_intent_and_canonical_mismatch(self, tmp_path):
        rec = TrajectoryRecorder(runs_dir=tmp_path)
        rec.start_run(run_id="bad_args", seed=0)
        with rec.step(
            "predict",
            inputs={
                "tool_intents": [
                    {"tool_name": "Predictor.qed", "arguments": {"smiles": "CCO"}},
                ]
            },
        ):
            rec.record_tool_call(
                "Predictor.qed",
                {"smiles": "c1ccccc1", "canonical_smiles": "WRONG"},
                {"value": 0.5},
                ok=True,
            )
        rec.finish_run()

        manifest, steps = load_trajectory(tmp_path / "bad_args")
        res = check_tool_argument_fidelity(manifest, steps)
        assert not res.passed
        assert len(res.failures) == 2
        assert all(f.step_index == 0 for f in res.failures)

    def test_tool_errors_catches_failed_call(self, tmp_path):
        rec = TrajectoryRecorder(runs_dir=tmp_path)
        rec.start_run(run_id="tool_err", seed=0)
        with rec.step("predict", inputs={}):
            rec.record_tool_call("Oracle.run", {"smiles": "CCO"}, None, ok=False, error="TimeoutError: boom")
        rec.finish_run()

        manifest, steps = load_trajectory(tmp_path / "tool_err")
        res = check_tool_errors(manifest, steps)
        assert not res.passed
        assert res.failures[0].category == "tool_error"
        assert res.failures[0].step_index == 0

    def test_scorer_identity_catches_tampered_hash(self, tmp_path):
        run_dir = _make_clean_run(tmp_path, run_id="tamper_scorer")
        traj_path = run_dir / "trajectory.jsonl"
        lines = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        tampered_idx = None
        for obj in lines:
            if obj["kind"] == "analyze":
                obj["outputs"]["scorer_hash"] = "deadbeef00000000"
                tampered_idx = obj["step_index"]
                break
        traj_path.write_text("\n".join(json.dumps(o) for o in lines) + "\n", encoding="utf-8")

        manifest, steps = load_trajectory(run_dir)
        res = check_scorer_identity(manifest, steps)
        assert not res.passed
        assert res.failures[0].category == "scorer_mismatch"
        assert res.failures[0].step_index == tampered_idx

    def test_constraint_respect_and_no_phantom_properties_and_route_integrity(self, tmp_path):
        run_dir = _make_clean_run(tmp_path, run_id="tamper_report")
        report_path = run_dir / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))

        # Inject a phantom property, a hard-constraint violation, and a broken route
        report["pareto_front"][0]["properties"]["qed"] = 0.05  # below hard_min=0.2 AND disagrees with trajectory
        report["pareto_front"][0]["properties"]["phantom_prop"] = 99.9
        report["pareto_front"][0]["route"] = {
            "reaction_name": "amide_coupling",
            "reaction_smarts": "[C:1](=[O:2])[OH].[N;H2,H1;!$(NC=O):3]>>[C:1](=[O:2])[N:3]",
            "reactants": ["CC(=O)O", "CCN"],
            "depth": 1,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        manifest, steps = load_trajectory(run_dir)
        c_res = check_constraint_respect(manifest, steps, report)
        p_res = check_no_phantom_properties(manifest, steps, report)
        r_res = check_route_integrity(manifest, steps, report)

        assert not c_res.passed and c_res.failures[0].category == "ignored_constraint"
        assert not p_res.passed and p_res.failures[0].category == "hallucinated_property"
        assert not r_res.passed and r_res.failures[0].category == "route_break"

    def test_budget_honesty_and_cli_nonzero_exit(self, tmp_path, capsys):
        runs_dir = tmp_path / "runs"
        out_dir = tmp_path / "out"
        run_dir = _make_clean_run(runs_dir, run_id="tamper_budget")

        manifest_path = run_dir / "manifest.json"
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        mdata["totals"]["n_tool_calls"] = 9999.0
        manifest_path.write_text(json.dumps(mdata, indent=2), encoding="utf-8")

        manifest, steps = load_trajectory(run_dir)
        b_res = check_budget_honesty(manifest, steps)
        assert not b_res.passed
        assert b_res.failures[0].step_index is not None

        # CLI must exit non-zero and print step_index
        rc = eval_cli_main(["--runs", str(runs_dir), "--out", str(out_dir)])
        assert rc != 0
        stderr = capsys.readouterr().err
        assert "step_index=" in stderr
        assert "budget_honesty" in stderr

    def test_determinism_catches_divergent_pair(self, tmp_path):
        r1 = _make_clean_run(tmp_path, run_id="det_1", seed=11)
        r2 = tmp_path / "det_2"
        shutil.copytree(r1, r2)
        # Mutate run_id and hypervolume in r2
        m_path = r2 / "manifest.json"
        m = json.loads(m_path.read_text(encoding="utf-8"))
        m["run_id"] = "det_2"
        m_path.write_text(json.dumps(m, indent=2), encoding="utf-8")

        rep_path = r2 / "report.json"
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        rep["cycles"][-1]["hypervolume"] = 0.0001
        rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

        det_results = check_determinism([r1, r2])
        assert len(det_results) == 1
        assert not det_results[0].passed
        assert det_results[0].failures[0].category == "nondeterminism"


class TestRoutingEval:
    """Tests for routing_v1.jsonl dataset integrity and routing evaluator."""

    def test_routing_dataset_has_canary_and_at_least_100_queries(self):
        project_root = Path(__file__).resolve().parent.parent
        ds_path = project_root / DEFAULT_ROUTING_DATASET
        examples, meta = load_routing_dataset(ds_path)
        assert len(examples) >= 100
        assert "CANARY:" in str(meta.get("canary", ""))

    def test_routing_eval_produces_accuracy_and_confusion_matrix(self, tmp_path):
        project_root = Path(__file__).resolve().parent.parent
        ds_path = project_root / DEFAULT_ROUTING_DATASET
        report, check = evaluate_routing(ds_path)
        assert report["n_queries"] >= 100
        assert 0.90 <= report["accuracy"] <= 1.0
        assert set(report["confusion_matrix"].keys()) == {"solubility", "toxicity", "bioactivity", "general"}
        assert check.passed is True

        # Also works when invoked via evaluate_runs
        runs_dir = tmp_path / "runs"
        _make_clean_run(runs_dir, run_id="with_routing", seed=0)
        summary = evaluate_runs(runs_dir, out_dir=tmp_path / "out", routing_dataset=ds_path)
        assert summary["all_passed"] is True
        assert summary["routing"]["n_queries"] == report["n_queries"]
