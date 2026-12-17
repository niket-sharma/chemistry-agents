"""Tests for Phase 3 closed-loop DMTA orchestrator, Pareto scoring, gated review, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from unittest.mock import Mock
import pytest

from chemistry_agents.agents import DrugDiscoveryAgent
from chemistry_agents.agents.base_agent import AgentConfig
from chemistry_agents.design import DesignConstraints
from chemistry_agents.loop import (
    DMTAConfig,
    DMTALoop,
    ObjectiveSpec,
    dominated_hypervolume,
    pareto_front_indices,
)
from chemistry_agents.loop.cli import main as loop_cli_main
from chemistry_agents.telemetry import canonical, load_trajectory

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestObjectivesAndHypervolume:
    """Unit tests for multi-objective Pareto front and exact hypervolume."""

    def test_hypervolume_exact_2d_and_monotonic_3d(self):
        # Single point (0.5, 0.5) -> area 0.25
        assert dominated_hypervolume([(0.5, 0.5)]) == pytest.approx(0.25)
        # Two non-dominated points (0.8, 0.4) and (0.4, 0.8) -> 0.8*0.4 + 0.4*(0.8-0.4) = 0.48
        assert dominated_hypervolume([(0.8, 0.4), (0.4, 0.8)]) == pytest.approx(0.48)

        # Adding a non-dominated 3D point strictly increases hypervolume
        hv1 = dominated_hypervolume([(0.5, 0.5, 0.5)])
        hv2 = dominated_hypervolume([(0.5, 0.5, 0.5), (0.8, 0.4, 0.6)])
        hv3 = dominated_hypervolume([(0.5, 0.5, 0.5), (0.8, 0.4, 0.6), (0.3, 0.3, 0.3)])
        assert hv1 == pytest.approx(0.125)
        assert hv2 > hv1
        assert hv3 == pytest.approx(hv2)  # dominated point doesn't change HV

    def test_pareto_front_indices(self):
        vecs = [(0.9, 0.2), (0.5, 0.5), (0.2, 0.9), (0.4, 0.4)]
        front = pareto_front_indices(vecs)
        assert set(front) == {0, 1, 2}


class TestDMTALoop:
    """Integration tests for closed-loop DMTA execution."""

    def _make_stub_config(self, tmp_path: Path, **overrides) -> DMTAConfig:
        kwargs = dict(
            target_id="stub_target",
            starting_series=["CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CC(=O)Oc1ccccc1C(=O)O"],
            objectives=[
                ObjectiveSpec("qed", "maximize", 0.3, 0.95, weight=1.5, hard_min=0.2),
                ObjectiveSpec("solubility", "maximize", -5.0, -1.0, weight=1.0),
                ObjectiveSpec("sa_score", "minimize", 1.5, 5.0, weight=1.0, hard_max=5.5),
            ],
            max_cycles=2,
            n_proposals_per_cycle=16,
            oracle_budget=300,
            cost_budget_usd=1.0,
            review_mode="auto",
            patience_cycles=3,
            seed=0,
            runs_dir=str(tmp_path),
            constraints=DesignConstraints(mw_range=(100.0, 550.0), exclude_pains=True),
        )
        kwargs.update(overrides)
        return DMTAConfig(**kwargs)

    def test_two_cycle_run_emits_trajectory_and_nondecreasing_hypervolume(self, tmp_path):
        cfg = self._make_stub_config(tmp_path, max_cycles=2)
        loop = DMTALoop(cfg)
        result = loop.run(run_id="two_cycle_stub")

        assert len(result.cycles) == 2
        assert result.cycles[0].hypervolume <= result.cycles[1].hypervolume + 1e-12
        assert result.cycles[0].hypervolume_delta >= -1e-12
        assert result.cycles[1].hypervolume_delta >= -1e-12

        # Trajectory + manifest readable
        manifest, steps = load_trajectory(result.run_dir)
        assert manifest.run_id == "two_cycle_stub"
        assert manifest.totals["n_oracle_calls"] > 0
        assert manifest.totals["n_tool_calls"] >= manifest.totals["n_oracle_calls"]
        step_kinds = {s.kind for s in steps}
        assert {"design", "predict", "analyze", "decide"}.issubset(step_kinds)

        # Report files exist and contain required metrics
        assert result.report_md_path.exists()
        assert result.report_json_path.exists()
        md = result.report_md_path.read_text(encoding="utf-8")
        assert "Hypervolume" in md
        assert "Oracle calls" in md
        assert "Total cost (USD)" in md

        # Complete provenance chain for every front compound back to starting_series
        seed_set = {canonical(s) for s in cfg.starting_series}
        assert len(result.pareto_front) >= 1
        for rec in result.pareto_front:
            assert rec.is_compliant
            assert len(rec.provenance_chain) >= 1
            assert rec.provenance_chain[0]["smiles"] in seed_set
            assert rec.provenance_chain[-1]["smiles"] == rec.smiles

    def test_determinism_same_seed_produces_identical_front(self, tmp_path):
        cfg1 = self._make_stub_config(tmp_path, max_cycles=2, seed=7)
        cfg2 = self._make_stub_config(tmp_path, max_cycles=2, seed=7)

        res1 = DMTALoop(cfg1).run(run_id="det_a")
        res2 = DMTALoop(cfg2).run(run_id="det_b")

        assert [r.smiles for r in res1.pareto_front] == [r.smiles for r in res2.pareto_front]
        assert res1.cycles[-1].hypervolume == pytest.approx(res2.cycles[-1].hypervolume)

    def test_gated_review_blocks_and_resumes_and_honors_stop(self, tmp_path):
        cfg = self._make_stub_config(
            tmp_path,
            max_cycles=3,
            n_proposals_per_cycle=8,
            review_mode="gated",
            review_poll_s=0.02,
            review_timeout_s=5.0,
        )
        run_id = "gated_run"
        run_dir = tmp_path / run_id

        # Pre-write cycle 1 decision (approve) and dynamically write cycle 2 decision (stop)
        cycle1_dir = run_dir / "cycle_1"
        cycle1_dir.mkdir(parents=True, exist_ok=True)
        with open(cycle1_dir / "review_decision.json", "w", encoding="utf-8") as fh:
            json.dump({"action": "approve", "reviewer": "tester", "strategy_tags": ["solubility"]}, fh)

        saw_cycle2_request = threading.Event()

        def _reviewer_thread():
            req2 = run_dir / "cycle_2" / "review_request.json"
            dec2 = run_dir / "cycle_2" / "review_decision.json"
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline:
                if req2.exists():
                    saw_cycle2_request.set()
                    time.sleep(0.05)  # Prove loop is actually blocking until decision appears
                    with open(dec2, "w", encoding="utf-8") as fh:
                        json.dump({"action": "stop", "reviewer": "tester", "notes": "sufficient front"}, fh)
                    return
                time.sleep(0.01)

        worker = threading.Thread(target=_reviewer_thread, daemon=True)
        worker.start()

        result = DMTALoop(cfg).run(run_id=run_id)
        worker.join(timeout=5.0)

        assert saw_cycle2_request.is_set()
        assert result.stop_reason == "stopped_by_reviewer"
        assert len(result.cycles) == 2
        assert result.cycles[0].review_action == "approve"
        assert result.cycles[1].review_action == "stop"

        _, steps = load_trajectory(run_dir)
        review_steps = [s for s in steps if s.kind == "review"]
        assert len(review_steps) == 2

    def test_drug_discovery_agent_strategy_prior_wired_into_decide(self, tmp_path):
        advisor = DrugDiscoveryAgent(AgentConfig(device="cpu", log_level="WARNING"))
        advisor.is_loaded = True
        advisor.optimize_lead_compound = Mock(
            return_value={
                "recommended_strategies": [
                    {"area": "solubility", "strategy": "Improve aqueous solubility", "approaches": []}
                ]
            }
        )

        cfg = self._make_stub_config(tmp_path, max_cycles=1, n_proposals_per_cycle=8)
        result = DMTALoop(cfg, lead_advisor=advisor).run(run_id="advisor_wired")

        assert advisor.optimize_lead_compound.called
        assert "solubility" in result.cycles[0].strategy_tags

    def test_hard_constraint_violations_excluded_from_front(self, tmp_path):
        cfg = self._make_stub_config(
            tmp_path,
            max_cycles=1,
            n_proposals_per_cycle=10,
            objectives=[
                ObjectiveSpec("qed", "maximize", 0.3, 0.95, weight=1.0),
                ObjectiveSpec("custom_tox", "minimize", 0.0, 1.0, weight=1.0, hard_max=0.2),
            ],
        )
        # Predict high toxicity (>0.2) for any molecule containing fluorine
        predictors = {
            "custom_tox": lambda s: 0.9 if "F" in s else 0.1,
        }
        result = DMTALoop(cfg, predictors=predictors).run(run_id="hard_constraint")
        assert all("F" not in rec.smiles for rec in result.pareto_front)
        assert all(rec.properties["custom_tox"] <= 0.2 for rec in result.pareto_front)

    def test_akt1_and_drd2_yaml_configs_and_cli(self, tmp_path, capsys):
        akt1_path = PROJECT_ROOT / "configs" / "dmta" / "akt1.yaml"
        drd2_path = PROJECT_ROOT / "configs" / "dmta" / "drd2.yaml"
        assert akt1_path.exists()
        assert drd2_path.exists()

        # Run 5-cycle AKT1 config via CLI
        rc = loop_cli_main(
            [
                "--config",
                str(akt1_path),
                "--seed",
                "0",
                "--runs-dir",
                str(tmp_path),
                "--run-id",
                "akt1_cli_5c",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["target_id"] == "akt1"
        assert out["n_pareto_front"] >= 1
        assert Path(out["report_md"]).exists()
        assert Path(out["report_json"]).exists()

        # Run DRD2 config (2 cycles)
        drd2_cfg = DMTAConfig.from_yaml(drd2_path)
        drd2_cfg.max_cycles = 2
        drd2_cfg.runs_dir = str(tmp_path)
        drd2_res = DMTALoop(drd2_cfg).run(run_id="drd2_2c")
        assert drd2_res.target_id == "drd2"
        assert len(drd2_res.pareto_front) >= 1
        # Verify route-backed proposals exist alongside transform proposals
        assert any(r.route is not None for r in drd2_res.all_compounds.values())
