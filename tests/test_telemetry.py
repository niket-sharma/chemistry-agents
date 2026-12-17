"""Tests for v2 Phase 1 trajectory instrumentation."""

from __future__ import annotations

from unittest.mock import Mock
import pytest

from chemistry_agents.agents import (
    DrugDiscoveryAgent,
    UnitOperationConfig,
    UnitOperationsAgent,
)
from chemistry_agents.agents.base_agent import AgentConfig, PredictionResult
from chemistry_agents.telemetry import (
    SCHEMA_VERSION,
    TrajectoryRecorder,
    canonical,
    inchikey,
    is_valid_smiles,
    load_trajectory,
    traced_tool,
    wrap_agent,
)
from chemistry_agents.tools import LAMMPSTool, PubChemTool, SimulationAICoupler
from chemistry_agents.tools.lammps_tool import SimulationResult


class TestCanonicalChem:
    """Tests for canonical SMILES and identity primitives."""

    def test_canonical_equivalence(self):
        assert canonical("OCC") == canonical("CCO")
        assert canonical("C1=CC=CC=C1") == canonical("c1ccccc1")
        assert canonical("  CCO  ") == "CCO"

    def test_canonical_invalid_and_empty(self):
        assert canonical("") is None
        assert canonical("   ") is None
        assert canonical("NOT_A_SMILES") is None
        assert canonical(None) is None
        assert is_valid_smiles("CCO") is True
        assert is_valid_smiles("NOT_A_SMILES") is False

    def test_inchikey_deterministic(self):
        k1 = inchikey("CCO")
        k2 = inchikey("OCC")
        assert k1 is not None
        assert k1 == k2
        assert inchikey("INVALID") is None


class TestTrajectoryRoundTripAndResilience:
    """Tests for TrajectoryRecorder persistence and crash safety."""

    def test_three_steps_five_tool_calls_round_trip(self, tmp_path):
        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        manifest = recorder.start_run(
            run_id="test_run_001",
            seed=42,
            config={"target": "AKT1", "max_cycles": 2},
            model_identifiers={"predictor": "stub_v1"},
            data_versions={"chembl": "34"},
        )
        assert manifest.schema_version == SCHEMA_VERSION

        with recorder.step("plan", inputs={"goal": "improve solubility"}, reasoning="start plan") as s0:
            recorder.record_tool_call(
                "RDKit.MolFromSmiles",
                {"smiles": "CCO"},
                {"valid": True},
                ok=True,
                duration_ms=1.2,
            )
            s0.set_outputs({"planned_steps": 2})

        with recorder.step("predict", inputs={"smiles": ["CCO", "c1ccccc1"]}) as s1:
            recorder.record_tool_call(
                "SolubilityAgent.predict_single",
                {"smiles": "CCO"},
                {"prediction": -0.77},
                ok=True,
                duration_ms=4.5,
                is_oracle_call=True,
            )
            recorder.record_tool_call(
                "SolubilityAgent.predict_single",
                {"smiles": "c1ccccc1"},
                {"prediction": -2.10},
                ok=True,
                duration_ms=3.8,
                is_oracle_call=True,
            )
            recorder.record_tool_call(
                "LLM.propose",
                {"prompt_hash": "abc123"},
                {"proposals": ["CCCO"]},
                ok=True,
                duration_ms=120.0,
                cost_usd=0.0025,
                tokens_in=150,
                tokens_out=50,
            )
            s1.set_outputs({"n_scored": 2})

        with recorder.step("decide", inputs={"cycle": 1}) as s2:
            recorder.record_tool_call(
                "DecisionRule.check_budget",
                {"remaining": 98},
                {"continue": True},
                ok=True,
                duration_ms=0.3,
            )
            s2.set_outputs({"decision": "continue"})

        finished = recorder.finish_run()
        assert finished.finished_at is not None

        loaded_manifest, loaded_steps = load_trajectory(tmp_path / "test_run_001")
        assert loaded_manifest.run_id == "test_run_001"
        assert loaded_manifest.schema_version == SCHEMA_VERSION
        assert loaded_manifest.seed == 42
        assert loaded_manifest.finished_at is not None
        assert loaded_manifest.totals["n_tool_calls"] == 5.0
        assert loaded_manifest.totals["n_oracle_calls"] == 2.0
        assert loaded_manifest.totals["tokens"] == 200.0
        assert loaded_manifest.totals["cost_usd"] == pytest.approx(0.0025)
        assert loaded_manifest.totals["wall_s"] > 0.0

        assert len(loaded_steps) == 3
        assert [s.step_index for s in loaded_steps] == [0, 1, 2]
        assert [s.kind for s in loaded_steps] == ["plan", "predict", "decide"]
        assert [len(s.tool_calls) for s in loaded_steps] == [1, 3, 1]
        assert loaded_steps[0].reasoning == "start plan"
        assert loaded_steps[1].tool_calls[2].tokens_in == 150
        assert loaded_steps[1].tool_calls[2].tokens_out == 50

    def test_exception_inside_step_still_yields_partial_trajectory(self, tmp_path):
        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="crashed_run", seed=7)

        with recorder.step("plan", inputs={"cycle": 0}) as s0:
            recorder.record_tool_call("ToolA.run", {"x": 1}, {"y": 2}, ok=True, duration_ms=1.0)
            s0.set_outputs({"ok": True})

        with pytest.raises(RuntimeError, match="simulated crash"):
            with recorder.step("predict", inputs={"smiles": "CCO"}):
                recorder.record_tool_call(
                    "Oracle.predict",
                    {"smiles": "CCO"},
                    None,
                    ok=False,
                    error="RuntimeError: simulated crash",
                    duration_ms=2.0,
                    is_oracle_call=True,
                )
                raise RuntimeError("simulated crash")

        # Without calling finish_run(), partial files must already be readable
        loaded_manifest, loaded_steps = load_trajectory(tmp_path / "crashed_run")
        assert loaded_manifest.run_id == "crashed_run"
        assert loaded_manifest.finished_at is None
        assert loaded_manifest.totals["n_tool_calls"] == 2.0
        assert loaded_manifest.totals["n_oracle_calls"] == 1.0
        assert len(loaded_steps) == 2
        assert "RuntimeError: simulated crash" in loaded_steps[1].outputs["error"]
        assert loaded_steps[1].tool_calls[0].ok is False

        # Clean up context var
        recorder.finish_run()


class TestInstrumentationWrappers:
    """Tests for @traced_tool and non-invasive wrap_agent."""

    def test_wrap_unit_operations_agent_real_run(self, tmp_path):
        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="unit_ops_demo", seed=0)

        agent = UnitOperationsAgent(AgentConfig(device="cpu", log_level="WARNING"))
        agent.load_model()
        wrap_agent(agent, recorder)
        # Wrapping twice must be idempotent (no duplicate recording)
        wrap_agent(agent, recorder)

        cfg = UnitOperationConfig(
            operation_type="distillation",
            operation_params={"alpha": 2.37, "xd": 0.89, "xw": 0.02, "xf": 0.40},
        )
        with recorder.step("predict", inputs={"operation": "distillation"}) as handle:
            res = agent.predict_single(cfg)
            handle.set_outputs({"prediction": float(res.prediction)})

        manifest = recorder.finish_run()
        assert manifest.totals["n_tool_calls"] == 1.0
        assert manifest.totals["n_oracle_calls"] == 1.0
        assert manifest.totals["wall_s"] > 0.0

        loaded_manifest, loaded_steps = load_trajectory(tmp_path / "unit_ops_demo")
        assert loaded_manifest.totals["n_tool_calls"] == 1.0
        assert len(loaded_steps) == 1
        assert loaded_steps[0].tool_calls[0].tool_name == "UnitOperationsAgent.predict_single"
        assert loaded_steps[0].tool_calls[0].ok is True

    def test_recursive_wrap_drug_discovery_agent(self, tmp_path):
        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="dd_recursive", seed=1)

        agent = DrugDiscoveryAgent(AgentConfig(device="cpu", log_level="WARNING"))
        agent.is_loaded = True
        agent.solubility_agent.predict_single = Mock(
            return_value=PredictionResult(
                smiles="OCC",
                prediction=-0.77,
                confidence=0.9,
                additional_info={"solubility_class": "highly_soluble"},
            )
        )
        agent.toxicity_agent.predict_single = Mock(
            return_value=PredictionResult(
                smiles="OCC",
                prediction=0.1,
                confidence=0.85,
                additional_info={
                    "toxicity_class": "low_toxicity",
                    "safety_assessment": {"safety_score": 85},
                },
            )
        )
        agent.bioactivity_agent.predict_single = Mock(
            return_value=PredictionResult(smiles="OCC", prediction=0.65, confidence=0.8, additional_info={})
        )

        wrap_agent(agent, recorder, recursive=True)

        with recorder.step("predict", inputs={"smiles": "OCC"}):
            result = agent.predict_single("OCC")
            assert result.smiles == "OCC"

        manifest = recorder.finish_run()
        # Outer DrugDiscoveryAgent.predict_single + 3 inner sub-agent predict_single calls
        assert manifest.totals["n_tool_calls"] == 4.0
        _, steps = load_trajectory(tmp_path / "dd_recursive")
        names = [tc.tool_name for tc in steps[0].tool_calls]
        assert "DrugDiscoveryAgent.predict_single" in names
        assert "SolubilityAgent.predict_single" in names
        assert "ToxicityAgent.predict_single" in names
        assert "PropertyPredictionAgent.predict_single" in names
        # Canonical SMILES annotation recorded
        outer_call = [tc for tc in steps[0].tool_calls if tc.tool_name == "DrugDiscoveryAgent.predict_single"][0]
        assert outer_call.arguments["canonical_smiles"] == "CCO"

    def test_wrap_tools_lammps_pubchem_coupler(self, tmp_path):
        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="tools_wrapped", seed=2)

        # Construct tool instances without requiring external binaries or pubchempy
        lammps_tool = LAMMPSTool(working_directory=str(tmp_path / "lmp"), use_python_interface=False)
        lammps_tool.simulate_molecule = Mock(
            return_value=SimulationResult(
                success=True,
                final_energy=-12.3,
                temperature=300.0,
                pressure=1.0,
                density=0.8,
            )
        )

        pubchem_tool = object.__new__(PubChemTool)
        pubchem_tool.search_compound = Mock(return_value={"cid": 702, "smiles": "CCO"})
        pubchem_tool.search_similar_compounds = Mock(return_value=[])

        coupler = SimulationAICoupler(lammps_tool=lammps_tool, pubchem_tool=pubchem_tool)
        wrap_agent(coupler, recorder, recursive=True)

        with recorder.step("simulate", inputs={"smiles": "CCO"}):
            hybrid = coupler.predict_with_validation(
                smiles="CCO",
                property_name="energy",
                ai_prediction_function=lambda s: (-10.0, 0.8),
                run_simulation=True,
                simulation_time_ps=1.0,
            )
            assert hybrid.simulation_successful is True

        manifest = recorder.finish_run()
        # SimulationAICoupler.predict_with_validation + LAMMPSTool.simulate_molecule + PubChemTool.search_compound
        assert manifest.totals["n_tool_calls"] == 3.0
        _, steps = load_trajectory(tmp_path / "tools_wrapped")
        names = {tc.tool_name for tc in steps[0].tool_calls}
        assert names == {
            "SimulationAICoupler.predict_with_validation",
            "LAMMPSTool.simulate_molecule",
            "PubChemTool.search_compound",
        }

    def test_traced_tool_decorator_uses_active_recorder(self, tmp_path):
        @traced_tool(tool_name="CustomTool.compute")
        def compute(smiles: str, scale: float = 2.0) -> float:
            return len(smiles) * scale

        # Outside a run: works with zero side effects
        assert compute("CCO", scale=3.0) == 9.0

        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="decorator_run", seed=3)
        # Implicit step creation when called outside recorder.step()
        val = compute("OCC", scale=2.0)
        assert val == 6.0
        manifest = recorder.finish_run()

        assert manifest.totals["n_tool_calls"] == 1.0
        _, steps = load_trajectory(tmp_path / "decorator_run")
        assert len(steps) == 1
        assert steps[0].tool_calls[0].tool_name == "CustomTool.compute"
        assert steps[0].tool_calls[0].arguments["canonical_smiles"] == "CCO"
        assert steps[0].tool_calls[0].returned == 6.0

    def test_traced_tool_records_errors_and_reraises(self, tmp_path):
        @traced_tool(tool_name="FailingTool.run")
        def boom(x: int) -> int:
            raise ValueError(f"bad value {x}")

        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="error_tool_run", seed=4)
        with pytest.raises(ValueError, match="bad value 9"):
            boom(9)
        manifest = recorder.finish_run()

        assert manifest.totals["n_tool_calls"] == 1.0
        _, steps = load_trajectory(tmp_path / "error_tool_run")
        assert steps[0].tool_calls[0].ok is False
        assert "ValueError: bad value 9" in (steps[0].tool_calls[0].error or "")
