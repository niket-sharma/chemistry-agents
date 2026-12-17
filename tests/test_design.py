"""Tests for Phase 2 design arm: transforms, synthesizable space, LLM designer, filters, feasibility."""

from __future__ import annotations

import time
import pytest

from chemistry_agents.design import (
    BuildingBlockCatalogue,
    DesignConstraints,
    LLMDesigner,
    MMPDesigner,
    MinedMMPTransform,
    Proposal,
    RDKitTransformDesigner,
    REINVENT_AVAILABLE,
    ReinventDesigner,
    SynthesizableDesigner,
    assess_feasibility,
    check_pains,
    compute_sa_score,
    filter_proposals,
    verify_route,
)
from chemistry_agents.llm import MockLLMClient
from chemistry_agents.telemetry import TrajectoryRecorder, canonical, load_trajectory

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
IBUPROFEN = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
# Classic ene-rhodanine PAINS compound
KNOWN_PAINS = "O=C1NC(=S)SC1=Cc2ccccc2"


class TestRDKitTransformDesigner:
    """Tests for deterministic medicinal-chemistry transforms."""

    def test_aspirin_and_ibuprofen_yield_at_least_20_unique_valid_analogs(self, tmp_path):
        designer = RDKitTransformDesigner()
        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="design_transforms", seed=0)

        constraints = DesignConstraints(exclude_pains=True, mw_range=(100.0, 600.0))

        for parent in (ASPIRIN, IBUPROFEN):
            parent_canon = canonical(parent)
            proposals = designer.propose([parent], n=50, constraints=constraints, seed=0, recorder=recorder)
            assert len(proposals) >= 20, f"Expected >=20 analogs for {parent}, got {len(proposals)}"
            smiles_set = {p.smiles for p in proposals}
            assert len(smiles_set) == len(proposals)
            assert parent_canon not in smiles_set
            assert all(canonical(p.smiles) == p.smiles for p in proposals)
            assert designer.last_stats is not None
            assert designer.last_stats.validity_rate == 1.0

        recorder.finish_run()
        _, steps = load_trajectory(tmp_path / "design_transforms")
        assert len(steps) == 2
        assert all(s.kind == "design" for s in steps)
        assert all(s.outputs["validity_rate"] == 1.0 for s in steps)

    def test_each_applicable_transform_produces_distinct_valid_child(self):
        designer = RDKitTransformDesigner(apply_filters=False)
        matched_rules = 0
        for rule, rxn in designer._compiled:
            children = designer.apply_rule(ASPIRIN, rule, rxn) + designer.apply_rule(IBUPROFEN, rule, rxn)
            if children:
                matched_rules += 1
                for child in children:
                    assert canonical(child.smiles) == child.smiles
                    assert child.smiles != child.parent_smiles
        assert matched_rules >= 15

    def test_strategy_tags_prioritize_matching_transforms(self):
        designer = RDKitTransformDesigner()
        constraints = DesignConstraints(strategy_tags=["solubility"])
        proposals = designer.propose([IBUPROFEN], n=10, constraints=constraints, seed=0)
        assert len(proposals) == 10
        sol_names = {r.name for r in designer.rules if "solubility" in r.strategy_tags}
        assert proposals[0].transform_name in sol_names


class TestSynthesizableDesigner:
    """Tests for route-backed forward reaction enumeration."""

    def test_toy_catalogue_enumerates_over_1000_route_backed_products_under_60s(self):
        catalogue = BuildingBlockCatalogue.make_toy_catalogue(size=100)
        assert len(catalogue) >= 90

        designer = SynthesizableDesigner(catalogue)
        t0 = time.perf_counter()
        products = designer.enumerate_catalogue(max_products=1200)
        elapsed = time.perf_counter() - t0

        assert len(products) >= 1000
        assert elapsed < 60.0
        assert all(p.route is not None for p in products)
        assert all(canonical(p.smiles) == p.smiles for p in products)

        # Spot-check route integrity across diverse reactions
        for prop in products[::50]:
            assert verify_route(prop) is True

    def test_scaffold_enumeration_and_feasibility_separation(self, tmp_path):
        catalogue = BuildingBlockCatalogue.make_toy_catalogue(size=100)
        designer = SynthesizableDesigner(catalogue)

        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="design_synth", seed=0)
        proposals = designer.propose(
            [IBUPROFEN],
            n=25,
            constraints=DesignConstraints(require_route=True, exclude_pains=True),
            seed=0,
            recorder=recorder,
        )
        recorder.finish_run()

        assert len(proposals) >= 20
        assert designer.last_stats is not None
        assert designer.last_stats.validity_rate == 1.0
        assert all(p.route is not None for p in proposals)

        # Route-backed feasibility vs score-estimated feasibility must never be conflated
        route_report = assess_feasibility(proposals[0])
        assert route_report.synthesizability_kind == "route_backed"
        assert route_report.route_verified is True
        assert route_report.sa_score is not None

        transform_prop = Proposal(
            smiles="CC(=O)Oc1cc(F)ccc1C(=O)O",
            parent_smiles=canonical(ASPIRIN) or ASPIRIN,
            transform_name="aryl_H_to_F",
            provenance="rdkit_transforms:halogen_scan:aryl_H_to_F",
            route=None,
        )
        score_report = assess_feasibility(transform_prop)
        assert score_report.synthesizability_kind == "score_estimated"
        assert score_report.route_verified is None
        assert compute_sa_score(ASPIRIN) is not None


class TestLLMDesignerAndFilters:
    """Tests for constrained LLM designer, invalid-generation logging, and PAINS filters."""

    def test_invalid_llm_output_is_recorded_not_dropped(self, tmp_path):
        mock_client = MockLLMClient(
            responses=[
                {
                    "proposals": [
                        {
                            "smiles": "CC(=O)Oc1cc(F)ccc1C(=O)O",
                            "parent": ASPIRIN,
                            "transform": "fluorine_scan",
                            "rationale": "Block para oxidation",
                        },
                        {
                            "smiles": "NOT_VALID_SMILES(((",
                            "parent": ASPIRIN,
                            "transform": "broken",
                            "rationale": "Bad SMILES",
                        },
                        {
                            "smiles": ASPIRIN,
                            "parent": ASPIRIN,
                            "transform": "noop",
                            "rationale": "Identical to parent",
                        },
                    ]
                }
            ]
        )
        designer = LLMDesigner(mock_client)
        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="design_llm", seed=0)

        proposals = designer.propose([ASPIRIN], n=5, constraints=DesignConstraints(), seed=0, recorder=recorder)
        recorder.finish_run()

        assert len(proposals) == 1
        assert proposals[0].smiles == canonical("CC(=O)Oc1cc(F)ccc1C(=O)O")
        assert designer.last_stats is not None
        assert designer.last_stats.n_raw == 3
        assert designer.last_stats.n_valid == 1
        assert designer.last_stats.n_invalid == 2
        assert designer.last_stats.validity_rate == pytest.approx(1.0 / 3.0)
        reasons = {entry["reason"] for entry in designer.last_stats.invalid_generations}
        assert reasons == {"invalid_smiles", "identical_to_parent"}

        _, steps = load_trajectory(tmp_path / "design_llm")
        assert len(steps) == 1
        assert steps[0].kind == "design"
        assert len(steps[0].outputs["invalid_generations"]) == 2
        assert len(steps[0].tool_calls) == 1
        assert "prompt_sha256" in steps[0].tool_calls[0].arguments

    def test_filters_reject_known_pains_and_violations(self):
        assert len(check_pains(KNOWN_PAINS)) >= 1

        pains_prop = Proposal(
            smiles=KNOWN_PAINS,
            parent_smiles=ASPIRIN,
            transform_name="bad",
            provenance="test",
        )
        valid_prop = Proposal(
            smiles="CC(=O)Oc1cc(F)ccc1C(=O)O",
            parent_smiles=ASPIRIN,
            transform_name="aryl_H_to_F",
            provenance="test",
        )
        invalid_prop = Proposal(
            smiles="BAD_SMILES",
            parent_smiles=ASPIRIN,
            transform_name="bad",
            provenance="test",
        )
        report = filter_proposals([pains_prop, valid_prop, invalid_prop], DesignConstraints(exclude_pains=True))
        assert [p.smiles for p in report.kept] == [canonical("CC(=O)Oc1cc(F)ccc1C(=O)O")]
        assert report.rejection_counts["pains_alert"] == 1
        assert report.rejection_counts["invalid_smiles"] == 1

    def test_mmp_designer_and_reinvent_optional_guard(self):
        mmp = MMPDesigner(
            mined_transforms=[
                MinedMMPTransform(
                    name="mined_H_to_F",
                    smarts="[cH1:1]>>[c:1]F",
                    property_name="solubility",
                    support=42,
                    mean_delta=-0.15,
                    ci_low=-0.22,
                    ci_high=-0.08,
                )
            ]
        )
        props = mmp.propose([ASPIRIN], n=10)
        assert len(props) >= 1
        assert props[0].metadata["support"] == 42

        if not REINVENT_AVAILABLE:
            with pytest.raises(ImportError, match="REINVENT 4"):
                ReinventDesigner()
