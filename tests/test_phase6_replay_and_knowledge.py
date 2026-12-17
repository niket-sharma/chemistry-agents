"""Offline unit tests for Phase 6 retrospective replay, baselines, and MMP knowledge extraction."""

from __future__ import annotations

import pandas as pd
import pytest

from chemistry_agents.design import RDKitTransformDesigner
from chemistry_agents.evals.replay import (
    make_temporal_split,
    run_full_retrospective_experiment,
    score_denovo_proposals_against_future,
    standardize_and_deduplicate_activities,
)
from chemistry_agents.knowledge import (
    export_rules_to_transforms_yaml,
    extract_design_rules,
    mine_mmps,
    render_design_rules_markdown,
)


def _synthetic_temporal_df() -> pd.DataFrame:
    """Small deterministic temporal dataset with embedded MMP signal (F/Cl/Me/OMe on benzene/pyridine cores)."""
    cores = [
        "c1ccc({R})cc1",
        "Cc1ccc({R})cc1",
        "CCc1ccc({R})cc1",
        "COc1ccc({R})cc1",
        "O=C(O)c1ccc({R})cc1",
        "O=C(N)c1ccc({R})cc1",
        "CC(=O)Nc1ccc({R})cc1",
        "c1cc({R})ccn1",
    ]
    # Planted SAR signal over multi-atom substituents cut by rdMMPA.FragmentMol
    rgroups = [
        ("CC", 6.0, 2012),
        ("OC", 6.6, 2013),
        ("C(=O)N", 7.1, 2014),
        ("C(F)(F)F", 7.8, 2015),
        ("OCC", 6.4, 2016),
        ("C#N", 7.5, 2017),
        ("NCC", 5.9, 2018),
    ]
    raw = []
    idx = 0
    for core in cores:
        for rg, pval, yr in rgroups:
            idx += 1
            raw.append(
                {
                    "canonical_smiles": core.replace("{R}", rg),
                    "molecule_chembl_id": f"SYN_{idx:04d}",
                    "pchembl_value": pval,
                    "document_year": yr,
                    "standard_type": "IC50",
                    "assay_chembl_id": "ASSAY_1",
                }
            )
    return standardize_and_deduplicate_activities(raw)


class TestTemporalSplitAndMMPMining:
    """Verify strict temporal hygiene, MMP mining with CIs, and Phase 2 YAML round-trip."""

    def test_temporal_split_has_zero_overlap(self):
        df = _synthetic_temporal_df()
        split = make_temporal_split(df, split_year=2015, active_threshold=7.0)
        assert len(split.prior) > 0
        assert len(split.future) > 0
        assert set(split.prior["smiles"]).isdisjoint(set(split.future["smiles"]))
        assert int(split.prior["first_year"].max()) <= 2015
        assert int(split.future["first_year"].min()) > 2015

    def test_mmp_mining_recovers_planted_signal_and_exports_to_phase2_designer(self, tmp_path):
        df = _synthetic_temporal_df()
        split = make_temporal_split(df, split_year=2015, active_threshold=7.0)

        mined = mine_mmps(
            split.prior["smiles"].tolist(),
            split.prior["pchembl_value"].tolist(),
            property_name="pchembl_value",
            min_support=3,
        )
        assert len(mined) >= 2
        rules = extract_design_rules(mined, min_support=3, min_mean_delta=0.2, top_k=10)
        assert len(rules) >= 1

        # Every exported rule carries support count and confidence interval
        for r in rules:
            assert r.support >= 3
            assert r.ci_low <= r.mean_delta <= r.ci_high

        # Export to Phase 2 transforms.yaml and confirm RDKitTransformDesigner consumes it cleanly
        yaml_path = export_rules_to_transforms_yaml(rules, tmp_path / "mined.yaml")
        designer = RDKitTransformDesigner(transforms_path=yaml_path, apply_filters=False)
        proposals = designer.propose(["CCc1ccccc1", "COc1ccccc1"], n=20, seed=0)
        assert len(proposals) >= 1

        md = render_design_rules_markdown(
            rules,
            target_name="SYNTH",
            chembl_release="synthetic",
            split_year=2015,
            n_prior_compounds=len(split.prior),
        )
        assert "95% CI" in md
        assert "Limitations" in md


class TestRetrospectiveReplayAndAblation:
    """Verify pool + de novo retrospective replay and mined-transform ablation offline."""

    def test_multi_seed_replay_and_ablation_runs_cleanly(self):
        df = _synthetic_temporal_df()
        split = make_temporal_split(df, split_year=2015, active_threshold=7.0)

        res = run_full_retrospective_experiment(
            split,
            seeds=[0, 1],
            pool_cycles=2,
            pool_batch_size=4,
            denovo_cycles=1,
            denovo_proposals_per_cycle=8,
            mmp_min_support=3,
            n_estimators=15,
        )
        assert set(res["pool_replay"].keys()) == {
            "dmta_ucb_agent",
            "baseline_random",
            "baseline_static_greedy",
            "baseline_prior_nn",
        }
        assert set(res["denovo_replay"].keys()) == {
            "dmta_without_mined_mmp",
            "dmta_with_mined_mmp",
            "baseline_random_enum",
            "baseline_greedy_hill_climb",
            "baseline_prior_nn",
        }
        for method_data in res["pool_replay"].values():
            assert "mean" in method_data["aggregate"]["enrichment_factor"]
            assert "std" in method_data["aggregate"]["enrichment_factor"]
            assert len(method_data["per_seed"]) == 2

        # Verify de novo scorer handles exact match cleanly
        future_act = split.future_actives["smiles"].tolist()[:1]
        if future_act:
            sc = score_denovo_proposals_against_future(future_act, split)
            assert sc["exact_rediscovery_rate"] > 0.0
            assert sc["nn_active_tc85_rate"] == pytest.approx(1.0)
