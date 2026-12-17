"""Tests for Phase 2.5 reproducible QSAR surrogate predictors."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from chemistry_agents.models import (
    QSARSurrogateAgent,
    QSARSurrogateConfig,
    scaffold_split,
    temporal_split,
)
from chemistry_agents.telemetry import TrajectoryRecorder, load_trajectory, wrap_agent

SAMPLE_MOLECULES = [
    "CCO",
    "CCCO",
    "CCCCO",
    "c1ccccc1",
    "Cc1ccccc1",
    "CCc1ccccc1",
    "Oc1ccccc1",
    "COc1ccccc1",
    "Nc1ccccc1",
    "Fc1ccccc1",
    "Clc1ccccc1",
    "c1ccncc1",
    "Cc1ccncc1",
    "Oc1ccncc1",
    "Nc1ccncc1",
    "c1ccc2ccccc2c1",
    "Cc1ccc2ccccc2c1",
    "Oc1ccc2ccccc2c1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(=O)Nc1ccc(O)cc1",
    "c1ccc(-c2ccccc2)cc1",
    "c1ccc(Cc2ccccc2)cc1",
    "O=C(O)c1ccccc1",
    "O=C(O)c1ccc(F)cc1",
    "O=C(O)c1ccc(Cl)cc1",
    "O=C(O)c1ccncc1",
]


def _synthetic_logp_targets(smiles_list):
    return [float(Descriptors.MolLogP(Chem.MolFromSmiles(s))) for s in smiles_list]


class TestSplits:
    """Tests for Bemis-Murcko scaffold split and strict temporal split."""

    def test_scaffold_split_has_zero_scaffold_leakage(self):
        train_i, val_i, test_i = scaffold_split(SAMPLE_MOLECULES, val_frac=0.15, test_frac=0.25, seed=0)
        assert len(train_i) + len(val_i) + len(test_i) == len(SAMPLE_MOLECULES)
        assert len(set(train_i) & set(test_i)) == 0

        def _scaffolds(indices):
            out = set()
            for idx in indices:
                mol = Chem.MolFromSmiles(SAMPLE_MOLECULES[idx])
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                if scaf:
                    out.add(scaf)
            return out

        assert _scaffolds(train_i).isdisjoint(_scaffolds(test_i))
        assert _scaffolds(train_i).isdisjoint(_scaffolds(val_i))

    def test_temporal_split_strict_boundary(self):
        years = [2015, 2018, 2020, 2021, 2023]
        prior, future = temporal_split(years, split_year=2020)
        assert prior == [0, 1, 2]
        assert future == [3, 4]


class TestQSARSurrogateAgent:
    """Tests for deterministic QSAR surrogate training, uncertainty, AD, and persistence."""

    def test_deterministic_fit_predict_and_save_load_roundtrip(self, tmp_path):
        targets = _synthetic_logp_targets(SAMPLE_MOLECULES)
        cfg = QSARSurrogateConfig(
            property_name="logp",
            task_type="regression",
            estimator="random_forest",
            n_estimators=40,
            seed=42,
        )

        agent1 = QSARSurrogateAgent(surrogate_config=cfg)
        meta1 = agent1.fit(SAMPLE_MOLECULES[:22], targets[:22])
        assert meta1["n_train"] == 22

        agent2 = QSARSurrogateAgent(surrogate_config=cfg)
        agent2.fit(SAMPLE_MOLECULES[:22], targets[:22])

        res1 = agent1.predict_batch(SAMPLE_MOLECULES[22:])
        res2 = agent2.predict_batch(SAMPLE_MOLECULES[22:])
        assert [r.prediction for r in res1] == pytest.approx([r.prediction for r in res2])
        assert all(0.0 < (r.confidence or 0.0) <= 1.0 for r in res1)
        assert all(r.additional_info["uncertainty_std"] is not None for r in res1)

        # Save & reload round-trip
        ckpt = agent1.save_model(tmp_path / "logp_rf.joblib")
        reloaded = QSARSurrogateAgent()
        reloaded.load_model(str(ckpt))
        res_reloaded = reloaded.predict_batch(SAMPLE_MOLECULES[22:])
        assert [r.prediction for r in res_reloaded] == pytest.approx([r.prediction for r in res1])
        assert [r.additional_info["max_train_tanimoto"] for r in res_reloaded] == pytest.approx(
            [r.additional_info["max_train_tanimoto"] for r in res1]
        )

    def test_applicability_domain_flags_out_of_domain_molecule(self):
        # Train exclusively on small benzene derivatives
        benzene_series = [
            "c1ccccc1",
            "Cc1ccccc1",
            "CCc1ccccc1",
            "Fc1ccccc1",
            "Clc1ccccc1",
            "Oc1ccccc1",
            "COc1ccccc1",
            "Nc1ccccc1",
        ]
        targets = _synthetic_logp_targets(benzene_series)
        agent = QSARSurrogateAgent(
            QSARSurrogateConfig(property_name="logp", estimator="ridge", ad_tanimoto_threshold=0.35, seed=0)
        )
        agent.fit(benzene_series, targets)

        in_domain = agent.predict_single("Brc1ccccc1")
        # Completely unrelated aliphatic polyamine / macro-like molecule
        out_of_domain = agent.predict_single("C1CCCCCCCCCCC1")
        assert in_domain.additional_info["max_train_tanimoto"] > out_of_domain.additional_info["max_train_tanimoto"]
        assert out_of_domain.additional_info["in_applicability_domain"] is False

    def test_classification_mode_and_invalid_smiles_and_telemetry(self, tmp_path):
        targets = [1.0 if v > 1.5 else 0.0 for v in _synthetic_logp_targets(SAMPLE_MOLECULES)]
        agent = QSARSurrogateAgent(
            QSARSurrogateConfig(
                property_name="high_logp",
                task_type="classification",
                estimator="random_forest",
                n_estimators=20,
                seed=0,
            )
        )
        agent.fit(SAMPLE_MOLECULES[:20], targets[:20])

        recorder = TrajectoryRecorder(runs_dir=tmp_path)
        recorder.start_run(run_id="qsar_traced", seed=0)
        wrap_agent(agent, recorder)

        with recorder.step("predict", inputs={"smiles": ["c1ccccc1", "INVALID"]}):
            valid_res = agent.predict_single("c1ccccc1")
            invalid_res = agent.predict_single("INVALID")

        manifest = recorder.finish_run()
        assert 0.0 <= valid_res.prediction <= 1.0
        assert invalid_res.additional_info["error"] == "Invalid SMILES"
        assert manifest.totals["n_tool_calls"] == 2.0
        assert manifest.totals["n_oracle_calls"] == 2.0

        _, steps = load_trajectory(tmp_path / "qsar_traced")
        assert len(steps) == 1
        assert len(steps[0].tool_calls) == 2
