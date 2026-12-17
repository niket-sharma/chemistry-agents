"""Tests for Phase 7 MLOps lifecycle: registry, pipeline, monitoring, retraining, and serving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from fastapi.testclient import TestClient
import pytest

from chemistry_agents.agents.base_agent import AgentConfig, PredictionResult
from chemistry_agents.mlops.monitoring import (
    ModelMonitor,
    MonitoringThresholds,
    population_stability_index,
)
from chemistry_agents.mlops.pipeline import run_training_pipeline
from chemistry_agents.mlops.registry import ModelRegistry, load_agent_from_spec
from chemistry_agents.mlops.retrain import run_retrain_check
from chemistry_agents.mlops.serve import create_app
from chemistry_agents.models.qsar_surrogate import QSARSurrogateAgent

SOLUBILITY_CFG = Path("configs/pipelines/solubility.yaml")
TOXICITY_CFG = Path("configs/pipelines/toxicity.yaml")


def test_pipeline_reproducible_identical_metrics_and_model_card(tmp_path: Path) -> None:
    """Running solubility pipeline twice with --seed 0 produces identical metrics & model card."""
    res1 = run_training_pipeline(
        SOLUBILITY_CFG,
        seed=0,
        registry_dir=tmp_path / "reg1",
        model_cards_dir=tmp_path / "cards1",
    )
    res2 = run_training_pipeline(
        SOLUBILITY_CFG,
        seed=0,
        registry_dir=tmp_path / "reg2",
        model_cards_dir=tmp_path / "cards2",
    )

    assert res1.metrics == res2.metrics
    assert res1.metric_cis == res2.metric_cis
    assert res1.record.data_version == res2.record.data_version
    assert res1.record.split_method == "bemis_murcko_scaffold"
    assert res1.record.stage == "dev"
    assert res1.model_card_path.exists()
    card_text = res1.model_card_path.read_text(encoding="utf-8")
    assert "solubility" in card_text
    assert "Automatic promotion to `production` is prohibited" in card_text


def test_registry_roundtrip_stage_loading_and_card_gate(tmp_path: Path) -> None:
    """Registry resolves model@production, preserves path loading, and blocks uncarded promotion."""
    reg_dir = tmp_path / "registry"
    cards_dir = tmp_path / "cards"

    res = run_training_pipeline(
        SOLUBILITY_CFG,
        seed=0,
        registry_dir=reg_dir,
        model_cards_dir=cards_dir,
    )
    reg = ModelRegistry(reg_dir, enable_mlflow=False)

    # Register an uncarded version and verify production promotion is rejected
    reg.register(
        model_name="solubility",
        version="0.9.0",
        artifact_path=res.record.artifact_path,
        data_version=res.record.data_version,
        split_method="bemis_murcko_scaffold",
        training_config={"seed": 0},
        metrics=res.metrics,
        stage="dev",
        model_card_path=None,
    )
    with pytest.raises(ValueError, match="without a generated model card"):
        reg.promote("solubility", "0.9.0", "production")

    # Promote carded 1.0.0 explicitly to production
    promoted = reg.promote("solubility", "1.0.0", "production")
    assert promoted.stage == "production"

    # Load via model_name@production spec
    agent_from_spec, rec = load_agent_from_spec("solubility@production", registry_dir=reg_dir)
    assert rec is not None and rec.version == "1.0.0" and rec.stage == "production"

    # Load directly via AgentConfig(model_path="solubility@production")
    agent_via_cfg = QSARSurrogateAgent(
        agent_config=AgentConfig(model_path="solubility@production", device="cpu", log_level="WARNING")
    )
    agent_via_cfg.load_model(registry_dir=reg_dir)

    # Backward-compatible filesystem path loading still works
    agent_from_path, rec_path = load_agent_from_spec(res.record.artifact_path, registry_dir=reg_dir)
    assert rec_path is None

    p_spec = agent_from_spec.predict_single("CCO").prediction
    p_cfg = agent_via_cfg.predict_single("CCO").prediction
    p_path = agent_from_path.predict_single("CCO").prediction
    assert p_spec == pytest.approx(p_cfg, abs=1e-6)
    assert p_spec == pytest.approx(p_path, abs=1e-6)


def test_drift_detector_and_applicability_domain(tmp_path: Path) -> None:
    """Drift detector fires on synthetic shift, stays quiet on in-dist sample, and flags OOD molecules."""
    res = run_training_pipeline(
        SOLUBILITY_CFG,
        seed=0,
        registry_dir=tmp_path / "reg",
        model_cards_dir=tmp_path / "cards",
        promote_to="production",
    )
    ref_payload = json.loads(Path(res.record.extra["reference_path"]).read_text(encoding="utf-8"))
    ref_smiles: List[str] = ref_payload["smiles"]
    ref_preds: List[float] = ref_payload["predictions"]

    thresholds = MonitoringThresholds.from_yaml("configs/monitoring.yaml")
    monitor = ModelMonitor(
        model_name="solubility",
        reference_smiles=ref_smiles,
        reference_predictions=ref_preds,
        thresholds=thresholds,
        alert_dir=tmp_path / "alerts",
    )

    # 1. Held-out in-distribution slice should NOT trigger alerts
    in_dist_report = monitor.evaluate_batch_drift(ref_smiles[::2], ref_preds[::2])
    assert in_dist_report.prediction_psi < thresholds.prediction_psi_alert
    assert not in_dist_report.alert_triggered

    # 2. Synthetically shifted batch (large macrocycles / long alkanes + shifted predictions) MUST trigger alert
    shifted_smiles = [
        "CCCCCCCCCCCCCCCCCCCCCCCCCC",
        "C1CCCCCCCCCCCCCCCCCCC1",
        "CCCCCCCCCCCCCCCCCCCC(=O)O",
        "C1CCCCCCCCCCCCCCC1",
        "CCCCCCCCCCCCCCCCCCCCCC",
        "C1CCCCCCCCCCCCC1",
    ] * 5
    shifted_preds = [p - 6.0 for p in ref_preds[: len(shifted_smiles)]]
    drift_report = monitor.evaluate_batch_drift(shifted_smiles, shifted_preds)
    assert drift_report.alert_triggered
    assert len(drift_report.alerts) >= 1
    assert (tmp_path / "alerts" / "alert_solubility.json").exists()

    # 3. Per-call applicability domain check flags obvious out-of-domain molecule and attaches gated warning
    ad_ood = monitor.check_applicability_domain("C1CCCCCCCCCCCCCCC1")
    assert not ad_ood["in_applicability_domain"]
    assert ad_ood["max_train_tanimoto"] < thresholds.ad_min_tanimoto

    annotated = monitor.annotate_prediction(
        PredictionResult(smiles="C1CCCCCCCCCCCCCCC1", prediction=-7.5, confidence=0.85),
        gated=True,
    )
    assert annotated.additional_info is not None
    assert "low_confidence_warning" in annotated.additional_info
    assert annotated.confidence <= 0.3

    # Sanity check PSI helper
    assert population_stability_index(ref_preds, ref_preds) == pytest.approx(0.0, abs=1e-6)


def test_retrain_check_never_auto_promotes(tmp_path: Path) -> None:
    """Scheduled retrain check registers candidate in dev and preserves existing production model."""
    reg_dir = tmp_path / "reg"
    cards_dir = tmp_path / "cards"

    run_training_pipeline(
        TOXICITY_CFG,
        seed=0,
        registry_dir=reg_dir,
        model_cards_dir=cards_dir,
        promote_to="production",
    )

    pr_md_path = tmp_path / "pr_body.md"
    summary = run_retrain_check(
        TOXICITY_CFG,
        seed=1,
        registry_dir=reg_dir,
        model_cards_dir=cards_dir,
        trigger_reason="drift_threshold_breached",
        dry_run=True,
        out_pr_md=pr_md_path,
    )

    assert summary["auto_promoted"] is False
    assert summary["candidate_stage"] == "dev"
    assert summary["production_version"] == "1.0.0"
    assert summary["candidate_version"] == "1.0.0-candidate"
    assert pr_md_path.exists()
    assert "NOT auto-promoted" in pr_md_path.read_text(encoding="utf-8")

    # Verify production version was NOT overwritten or demoted
    reg = ModelRegistry(reg_dir, enable_mlflow=False)
    _, prod_rec = reg.resolve("toxicity@production")
    assert prod_rec is not None and prod_rec.version == "1.0.0" and prod_rec.stage == "production"


def test_fastapi_serve_health_and_predict(tmp_path: Path) -> None:
    """FastAPI serving app exposes /health and /predict for a registered production predictor."""
    reg_dir = tmp_path / "reg"
    run_training_pipeline(
        SOLUBILITY_CFG,
        seed=0,
        registry_dir=reg_dir,
        model_cards_dir=tmp_path / "cards",
        promote_to="production",
    )

    app = create_app("solubility@production", registry_dir=reg_dir)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    health_data = r_health.json()
    assert health_data["status"] == "ok"
    assert health_data["model_name"] == "solubility"
    assert health_data["stage"] == "production"

    r_pred = client.post("/predict", json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"})
    assert r_pred.status_code == 200
    pred_data = r_pred.json()
    assert isinstance(pred_data["prediction"], float)
    assert "in_applicability_domain" in pred_data
    assert pred_data["model_version"] == "1.0.0"

    r_bad = client.post("/predict", json={"smiles": "not_a_smiles!!!"})
    assert r_bad.status_code == 422
