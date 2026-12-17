"""Tests for Phase 8 release criteria gate and regression blocking."""

from __future__ import annotations

import json
from pathlib import Path

from chemistry_agents.evals.gate import evaluate_release_gate, main as gate_main


def test_release_gate_passes_on_clean_repo(tmp_path: Path) -> None:
    """Clean smoke suite meets all thresholds in configs/release_criteria.yaml."""
    out_dir = tmp_path / "gate_pass"
    rc = gate_main(["--criteria", "configs/release_criteria.yaml", "--out", str(out_dir)])
    assert rc == 0

    report_path = out_dir / "gate_report.json"
    summary_path = out_dir / "gate_summary.md"
    assert report_path.exists()
    assert summary_path.exists()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    assert payload["metrics"]["smiles_validity"] >= 0.99
    assert payload["metrics"]["routing_accuracy"] >= 0.95
    assert payload["metrics"]["determinism_passed"] is True
    assert payload["metrics"]["model_cards_ok"] is True
    assert "PASS" in summary_path.read_text(encoding="utf-8")


def test_release_gate_blocks_degraded_scorer_and_metrics(tmp_path: Path) -> None:
    """Deliberately degrading a scorer / metric fails the gate with a readable reason."""
    out_dir = tmp_path / "gate_fail"

    # Simulate a PR that degrades routing accuracy, SMILES validity, and search latency
    report = evaluate_release_gate(
        "configs/release_criteria.yaml",
        out_dir=out_dir,
        metric_overrides={
            "smiles_validity": 0.85,
            "routing_accuracy": 0.74,
            "chemstore_t0_p95_ms": 999.0,
        },
    )

    assert report.all_passed is False
    failed_map = {c.name: c for c in report.criteria if not c.passed}
    assert "smiles_validity" in failed_map
    assert "routing_accuracy" in failed_map
    assert "chemstore_t0_p95_ms" in failed_map
    assert "dropped below minimum" in failed_map["smiles_validity"].message
    assert "dropped below minimum" in failed_map["routing_accuracy"].message
    assert "exceeded ceiling" in failed_map["chemstore_t0_p95_ms"].message

    md = (out_dir / "gate_summary.md").read_text(encoding="utf-8")
    assert "FAIL" in md


def test_release_gate_blocks_nondeterministic_scorer(tmp_path: Path) -> None:
    """Injecting a stateful non-deterministic scorer causes the determinism criterion to fail."""
    counter = {"n": 0}

    def _noisy_scorers():
        def _score_qed(_smiles: str) -> float:
            counter["n"] += 1
            # Return distinct values on run 0 vs run 1 to break trajectory determinism
            return 0.5 + 0.001 * counter["n"]

        return {"qed": _score_qed}

    report = evaluate_release_gate(
        "configs/release_criteria.yaml",
        out_dir=tmp_path / "gate_nondet",
        scorer_fn=_noisy_scorers,
    )
    assert report.all_passed is False
    failed_names = {c.name for c in report.criteria if not c.passed}
    assert "determinism" in failed_names
