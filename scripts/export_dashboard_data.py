#!/usr/bin/env python3
"""Export real repository evaluation, DMTA, replay, search, and MLOps JSON artifacts for the dashboard.

Every number rendered by `dashboard/` traces directly to artifacts emitted by this script
or committed benchmark outputs (zero hard-coded metrics).

Usage:
    python scripts/export_dashboard_data.py --out dashboard/public/data
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List

from chemistry_agents.evals.gate import evaluate_release_gate
from chemistry_agents.evals.runner import evaluate_runs
from chemistry_agents.loop.config import DMTAConfig
from chemistry_agents.loop.orchestrator import DMTALoop
from chemistry_agents.mlops.monitoring import ModelMonitor
from chemistry_agents.mlops.pipeline import run_training_pipeline
from chemistry_agents.mlops.registry import load_agent_from_spec


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def export_all(out_dir: Path | str = "dashboard/public/data") -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    with tempfile.TemporaryDirectory(prefix="ca_dash_export_") as tmp:
        tmp_path = Path(tmp)
        runs_dir = tmp_path / "runs"
        reg_dir = tmp_path / "registry"
        cards_dir = tmp_path / "cards"

        # 1. Run deterministic DMTA campaigns (AKT1, DRD2, and smoke paired seed-0)
        campaign_specs = [
            ("akt1_seed0", Path("configs/dmta/akt1.yaml"), 0),
            ("drd2_seed0", Path("configs/dmta/drd2.yaml"), 0),
            ("smoke_seed0_a", Path("data/evals/smoke/dmta_smoke.yaml"), 0),
            ("smoke_seed0_b", Path("data/evals/smoke/dmta_smoke.yaml"), 0),
        ]
        run_reports: List[Dict[str, Any]] = []
        for run_id, cfg_path, seed in campaign_specs:
            cfg = DMTAConfig.from_yaml(cfg_path)
            cfg.seed = seed
            cfg.runs_dir = str(runs_dir)
            loop = DMTALoop(cfg)
            result = loop.run(run_id=run_id)
            report_json = json.loads((result.run_dir / "report.json").read_text(encoding="utf-8"))
            report_json["config_path"] = str(cfg_path)
            run_reports.append(report_json)

        # 2. Run Phase 4 evaluation harness + 120-query routing eval over the exported runs
        eval_summary = evaluate_runs(
            runs_dir,
            routing_dataset=Path("data/evals/routing_v1.jsonl"),
            min_routing_accuracy=0.95,
        )

        # Attach per-run pass/fail summary to runs payload
        for rep in run_reports:
            r_eval = eval_summary["runs"].get(rep["run_id"], {})
            rep["eval_passed"] = bool(r_eval.get("passed", True))
            rep["eval_n_checks"] = int(r_eval.get("n_checks", 0))
            rep["eval_n_failed"] = int(r_eval.get("n_failed_checks", 0))

        _write_json(
            out / "runs.json",
            {"generated_at": generated_at, "runs": run_reports},
        )
        _write_json(out / "eval_summary.json", eval_summary)

        # 3. Copy committed Phase 5 (ChemStore) and Phase 6 (ChEMBL replay) benchmark artifacts
        chemstore_src = Path("benchmarks/chemstore/results.json")
        if chemstore_src.exists():
            shutil.copy2(chemstore_src, out / "chemstore.json")

        replay_src = Path("benchmarks/replay/akt1_results.json")
        if replay_src.exists():
            shutil.copy2(replay_src, out / "replay.json")

        # 4. Run Phase 7 deterministic MLOps pipelines + drift/AD monitoring snapshots
        mlops_models: List[Dict[str, Any]] = []
        for pipe_cfg in [Path("configs/pipelines/solubility.yaml"), Path("configs/pipelines/toxicity.yaml")]:
            res = run_training_pipeline(
                pipe_cfg,
                seed=0,
                registry_dir=reg_dir,
                model_cards_dir=cards_dir,
                promote_to="production",
            )
            rec = res.record
            ref_path = Path(rec.extra["reference_path"])
            ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
            agent, _ = load_agent_from_spec(f"{rec.model_name}@production", registry_dir=reg_dir)
            monitor = ModelMonitor(
                model_name=rec.model_name,
                reference_smiles=ref_data["smiles"],
                reference_predictions=ref_data["predictions"],
            )

            # Evaluate a representative strided in-distribution sample vs a shifted macrocycle/polycyclic probe
            in_dist_smiles = ref_data["smiles"][::2]
            in_dist_preds = [p.prediction for p in agent.predict_batch(in_dist_smiles)]
            drift_in_dist = monitor.evaluate_batch_drift(in_dist_smiles, in_dist_preds).to_dict()

            shifted_smiles = [
                "CCCCCCCCCCCCCCCCCC(=O)O",
                "c1ccc2c(c1)ccc3c2ccc4c3cccc4",
                "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
                "O=C1CCCCCCCCCCCCCCC1",
                "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
            ] * 8
            shifted_preds = [p.prediction for p in agent.predict_batch(shifted_smiles)]
            drift_shifted = monitor.evaluate_batch_drift(shifted_smiles, shifted_preds).to_dict()

            mlops_models.append(
                {
                    "model_name": rec.model_name,
                    "version": rec.version,
                    "stage": rec.stage,
                    "data_version": rec.data_version,
                    "split_method": rec.split_method,
                    "git_sha": rec.git_sha,
                    "created_at": rec.created_at,
                    "n_train": res.n_train,
                    "n_val": res.n_val,
                    "n_test": res.n_test,
                    "metrics": res.metrics,
                    "metric_cis": res.metric_cis,
                    "model_card_path": f"docs/v2/model_cards/{rec.model_name}-{rec.version}.md",
                    "monitoring": {
                        "in_distribution": drift_in_dist,
                        "shifted_probe": drift_shifted,
                    },
                }
            )

        _write_json(
            out / "mlops.json",
            {"generated_at": generated_at, "models": mlops_models},
        )

        # 5. Run Phase 8 release criteria gate & build trend history from nightly snapshots + current run
        gate_report = evaluate_release_gate(
            criteria_path=Path("configs/release_criteria.yaml"),
            out_dir=tmp_path / "gate",
        ).to_dict()
        _write_json(out / "gate.json", gate_report)

        history_points: List[Dict[str, Any]] = []
        history_root = Path("eval_results/history")
        if history_root.exists():
            for date_dir in sorted(p for p in history_root.iterdir() if p.is_dir()):
                g_file = date_dir / "gate" / "gate_report.json"
                if g_file.exists():
                    g_data = json.loads(g_file.read_text(encoding="utf-8"))
                    m = g_data.get("metrics", {})
                    crits = g_data.get("criteria", [])
                    history_points.append(
                        {
                            "date": date_dir.name,
                            "evaluated_at": g_data.get("evaluated_at", date_dir.name),
                            "all_passed": bool(g_data.get("all_passed", False)),
                            "passed_criteria": sum(1 for c in crits if c.get("passed")),
                            "total_criteria": len(crits),
                            "routing_accuracy": m.get("routing_accuracy"),
                            "smiles_validity": m.get("smiles_validity"),
                            "chemstore_t0_p95_ms": m.get("chemstore_t0_p95_ms"),
                            "chemstore_backend": g_data.get("chemstore_backend"),
                            "max_loop_cost_usd": m.get("max_loop_cost_usd"),
                        }
                    )

        # Always include the freshly measured snapshot so the trend view has real data
        today_str = generated_at[:10]
        cur_m = gate_report.get("metrics", {})
        cur_crits = gate_report.get("criteria", [])
        current_point = {
            "date": today_str,
            "evaluated_at": gate_report["evaluated_at"],
            "all_passed": bool(gate_report["all_passed"]),
            "passed_criteria": sum(1 for c in cur_crits if c.get("passed")),
            "total_criteria": len(cur_crits),
            "routing_accuracy": cur_m.get("routing_accuracy"),
            "smiles_validity": cur_m.get("smiles_validity"),
            "chemstore_t0_p95_ms": cur_m.get("chemstore_t0_p95_ms"),
            "chemstore_backend": gate_report.get("chemstore_backend"),
            "max_loop_cost_usd": cur_m.get("max_loop_cost_usd"),
        }
        if not history_points or history_points[-1]["date"] != today_str:
            history_points.append(current_point)
        else:
            history_points[-1] = current_point

        _write_json(
            out / "history.json",
            {"generated_at": generated_at, "snapshots": history_points},
        )

    return {
        "out_dir": str(out),
        "generated_at": generated_at,
        "files": sorted(p.name for p in out.glob("*.json")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export real repository JSON artifacts for the dashboard.")
    parser.add_argument("--out", default="dashboard/public/data", help="Output directory for dashboard JSON files")
    args = parser.parse_args()
    summary = export_all(args.out)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
