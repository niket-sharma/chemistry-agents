"""Evaluation runner aggregating trajectory checks, determinism, routing eval, and taxonomy."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .checks import check_determinism, evaluate_run_dir
from .routing_eval import evaluate_routing
from .taxonomy import CheckResult, FAILURE_CATEGORIES, aggregate_taxonomy


def discover_run_dirs(runs_root: Path | str) -> List[Path]:
    """Find all run directories containing ``manifest.json`` under ``runs_root``."""
    root = Path(runs_root)
    if not root.exists():
        return []
    if (root / "manifest.json").exists():
        return [root]
    return sorted(p.parent for p in root.glob("*/manifest.json"))


def evaluate_runs(
    runs_root: Path | str,
    *,
    out_dir: Optional[Path | str] = None,
    routing_dataset: Optional[Path | str] = None,
    min_routing_accuracy: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate all runs under ``runs_root`` (plus optional routing benchmark)."""
    run_dirs = discover_run_dirs(runs_root)
    all_results: List[CheckResult] = []
    per_run_summary: Dict[str, Dict[str, Any]] = {}

    for rdir in run_dirs:
        run_checks = evaluate_run_dir(rdir)
        all_results.extend(run_checks)
        run_id = run_checks[0].run_id if run_checks else rdir.name
        per_run_summary[run_id] = {
            "run_dir": str(rdir),
            "passed": all(c.passed for c in run_checks),
            "n_checks": len(run_checks),
            "n_failed_checks": sum(1 for c in run_checks if not c.passed),
            "checks": [c.to_dict() for c in run_checks],
        }

    det_checks = check_determinism(run_dirs)
    all_results.extend(det_checks)

    routing_report: Optional[Dict[str, Any]] = None
    if routing_dataset is not None:
        routing_report, routing_check = evaluate_routing(routing_dataset)
        if min_routing_accuracy is not None:
            routing_check.passed = routing_report["accuracy"] >= min_routing_accuracy
        all_results.append(routing_check)

    taxonomy = aggregate_taxonomy(all_results, n_runs=len(run_dirs))
    failed_checks = [c for c in all_results if not c.passed]

    summary: Dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "runs_root": str(runs_root),
        "n_runs": len(run_dirs),
        "all_passed": len(failed_checks) == 0,
        "taxonomy": taxonomy,
        "runs": per_run_summary,
        "determinism": [c.to_dict() for c in det_checks],
        "routing": routing_report,
        "failed_checks": [c.to_dict() for c in failed_checks],
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)
        with open(out_path / "summary.md", "w", encoding="utf-8") as fh:
            fh.write(render_summary_markdown(summary))

    return summary


def render_summary_markdown(summary: Dict[str, Any]) -> str:
    """Render evaluation summary and failure taxonomy as Markdown."""
    tax = summary["taxonomy"]
    lines: List[str] = [
        "# Agent Evaluation Summary",
        "",
        f"- **Evaluated at:** `{summary['evaluated_at']}`",
        f"- **Runs evaluated:** {summary['n_runs']}",
        f"- **Checks run:** {tax['total_checks']} (failed: {tax['failed_checks']})",
        f"- **Overall status:** {'PASS' if summary['all_passed'] else 'FAIL'}",
        "",
        "## Failure Taxonomy",
        "",
        "| Category | Failure Count | Runs Affected | Run Rate |",
        "|---|---:|---:|---:|",
    ]
    for cat in FAILURE_CATEGORIES:
        info = tax["categories"][cat]
        lines.append(
            f"| `{cat}` | {info['count']} | {info['runs_affected']} | {info['run_rate']:.2%} |"
        )

    if summary.get("routing") is not None:
        rt = summary["routing"]
        lines.extend(
            [
                "",
                "## Specialist Routing Evaluation",
                "",
                f"- **Dataset:** `{rt['dataset']}` ({rt['n_queries']} queries)",
                f"- **Accuracy:** {rt['accuracy']:.2%} ({rt['n_correct']}/{rt['n_queries']})",
                "",
                "| Class | Support | Precision | Recall | F1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cls_name, metrics in rt["per_class"].items():
            lines.append(
                f"| `{cls_name}` | {int(metrics['support'])} | {metrics['precision']:.3f} | "
                f"{metrics['recall']:.3f} | {metrics['f1']:.3f} |"
            )

    if summary["failed_checks"]:
        lines.extend(["", "## Failed Checks", ""])
        for chk in summary["failed_checks"]:
            lines.append(f"### `{chk['check_name']}` ({chk['run_id']})")
            for fail in chk["failures"][:10]:
                lines.append(
                    f"- `step_index={fail['step_index']}` (`{fail['category']}`): {fail['message']}"
                )

    lines.append("")
    return "\n".join(lines)
