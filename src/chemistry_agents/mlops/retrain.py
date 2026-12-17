"""Human-gated retraining workflow helper (opens PR diff; NEVER auto-promotes to production)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from .pipeline import run_training_pipeline
from .registry import DEFAULT_REGISTRY_DIR, ModelRegistry


def render_retrain_pr_body(
    *,
    model_name: str,
    candidate_version: str,
    candidate_metrics: Dict[str, float],
    production_version: Optional[str],
    production_metrics: Optional[Dict[str, float]],
    model_card_path: str,
    trigger_reason: str,
) -> str:
    """Render Markdown PR body summarizing candidate vs production metrics."""
    lines: List[str] = [
        f"## Scheduled Retraining Candidate — `{model_name}` (`v{candidate_version}`)",
        "",
        f"- **Trigger reason:** `{trigger_reason}`",
        "- **Candidate stage:** `dev` (NOT auto-promoted — human merge required for promotion)",
        f"- **Model card:** `{model_card_path}`",
        "",
        "### Metric Diff vs Current Production",
        "",
        f"| Metric | Production (`{production_version or 'none'}`) | Candidate (`v{candidate_version}`) | Delta |",
        "|---|---:|---:|---:|",
    ]
    prod = production_metrics or {}
    for k in sorted(set(candidate_metrics.keys()) | set(prod.keys())):
        pv = prod.get(k)
        cv = candidate_metrics.get(k)
        p_str = f"{pv:.4f}" if pv is not None else "—"
        c_str = f"{cv:.4f}" if cv is not None else "—"
        d_str = f"{cv - pv:+.4f}" if (pv is not None and cv is not None) else "—"
        lines.append(f"| `{k}` | {p_str} | {c_str} | {d_str} |")

    lines.extend(
        [
            "",
            "### Promotion Checklist (Human Review Required)",
            "- [ ] Verified held-out scaffold metrics and 95% CIs against release criteria.",
            "- [ ] Reviewed updated model card and applicability-domain behavior.",
            "- [ ] Confirmed binary model artifacts are NOT committed to git (stored via registry/artifact storage).",
            "",
        ]
    )
    return "\n".join(lines)


def run_retrain_check(
    config_path: Path | str,
    *,
    seed: int = 0,
    candidate_version: Optional[str] = None,
    registry_dir: Path | str = DEFAULT_REGISTRY_DIR,
    model_cards_dir: Path | str = "docs/v2/model_cards",
    trigger_reason: str = "scheduled_dry_run",
    dry_run: bool = True,
    out_pr_md: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Rebuild candidate version, diff against production, and emit PR markdown without auto-promoting."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    model_name = str(cfg["model_name"])
    base_version = str(cfg.get("version", "1.0.0"))
    reg = ModelRegistry(registry_dir, enable_mlflow=False)

    prod_record = None
    try:
        _, prod_record = reg.resolve(f"{model_name}@production")
    except KeyError:
        prod_record = None

    resolved_candidate_version = candidate_version
    if resolved_candidate_version is None:
        if prod_record is not None and prod_record.version == base_version:
            resolved_candidate_version = f"{base_version}-candidate"
        else:
            resolved_candidate_version = base_version

    # Always register candidate in 'dev' stage — NEVER auto-promote to production
    pipe_res = run_training_pipeline(
        config_path,
        seed=seed,
        version_override=resolved_candidate_version,
        registry_dir=registry_dir,
        model_cards_dir=model_cards_dir,
        promote_to=None,
    )

    pr_body = render_retrain_pr_body(
        model_name=model_name,
        candidate_version=pipe_res.record.version,
        candidate_metrics=pipe_res.metrics,
        production_version=prod_record.version if prod_record else None,
        production_metrics=prod_record.metrics if prod_record else None,
        model_card_path=str(pipe_res.model_card_path),
        trigger_reason=trigger_reason,
    )
    if out_pr_md is not None:
        out_p = Path(out_pr_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(pr_body, encoding="utf-8")

    return {
        "model_name": model_name,
        "candidate_version": pipe_res.record.version,
        "candidate_stage": pipe_res.record.stage,
        "auto_promoted": False,
        "dry_run": dry_run,
        "production_version": prod_record.version if prod_record else None,
        "candidate_metrics": pipe_res.metrics,
        "model_card_path": str(pipe_res.model_card_path),
        "pr_body": pr_body,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run human-gated model retraining check.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate-version", default=None)
    parser.add_argument("--registry-dir", default=str(DEFAULT_REGISTRY_DIR))
    parser.add_argument("--model-cards-dir", default="docs/v2/model_cards")
    parser.add_argument("--trigger-reason", default="scheduled_dry_run")
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out-pr-md", default=None)
    args = parser.parse_args(argv)

    summary = run_retrain_check(
        args.config,
        seed=args.seed,
        candidate_version=args.candidate_version,
        registry_dir=args.registry_dir,
        model_cards_dir=args.model_cards_dir,
        trigger_reason=args.trigger_reason,
        dry_run=args.dry_run,
        out_pr_md=args.out_pr_md,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "pr_body"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
