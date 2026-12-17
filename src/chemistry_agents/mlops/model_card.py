"""Model card generator for registered predictor versions (Phase 7)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from .registry import ModelVersionRecord


def render_model_card(
    record: ModelVersionRecord,
    *,
    intended_use: str,
    out_of_scope: str,
    oversight_requirement: str,
    known_failure_modes: Optional[List[str]] = None,
) -> str:
    """Render a structured Markdown model card traceable to real registered metrics."""
    failures = known_failure_modes or [
        (
            "Out-of-applicability-domain molecules (`max_train_tanimoto < 0.30`) show higher prediction "
            "error and trigger a low-confidence warning."
        ),
        (
            "Single-point QSAR predictions do not model assay heterogeneity, stereoisomer-specific "
            "binding cliffs, or formulation effects."
        ),
        "See `docs/v2/FAILURE_TAXONOMY.md` for system-level agent failure modes.",
    ]

    lines: List[str] = [
        f"# Model Card — `{record.model_name}` (`v{record.version}`)",
        "",
        f"- **Stage:** `{record.stage}`",
        f"- **Git SHA:** `{record.git_sha}`",
        f"- **Created (UTC):** `{record.created_at}`",
        f"- **Data version / checksum:** `{record.data_version}`",
        f"- **Split method:** `{record.split_method}`",
        f"- **MLflow run ID:** `{record.mlflow_run_id or 'local-json-only'}`",
        "",
        "## Intended Use & Scope",
        "",
        f"- **Intended use:** {intended_use}",
        f"- **Out of scope:** {out_of_scope}",
        "",
        "## Evaluation Metrics (Held-Out Scaffold Test Set)",
        "",
        "| Metric | Value | 95% Bootstrap CI |",
        "|---|---:|---|",
    ]
    for mk, mv in sorted(record.metrics.items()):
        ci = record.metric_cis.get(mk)
        ci_str = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci and len(ci) == 2 else "—"
        lines.append(f"| `{mk}` | {mv:.4f} | {ci_str} |")

    lines.extend(
        [
            "",
            "## Training Configuration",
            "",
        ]
    )
    for k, v in sorted(record.training_config.items()):
        lines.append(f"- `{k}`: `{v}`")

    ad_thresh = record.training_config.get("ad_tanimoto_threshold", 0.30)
    lines.extend(
        [
            "",
            "## Applicability Domain",
            "",
            (
                "- Computed per prediction via Morgan (r=2, 2048-bit) max Tanimoto similarity "
                "to the training set (`chemstore`)."
            ),
            (
                f"- Predictions with `max_train_tanimoto < {ad_thresh}` are flagged "
                "`in_applicability_domain=False` and receive a low-confidence warning in gated mode."
            ),
            "",
            "## Known Failure Modes",
            "",
        ]
    )
    for item in failures:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Human Oversight & Promotion Policy",
            "",
            f"- **Oversight requirement:** {oversight_requirement}",
            (
                "- **Promotion policy:** Automatic promotion to `production` is prohibited. "
                "Candidate versions trained by scheduled retraining open a pull request with updated "
                "metrics and model cards and require explicit human review and merge."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_model_card(
    record: ModelVersionRecord,
    out_dir: Path | str = "docs/v2/model_cards",
    *,
    intended_use: str,
    out_of_scope: str,
    oversight_requirement: str,
    known_failure_modes: Optional[List[str]] = None,
) -> Path:
    """Write ``docs/v2/model_cards/<model>-<version>.md`` and return its path."""
    out_path = Path(out_dir) / f"{record.model_name}-{record.version}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = render_model_card(
        record,
        intended_use=intended_use,
        out_of_scope=out_of_scope,
        oversight_requirement=oversight_requirement,
        known_failure_modes=known_failure_modes,
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path
