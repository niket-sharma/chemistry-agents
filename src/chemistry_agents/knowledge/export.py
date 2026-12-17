"""Export mined design rules to Phase 2 transforms.yaml format and Markdown findings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml

from ..design.rdkit_transforms import TransformRule
from .rules import DesignRule


def export_rules_to_transforms_yaml(
    rules: Sequence[DesignRule],
    out_path: Path | str,
    *,
    source_description: str = "mined_mmp",
) -> Path:
    """Write mined design rules in Phase 2 ``transforms.yaml`` format for ``RDKitTransformDesigner``."""
    entries: List[Dict[str, Any]] = []
    for r in rules:
        entries.append(
            {
                "name": r.rule_id,
                "category": "mmp_mined",
                "smarts": r.smarts,
                "description": r.statement,
                "strategy_tags": [r.property_name, "potency"],
                "support": int(r.support),
                "mean_delta": float(r.mean_delta),
                "std_delta": float(r.std_delta),
                "ci_low": float(r.ci_low),
                "ci_high": float(r.ci_high),
                "scaffold_context": r.scaffold_context,
                "lhs": r.lhs,
                "rhs": r.rhs,
            }
        )

    payload = {
        "version": "1.0",
        "source": source_description,
        "n_transforms": len(entries),
        "transforms": entries,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
    return p


def rules_to_transform_rules(rules: Sequence[DesignRule]) -> List[TransformRule]:
    """Convert mined ``DesignRule`` objects directly into Phase 2 ``TransformRule`` objects."""
    return [r.to_mined_transform().to_transform_rule() for r in rules]


def render_design_rules_markdown(
    rules: Sequence[DesignRule],
    *,
    target_name: str,
    chembl_release: str,
    split_year: int,
    n_prior_compounds: int,
) -> str:
    """Render ``docs/v2/DESIGN_RULES.md`` with support counts, 95% CIs, and explicit limitations."""
    lines: List[str] = [
        f"# Mined Medicinal-Chemistry Design Rules — {target_name}",
        "",
        f"- **Source:** {chembl_release} (`{target_name}` bioactivity, CC BY-SA 3.0)",
        (
            f"- **Temporal scope (leakage-free):** mined strictly on prior compounds "
            f"(`first_year <= {split_year}`, n={n_prior_compounds})"
        ),
        f"- **Rules exported:** {len(rules)} (every rule carries support count `n` and 95% confidence interval)",
        "",
        "## Top Ranked Design Rules",
        "",
        "| Rule ID | Transform (`LHS -> RHS`) | Support (n) | Mean Δ pChEMBL | 95% CI | Std |",
        "|---|---|---:|---:|---|---:|",
    ]
    for r in rules[:25]:
        lines.append(
            f"| `{r.rule_id}` | `{r.lhs} -> {r.rhs}` | {r.support} | "
            f"{r.mean_delta:+.3f} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.std_delta:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Worked Findings",
            "",
        ]
    )
    for r in rules[:10]:
        lines.append(f"- **{r.rule_id}:** {r.statement}")

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            (
                "- **Single-cut MMP scope:** only single acyclic bond cuts "
                "(`rdMMPA.FragmentMol(maxCuts=1)`) are mined; scaffold hops and "
                "multi-site synergistic edits are not captured."
            ),
            (
                "- **Context dependence:** aggregate Δ pChEMBL averages across heterogeneous "
                "assay formats and scaffolds; wide confidence intervals reflect "
                "context-specific activity cliffs."
            ),
            (
                "- **Associational, not causal:** observational bioactivity pairs in ChEMBL "
                "reflect medicinal-chemist synthesis bias rather than randomized perturbations."
            ),
            "",
        ]
    )
    return "\n".join(lines)
