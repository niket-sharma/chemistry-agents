"""Per-run markdown and JSON report generator for DMTA campaigns."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .config import DMTAConfig
from .orchestrator import LoopResult


def build_report_payload(result: LoopResult, config: DMTAConfig) -> Dict[str, Any]:
    """Build structured JSON report payload with full provenance and route attribution."""
    # Aggregate per-transform attribution across all cycles
    transform_totals: Dict[str, Dict[str, Any]] = {}
    for cyc in result.cycles:
        for tname, info in cyc.sar_summary.items():
            entry = transform_totals.setdefault(tname, {"count": 0, "weighted_deltas": {}})
            cnt = int(info.get("count", 0))
            entry["count"] += cnt
            for prop, mean_d in info.get("mean_deltas", {}).items():
                entry["weighted_deltas"][prop] = entry["weighted_deltas"].get(prop, 0.0) + float(mean_d) * cnt

    transform_attribution: Dict[str, Dict[str, Any]] = {}
    for tname, entry in sorted(transform_totals.items()):
        cnt = max(1, entry["count"])
        transform_attribution[tname] = {
            "count": entry["count"],
            "mean_deltas": {k: round(v / cnt, 4) for k, v in entry["weighted_deltas"].items()},
        }

    return {
        "run_id": result.run_id,
        "target_id": result.target_id,
        "stop_reason": result.stop_reason,
        "seed": config.seed,
        "config_hash": config.config_hash(),
        "totals": dict(result.manifest.totals),
        "n_total_compounds": len(result.all_compounds),
        "n_pareto_front": len(result.pareto_front),
        "n_route_backed_front": sum(1 for r in result.pareto_front if r.route is not None),
        "cycles": [c.to_dict() for c in result.cycles],
        "transform_attribution": transform_attribution,
        "pareto_front": [r.to_dict() for r in result.pareto_front],
    }


def render_report_markdown(payload: Dict[str, Any]) -> str:
    """Render a concise, auditable Markdown campaign report."""
    totals = payload["totals"]
    lines: List[str] = [
        f"# DMTA Campaign Report — `{payload['target_id']}`",
        "",
        f"- **Run ID:** `{payload['run_id']}`",
        f"- **Seed:** `{payload['seed']}`",
        f"- **Stop reason:** `{payload['stop_reason']}`",
        f"- **Total compounds evaluated:** {payload['n_total_compounds']}",
        f"- **Final Pareto front size:** {payload['n_pareto_front']} "
        f"(route-backed: {payload['n_route_backed_front']}, "
        f"score-estimated: {payload['n_pareto_front'] - payload['n_route_backed_front']})",
        f"- **Oracle calls:** {int(totals.get('n_oracle_calls', 0))}",
        f"- **Tool calls:** {int(totals.get('n_tool_calls', 0))}",
        f"- **Total cost (USD):** ${float(totals.get('cost_usd', 0.0)):.4f}",
        f"- **Wall time (s):** {float(totals.get('wall_s', 0.0)):.2f}",
        "",
        "## Pareto-Front Movement by Cycle",
        "",
        (
            "| Cycle | Proposed | Scored | Front Size | Hypervolume | HV Delta | "
            "Mean Desirability | Oracle Calls | Decision |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in payload["cycles"]:
        lines.append(
            f"| {c['cycle']} | {c['n_proposed']} | {c['n_scored']} | {c['front_size']} | "
            f"{c['hypervolume']:.4f} | {c['hypervolume_delta']:+.4f} | "
            f"{c['mean_front_desirability']:.4f} | {c['oracle_calls_total']} | {c['decision']} |"
        )

    lines.extend(
        [
            "",
            "## Top Pareto-Front Compounds",
            "",
            "| Rank | SMILES | Aggregate Desirability | Synthesizability | Cycle | Transform | Provenance Chain |",
            "|---:|---|---:|---|---:|---|---|",
        ]
    )
    for rank, rec in enumerate(payload["pareto_front"][:15], start=1):
        chain_str = " -> ".join(f"{step['transform']}@{step['cycle']}" for step in rec["provenance_chain"])
        lines.append(
            f"| {rank} | `{rec['smiles']}` | {rec['aggregate_desirability']:.4f} | "
            f"{rec['synthesizability_kind']} | {rec['cycle_introduced']} | "
            f"`{rec['transform_name']}` | {chain_str} |"
        )

    route_backed = [r for r in payload["pareto_front"] if r.get("route") is not None]
    if route_backed:
        lines.extend(
            [
                "",
                "## Route-Backed Synthesizable Proposals",
                "",
                "| Product SMILES | Reaction | Reactants | Depth |",
                "|---|---|---|---:|",
            ]
        )
        for rec in route_backed[:15]:
            rt = rec["route"]
            reactants_str = " + ".join(f"`{r}`" for r in rt["reactants"])
            lines.append(
                f"| `{rec['smiles']}` | `{rt['reaction_name']}` | {reactants_str} | {rt['depth']} |"
            )

    if payload["transform_attribution"]:
        lines.extend(
            [
                "",
                "## Per-Transform SAR Attribution",
                "",
                "| Transform | Count | Mean Aggregate Desirability Delta |",
                "|---|---:|---:|",
            ]
        )
        ranked = sorted(
            payload["transform_attribution"].items(),
            key=lambda kv: kv[1]["mean_deltas"].get("aggregate_desirability", 0.0),
            reverse=True,
        )
        for tname, info in ranked[:15]:
            delta = info["mean_deltas"].get("aggregate_desirability", 0.0)
            lines.append(f"| `{tname}` | {info['count']} | {delta:+.4f} |")

    lines.append("")
    return "\n".join(lines)


def write_run_report(result: LoopResult, config: DMTAConfig) -> None:
    """Write ``report.json`` and ``report.md`` into ``result.run_dir``."""
    payload = build_report_payload(result, config)
    with open(result.report_json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    with open(result.report_md_path, "w", encoding="utf-8") as fh:
        fh.write(render_report_markdown(payload))
