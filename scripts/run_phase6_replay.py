#!/usr/bin/env python3
"""Run Phase 6 retrospective ChEMBL replay + time-split MMP mining & ablation.

Usage:
    python scripts/download_chembl.py --target CHEMBL4282 --out data/chembl/akt1
    python scripts/run_phase6_replay.py --data data/chembl/akt1/bioactivity.parquet \\
        --meta data/chembl/akt1/metadata.json --split-year 2017 --seeds 0 1 2 3 4 \\
        --out benchmarks/replay/akt1_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from chemistry_agents.evals.replay import make_temporal_split, run_full_retrospective_experiment
from chemistry_agents.knowledge import DesignRule, export_rules_to_transforms_yaml, render_design_rules_markdown


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6 retrospective campaign replay and MMP ablation.")
    parser.add_argument("--data", required=True, help="Standardized ChEMBL bioactivity parquet path")
    parser.add_argument("--meta", default=None, help="Optional metadata.json from download_chembl.py")
    parser.add_argument("--split-year", type=int, required=True, help="Temporal split year (prior <= split-year)")
    parser.add_argument("--active-threshold", type=float, default=7.0, help="pChEMBL active threshold")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Random seeds (>=5)")
    parser.add_argument("--pool-cycles", type=int, default=10)
    parser.add_argument("--pool-batch-size", type=int, default=10)
    parser.add_argument("--denovo-cycles", type=int, default=3)
    parser.add_argument("--denovo-proposals", type=int, default=20)
    parser.add_argument("--mmp-min-support", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--out", default="benchmarks/replay/akt1_results.json", help="Output JSON path")
    parser.add_argument("--export-yaml", default="benchmarks/replay/akt1_mined_transforms.yaml")
    parser.add_argument("--design-rules-md", default="docs/v2/DESIGN_RULES.md")
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.data)
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8")) if args.meta and Path(args.meta).exists() else {}
    split = make_temporal_split(df, split_year=args.split_year, active_threshold=args.active_threshold)

    results = run_full_retrospective_experiment(
        split,
        seeds=args.seeds,
        pool_cycles=args.pool_cycles,
        pool_batch_size=args.pool_batch_size,
        denovo_cycles=args.denovo_cycles,
        denovo_proposals_per_cycle=args.denovo_proposals,
        mmp_min_support=args.mmp_min_support,
        n_estimators=args.n_estimators,
    )
    results["provenance"] = meta

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")

    rules = [DesignRule(**r) for r in results["top_design_rules"]]
    if args.export_yaml:
        src_desc = (
            f"{meta.get('chembl_release', 'ChEMBL')} "
            f"{meta.get('target_chembl_id', 'target')} prior<={args.split_year}"
        )
        export_rules_to_transforms_yaml(
            rules,
            args.export_yaml,
            source_description=src_desc,
        )
    if args.design_rules_md:
        md = render_design_rules_markdown(
            rules,
            target_name=f"AKT1 ({meta.get('target_chembl_id', 'CHEMBL4282')})",
            chembl_release=str(meta.get("chembl_release", "ChEMBL")),
            split_year=args.split_year,
            n_prior_compounds=int(len(split.prior)),
        )
        Path(args.design_rules_md).write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "split_summary": results["split_summary"],
                "n_mined_mmps_total": results["n_mined_mmps_total"],
                "n_exported_design_rules": results["n_exported_design_rules"],
                "pool_replay": {k: v["aggregate"] for k, v in results["pool_replay"].items()},
                "denovo_replay": {k: v["aggregate"] for k, v in results["denovo_replay"].items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
