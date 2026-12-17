"""CLI entry point for running a closed DMTA loop.

Usage:
    python -m chemistry_agents.loop.cli --config configs/dmta/akt1.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from .config import DMTAConfig
from .orchestrator import DMTALoop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a closed-loop DMTA optimization campaign.")
    parser.add_argument("--config", required=True, help="Path to DMTA YAML config (e.g. configs/dmta/akt1.yaml)")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic random seed (overrides config)")
    parser.add_argument("--runs-dir", default=None, help="Output directory for run artifacts (overrides config)")
    parser.add_argument("--run-id", default=None, help="Explicit run identifier (optional)")
    parser.add_argument("--max-cycles", type=int, default=None, help="Override max_cycles")
    parser.add_argument(
        "--review-mode",
        choices=["auto", "gated"],
        default=None,
        help="Override review_mode ('auto' or 'gated')",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = DMTAConfig.from_yaml(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.runs_dir is not None:
        cfg.runs_dir = args.runs_dir
    if args.max_cycles is not None:
        cfg.max_cycles = args.max_cycles
    if args.review_mode is not None:
        cfg.review_mode = args.review_mode

    loop = DMTALoop(cfg)
    result = loop.run(run_id=args.run_id)

    summary = {
        "run_id": result.run_id,
        "target_id": result.target_id,
        "stop_reason": result.stop_reason,
        "n_cycles": len(result.cycles),
        "n_pareto_front": len(result.pareto_front),
        "final_hypervolume": result.cycles[-1].hypervolume if result.cycles else 0.0,
        "oracle_calls": int(result.manifest.totals["n_oracle_calls"]),
        "report_md": str(result.report_md_path),
        "report_json": str(result.report_json_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
