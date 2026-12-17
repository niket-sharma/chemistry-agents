"""CLI entry point for the agent evaluation harness.

Usage:
    python -m chemistry_agents.evals.run --runs runs/ --out eval_results/
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .runner import evaluate_runs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate recorded agent trajectories and routing.")
    parser.add_argument("--runs", required=True, help="Directory containing run subdirectories (or a single run dir)")
    parser.add_argument("--out", required=True, help="Output directory for summary.json and summary.md")
    parser.add_argument(
        "--routing-eval",
        default=None,
        help="Optional path to routing eval JSONL (e.g. data/evals/routing_v1.jsonl)",
    )
    parser.add_argument(
        "--min-routing-accuracy",
        type=float,
        default=None,
        help="Minimum routing accuracy required to pass (defaults to 1.0 when omitted)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    summary = evaluate_runs(
        args.runs,
        out_dir=args.out,
        routing_dataset=args.routing_eval,
        min_routing_accuracy=args.min_routing_accuracy,
    )

    if not summary["all_passed"]:
        for chk in summary["failed_checks"]:
            for fail in chk["failures"]:
                print(
                    f"FAIL [{fail['run_id']}] {fail['check_name']} ({fail['category']}) "
                    f"step_index={fail['step_index']}: {fail['message']}",
                    file=sys.stderr,
                )
        return 1

    print(
        f"PASS: {summary['n_runs']} run(s), {summary['taxonomy']['total_checks']} check(s) passed -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
