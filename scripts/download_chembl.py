#!/usr/bin/env python3
"""Fetch and standardize ChEMBL bioactivity records for a target (Phase 6).

Usage:
    python scripts/download_chembl.py --target CHEMBL4282 --out data/chembl/akt1
"""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from chemistry_agents.evals.replay.chembl_ingest import ingest_chembl_target


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download and standardize ChEMBL target bioactivity data.")
    parser.add_argument("--target", default="CHEMBL4282", help="ChEMBL target ID (e.g. CHEMBL4282 for AKT1)")
    parser.add_argument("--out", default="data/chembl/akt1", help="Output directory")
    parser.add_argument("--max-records", type=int, default=None, help="Optional cap on fetched raw records")
    args = parser.parse_args(argv)

    meta = ingest_chembl_target(args.target, args.out, max_records=args.max_records)
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
