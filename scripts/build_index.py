#!/usr/bin/env python3
"""Resumable CLI for building a ChemStore index (T0–T3 tiers).

Usage:
    python scripts/build_index.py --input molecules.smi --tier T0 --out data/index/my_lib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Optional, Sequence

from chemistry_agents.chemstore import (
    HNSWVectorStore,
    PackedFPStore,
    SubstructureIndex,
    embed_smiles_random_projection,
    ingest_to_shards,
)

TIER_LIMITS = {
    "T0": 10_000,
    "T1": 1_000_000,
    "T2": 10_000_000,
    "T3": 100_000_000,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a resumable ChemStore index.")
    parser.add_argument("--input", required=True, help="Input SMILES/CSV/TSV/SDF file")
    parser.add_argument("--tier", choices=list(TIER_LIMITS.keys()), default="T0", help="Target scale tier")
    parser.add_argument("--out", required=True, help="Output index directory")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    parser.add_argument("--chunk-size", type=int, default=10_000, help="Molecules per shard")
    parser.add_argument("--source-name", default="local", help="Dataset source name for provenance")
    parser.add_argument("--licence", default="unknown", help="Dataset licence for provenance")
    parser.add_argument("--with-substructure", action="store_true", help="Also build RDKit SubstructLibrary (T0-T2)")
    parser.add_argument("--with-embeddings", action="store_true", help="Also build HNSW vector index (T0-T1)")
    parser.add_argument("--no-resume", action="store_true", help="Disable resumable shard reuse")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out)
    shards_dir = out_dir / "shards"

    t0 = time.perf_counter()
    ingest_report = ingest_to_shards(
        args.input,
        shards_dir,
        chunk_size=args.chunk_size,
        workers=args.workers,
        resume=not args.no_resume,
        max_molecules=TIER_LIMITS[args.tier],
        source_name=args.source_name,
        licence=args.licence,
    )

    t_fp0 = time.perf_counter()
    fp_store = PackedFPStore.build_from_shards(shards_dir, out_dir)
    fp_build_s = time.perf_counter() - t_fp0

    sub_build_s: Optional[float] = None
    if args.with_substructure:
        t_s0 = time.perf_counter()
        sub_idx = SubstructureIndex.build_from_smiles(fp_store.all_smiles())
        sub_idx.save(out_dir / "substruct.bin")
        sub_build_s = time.perf_counter() - t_s0

    vec_build_s: Optional[float] = None
    if args.with_embeddings:
        t_v0 = time.perf_counter()
        embs = embed_smiles_random_projection(fp_store.all_smiles(), dim=64, seed=0)
        vec_store = HNSWVectorStore.build(embs, num_threads=args.workers)
        vec_store.save(out_dir / "vector")
        vec_build_s = time.perf_counter() - t_v0

    summary = {
        "tier": args.tier,
        "out_dir": str(out_dir),
        "n_rows": fp_store.n_rows,
        "ingest_throughput_mol_s": ingest_report.throughput_mol_s,
        "ingest_wall_s": ingest_report.wall_s,
        "fp_build_s": round(fp_build_s, 4),
        "substruct_build_s": round(sub_build_s, 4) if sub_build_s is not None else None,
        "vector_build_s": round(vec_build_s, 4) if vec_build_s is not None else None,
        "total_wall_s": round(time.perf_counter() - t0, 4),
        "sha256": ingest_report.sha256,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
