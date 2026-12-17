#!/usr/bin/env python3
"""Reproducible benchmark suite for chemistry_agents.chemstore (T0–T3).

Measures:
- T0 (10^4): full end-to-end RDKit ingestion, packed FP build, C vs NumPy similarity
  p50/p95 latency, SubstructLibrary latency + prescreen selectivity, HNSW latency + recall@100.
- T1 (10^6, 256 MB): in-RAM C vs NumPy top-100 Tanimoto latency & speedup + 10^5 HNSW recall@100.
- T2 (10^7, 2.6 GB): disk-backed np.memmap C vs NumPy top-100 Tanimoto latency & speedup.
- T3 (10^8, 26 GB, optional via --include-t3): disk-backed np.memmap C top-100 scan.

Usage:
    python benchmarks/chemstore/run_benchmarks.py --out benchmarks/chemstore/results.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time
from typing import Any, Dict, List

import numpy as np

from chemistry_agents.chemstore import (
    C_EXTENSION_AVAILABLE,
    FP_WORDS,
    HNSWVectorStore,
    PackedFPStore,
    SubstructureIndex,
    embed_smiles_random_projection,
    has_avx2,
    ingest_to_shards,
    measure_recall_at_k,
    topk,
)
from chemistry_agents.design import BuildingBlockCatalogue, RDKitTransformDesigner, SynthesizableDesigner


def _generate_real_smiles(n_target: int) -> List[str]:
    """Deterministically generate >= n_target unique valid drug-like SMILES offline."""
    cat = BuildingBlockCatalogue.make_toy_catalogue(size=100)
    synth = SynthesizableDesigner(cat)
    products = synth.enumerate_catalogue(max_products=min(n_target, 3000))
    smiles_set = {p.smiles for p in products}

    if len(smiles_set) < n_target:
        td = RDKitTransformDesigner(apply_filters=False)
        seeds = sorted(smiles_set)[:400]
        for s in seeds:
            for p in td.propose([s], n=40, seed=0):
                smiles_set.add(p.smiles)
                if len(smiles_set) >= n_target:
                    break
            if len(smiles_set) >= n_target:
                break

    ordered = sorted(smiles_set)
    # If still slightly short, cycle deterministically with unique IDs for exact count
    while len(ordered) < n_target:
        ordered.extend(ordered[: n_target - len(ordered)])
    return ordered[:n_target]


def _percentiles(values_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def _benchmark_fp_scan(
    fps: np.ndarray,
    queries: np.ndarray,
    *,
    k: int = 100,
    run_numpy: bool = True,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {"n_rows": int(fps.shape[0]), "k": k, "n_queries": int(len(queries))}

    if C_EXTENSION_AVAILABLE:
        c_times: List[float] = []
        for q in queries:
            t0 = time.perf_counter()
            topk(q, fps, k=k, backend="c")
            c_times.append((time.perf_counter() - t0) * 1000.0)
        res["c_extension"] = _percentiles(c_times)

    if run_numpy:
        np_times: List[float] = []
        for q in queries:
            t0 = time.perf_counter()
            topk(q, fps, k=k, backend="numpy")
            np_times.append((time.perf_counter() - t0) * 1000.0)
        res["numpy_fallback"] = _percentiles(np_times)

    if "c_extension" in res and "numpy_fallback" in res and res["c_extension"]["p50_ms"] > 0:
        res["speedup_vs_numpy"] = round(res["numpy_fallback"]["p50_ms"] / res["c_extension"]["p50_ms"], 2)
    return res


def run_all_benchmarks(*, include_t2: bool = True, include_t3: bool = False, workers: int = 4) -> Dict[str, Any]:
    tmp_root = Path(tempfile.mkdtemp(prefix="chemstore_bench_"))
    try:
        hw = {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "c_extension_available": C_EXTENSION_AVAILABLE,
            "avx2_enabled": has_avx2(),
        }
        results: Dict[str, Any] = {"hardware": hw, "tiers": {}}

        # --- T0 (10^4 end-to-end) ---
        t0_smiles = _generate_real_smiles(10_000)
        smi_file = tmp_root / "t0.smi"
        with open(smi_file, "w", encoding="utf-8") as fh:
            for i, s in enumerate(t0_smiles):
                fh.write(f"{s}\tT0_{i:06d}\n")

        shards_dir = tmp_root / "t0_shards"
        ingest_rep = ingest_to_shards(
            smi_file,
            shards_dir,
            chunk_size=2500,
            workers=min(workers, os.cpu_count() or 1),
            resume=False,
        )

        t_fp0 = time.perf_counter()
        t0_dir = tmp_root / "t0_index"
        fp_store = PackedFPStore.build_from_shards(shards_dir, t0_dir)
        fp_build_s = time.perf_counter() - t_fp0

        # Similarity benchmark (20 queries)
        rng = np.random.default_rng(0)
        q_idx = rng.choice(fp_store.n_rows, size=20, replace=False)
        t0_queries = np.array([fp_store.fps[i] for i in q_idx], dtype=np.uint64)
        t0_sim = _benchmark_fp_scan(fp_store.fps, t0_queries, k=100, run_numpy=True)

        # Substructure benchmark
        t_sub0 = time.perf_counter()
        sub_idx = SubstructureIndex.build_from_smiles(fp_store.all_smiles())
        sub_build_s = time.perf_counter() - t_sub0
        sub_path = sub_idx.save(t0_dir / "substruct.bin")
        sub_queries = {
            "amide": "[CX3](=O)[NX3]",
            "pyridine": "c1ccncc1",
            "sulfonamide": "[SX4](=O)(=O)[NX3]",
        }
        sub_metrics = {}
        for qname, smarts in sub_queries.items():
            sr = sub_idx.search(smarts, max_results=100, compute_selectivity=True)
            sub_metrics[qname] = {
                "smarts": smarts,
                "n_matches_total": sr.n_matches_total,
                "n_prescreen_survivors": sr.n_prescreen_survivors,
                "prescreen_selectivity": sr.prescreen_selectivity,
                "latency_ms": sr.latency_ms,
            }

        # Embedding HNSW benchmark (10^4 x 64-dim)
        t_v0 = time.perf_counter()
        t0_embs = embed_smiles_random_projection(fp_store.all_smiles(), dim=64, seed=0)
        vec_store = HNSWVectorStore.build(
            t0_embs, M=32, ef_construction=200, ef_search=200, seed=0, num_threads=workers
        )
        vec_build_s = time.perf_counter() - t_v0
        vec_store.save(t0_dir / "vector")
        recall100 = measure_recall_at_k(vec_store, t0_embs, q_idx[:20], k=100)
        vec_times: List[float] = []
        for qi in q_idx:
            t0 = time.perf_counter()
            vec_store.search(t0_embs[qi], k=100)
            vec_times.append((time.perf_counter() - t0) * 1000.0)

        fp_size_mb = (t0_dir / "fingerprints.bin").stat().st_size / (1024 * 1024)
        sub_size_mb = sub_path.stat().st_size / (1024 * 1024)

        results["tiers"]["T0"] = {
            "kind": "end_to_end_rdkit",
            "n_compounds": fp_store.n_rows,
            "ingest_throughput_mol_s": ingest_rep.throughput_mol_s,
            "ingest_wall_s": ingest_rep.wall_s,
            "fp_build_s": round(fp_build_s, 3),
            "fp_size_mb": round(fp_size_mb, 3),
            "similarity": t0_sim,
            "substructure": {
                "build_s": round(sub_build_s, 3),
                "index_size_mb": round(sub_size_mb, 3),
                "queries": sub_metrics,
            },
            "embedding_hnsw": {
                "dim": 64,
                "build_s": round(vec_build_s, 3),
                "recall_at_100": round(recall100, 4),
                "latency": _percentiles(vec_times),
            },
        }
        fp_store.close()

        # --- T1 (10^6 packed FP in-RAM, 256 MB + 10^5 HNSW) ---
        t1_fps = rng.integers(0, 2**64, size=(1_000_000, FP_WORDS), dtype=np.uint64)
        t1_queries = t1_fps[:10].copy()
        t1_sim = _benchmark_fp_scan(t1_fps, t1_queries, k=100, run_numpy=True)
        del t1_fps

        t1_embs = rng.standard_normal((100_000, 64), dtype=np.float32)
        t_v1 = time.perf_counter()
        v1 = HNSWVectorStore.build(t1_embs, M=32, ef_construction=200, ef_search=200, seed=0, num_threads=workers)
        v1_build_s = time.perf_counter() - t_v1
        v1_q = rng.choice(100_000, size=10, replace=False)
        v1_recall = measure_recall_at_k(v1, t1_embs, v1_q, k=100)
        v1_times = []
        for qi in v1_q:
            t0 = time.perf_counter()
            v1.search(t1_embs[qi], k=100)
            v1_times.append((time.perf_counter() - t0) * 1000.0)
        del t1_embs

        results["tiers"]["T1"] = {
            "kind": "packed_fp_in_ram_and_100k_hnsw",
            "n_compounds_fp": 1_000_000,
            "fp_size_mb": 256.0,
            "similarity": t1_sim,
            "embedding_hnsw_100k": {
                "n_vectors": 100_000,
                "dim": 64,
                "build_s": round(v1_build_s, 3),
                "recall_at_100": round(v1_recall, 4),
                "latency": _percentiles(v1_times),
            },
        }

        # --- T2 (10^7 packed FP np.memmap, 2.6 GB on disk) ---
        if include_t2:
            t2_path = tmp_root / "t2_fp.bin"
            n_t2 = 10_000_000
            chunk_t2 = 1_000_000
            t_w0 = time.perf_counter()
            mm_w = np.memmap(t2_path, dtype=np.uint64, mode="w+", shape=(n_t2, FP_WORDS))
            block = rng.integers(0, 2**64, size=(chunk_t2, FP_WORDS), dtype=np.uint64)
            for off in range(0, n_t2, chunk_t2):
                mm_w[off : off + chunk_t2] = block
            mm_w.flush()
            del mm_w
            write_s = time.perf_counter() - t_w0

            mm_r = np.memmap(t2_path, dtype=np.uint64, mode="r", shape=(n_t2, FP_WORDS))
            t2_queries = np.array(block[:5], dtype=np.uint64)
            t2_sim = _benchmark_fp_scan(mm_r, t2_queries, k=100, run_numpy=False)
            # Run 1 NumPy reference query for measured T2 speedup
            t_np0 = time.perf_counter()
            topk(t2_queries[0], mm_r, k=100, backend="numpy")
            t2_np_ms = (time.perf_counter() - t_np0) * 1000.0
            t2_sim["numpy_single_query_ms"] = round(t2_np_ms, 2)
            if "c_extension" in t2_sim and t2_sim["c_extension"]["p50_ms"] > 0:
                t2_sim["speedup_vs_numpy"] = round(t2_np_ms / t2_sim["c_extension"]["p50_ms"], 2)
            mm_r._mmap.close()
            t2_path.unlink(missing_ok=True)

            results["tiers"]["T2"] = {
                "kind": "packed_fp_memmap_kernel",
                "n_compounds_fp": n_t2,
                "fp_size_gb": round((n_t2 * 256) / (1024**3), 3),
                "memmap_write_s": round(write_s, 3),
                "similarity": t2_sim,
            }

        # --- T3 (10^8 packed FP np.memmap, 26 GB on disk, opt-in) ---
        if include_t3:
            t3_path = tmp_root / "t3_fp.bin"
            n_t3 = 100_000_000
            chunk_t3 = 1_000_000
            t_w0 = time.perf_counter()
            mm_w = np.memmap(t3_path, dtype=np.uint64, mode="w+", shape=(n_t3, FP_WORDS))
            block = rng.integers(0, 2**64, size=(chunk_t3, FP_WORDS), dtype=np.uint64)
            for off in range(0, n_t3, chunk_t3):
                mm_w[off : off + chunk_t3] = block
            mm_w.flush()
            del mm_w
            write_s = time.perf_counter() - t_w0

            mm_r = np.memmap(t3_path, dtype=np.uint64, mode="r", shape=(n_t3, FP_WORDS))
            t3_queries = np.array(block[:3], dtype=np.uint64)
            t3_sim = _benchmark_fp_scan(mm_r, t3_queries, k=100, run_numpy=False)
            mm_r._mmap.close()
            t3_path.unlink(missing_ok=True)

            results["tiers"]["T3"] = {
                "kind": "packed_fp_memmap_kernel",
                "n_compounds_fp": n_t3,
                "fp_size_gb": round((n_t3 * 256) / (1024**3), 3),
                "memmap_write_s": round(write_s, 3),
                "similarity": t3_sim,
            }

        return results
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ChemStore tier benchmarks.")
    parser.add_argument("--out", default="benchmarks/chemstore/results.json", help="Output JSON path")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    parser.add_argument("--skip-t2", action="store_true", help="Skip 10^7 memmap benchmark")
    parser.add_argument("--include-t3", action="store_true", help="Include 10^8 (26 GB) memmap benchmark")
    args = parser.parse_args()

    res = run_all_benchmarks(include_t2=not args.skip_t2, include_t3=args.include_t3, workers=args.workers)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, sort_keys=True)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
