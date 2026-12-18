# ChemStore Search Architecture & Benchmarks (Phase 5)

**Reproducible benchmark command:** `python benchmarks/chemstore/run_benchmarks.py --workers 6 --include-t3 --out benchmarks/chemstore/results.json`
**Committed artifact:** [benchmarks/chemstore/results.json](../../benchmarks/chemstore/results.json)

---

## 1. Architecture Overview

```mermaid
flowchart LR
    Input["SMILES / SDF Input"] --> Ingest["ingest.py (chunked, resumable, ChunkExecutor)"]
    Ingest --> Std["standardize.py (Cleanup -> LargestFragment -> Uncharger -> canonical SMILES + InChIKey)"]
    Std --> Shards["Parquet Shards (snappy) + SHA-256 manifest"]
    Shards --> FP["fpstore.py (256 B/mol packed uint64[32], np.memmap)"]
    Shards --> Sub["substructure.py (RDKit SubstructLibrary + PatternHolder)"]
    Shards --> Vec["vectorstore.py (hnswlib cosine ANN)"]
    FP --> Kernel["_tanimoto.c (AVX2/POPCNT zero-copy min-heap) / NumPy fallback"]
    Kernel --> Query["query.py (ChemStore unified API)"]
    Sub --> Query
    Vec --> Query
    Query --> Tool["tools/chemstore_tool.py (offline traced tool)"]
    Query --> Loop["loop/orchestrator.py (novelty filter + SAR neighbors)"]
```

### Design Choices
- **Single source of truth for molecular identity (`standardize.py`):** deterministic, idempotent RDKit standardization (`Cleanup` → `LargestFragmentChooser(preferOrganic=True)` → `Uncharger` → optional `TautomerEnumerator`, off by default for speed → `telemetry.chem.canonical()` + `InChIKey`).
- **Packed binary fingerprint store (`fpstore.py`):** 2048-bit Morgan fingerprints (radius 2) packed into 256 bytes (`32 × uint64`) per compound alongside a Parquet metadata sidecar. Opened via `np.memmap(..., mode="r")` so multi-GB libraries scan directly off disk without materializing in RAM.
- **Zero-copy C/AVX2 Tanimoto kernel (`_tanimoto.c`):** reads directly from any Python buffer (`ndarray` or `np.memmap`), maintains an `O(k)` binary min-heap in C, releases the GIL during scans, and compiles with `-O3` (plus optional `-march=native` AVX2 nibble-LUT popcount via `CHEMISTRY_AGENTS_NATIVE=1`). If compilation fails or is skipped (`CHEMISTRY_AGENTS_NO_C_EXT=1`), `tanimoto.py` transparently falls back to a chunked NumPy byte-LUT implementation with a warning.
- **Offline agent retrieval (`tools/chemstore_tool.py`):** exposes `ChemStore.search` and `is_known` as `@traced_tool` calls with zero network dependency, replacing mandatory PubChem calls for local screening and DMTA novelty/SAR lookups.

---

## 2. Measured Hardware & Benchmarks

**Hardware:** Linux WSL2 (`6.6.87.2-microsoft-standard-WSL2`, x86_64), 12 CPU threads, 23 GiB RAM, Python 3.12.12, `gcc 13.3.0`, C extension compiled with AVX2 enabled (`has_avx2() == True`).

### Similarity Search (`k = 100`, 2048-bit Packed Morgan FP)

| Tier | Compounds | Store Size | Benchmark Scope | C/AVX2 p50 | C/AVX2 p95 | NumPy p50 | Speedup |
|---|---:|---:|---|---:|---:|---:|---:|
| **T0** | 10⁴ | 2.44 MB | End-to-end RDKit ingest + search | **0.133 ms** | 0.186 ms | 10.570 ms | **79.5×** |
| **T1** | 10⁶ | 256.0 MB | In-RAM packed-FP kernel | **12.007 ms** | 19.901 ms | 1,333.243 ms | **111.0×** |
| **T2** | 10⁷ | 2.38 GiB | Disk-backed `np.memmap` kernel (page-cache resident) | **144.586 ms** | 209.132 ms | 13,557.89 ms* | **93.8×** |
| **T3** | 10⁸ | 23.84 GiB | Disk-backed `np.memmap` kernel (exceeds 23 GiB RAM) | **32,488.5 ms** | 33,529.0 ms | *skipped* | — |
| **T4** | 10⁹⁺ | 238+ GiB | Sharded cloud/HPC (**unrun design only**) | — | — | — | — |

*\*T2 NumPy reference measured on 1 query (13.56 s) to keep benchmark runtime bounded. At T3 (23.84 GiB on a 23 GiB RAM WSL2 host, built in 42.98 s), the file spills out of OS page cache so scans transition cleanly from ~16.5 GB/s memory bandwidth (T2) to ~0.75 GB/s disk read bandwidth without OOM.*

### Ingestion, Substructure, and Embedding Search (T0 End-to-End & T1 10⁵ HNSW)

- **T0 RDKit ingestion + standardization (6 workers):** `5,252 mol/s` (`1.90 s` for 10,000 compounds); packed FP build `0.49 s`.
- **T0 `SubstructLibrary` (10,000 compounds, build `0.98 s`, disk `2.16 MB`):**

| Query Motif | SMARTS | Total Matches | Prescreen Survivors | Prescreen Selectivity | Query Latency |
|---|---|---:|---:|---:|---:|
| Sulfonamide | `[SX4](=O)(=O)[NX3]` | 730 | 730 | **7.30%** | 4.21 ms |
| Amide | `[CX3](=O)[NX3]` | 6,000 | 6,145 | **61.45%** | 31.74 ms |
| Pyridine | `c1ccncc1` | 1,543 | 7,177 | **71.77%** | 40.94 ms |

- **Embedding ANN (`hnswlib`, 64-dim cosine, `M=32`, `ef=200`):**
  - **T0 (10⁴ real molecules, Morgan random projection):** build `0.80 s`, p50 **0.115 ms** (p95 `0.177 ms`), **recall@100 = 1.0000**.
  - **T1 subset (10⁵ random Gaussian vectors, worst-case unclustered):** build `4.73 s`, p50 **0.482 ms** (p95 `0.707 ms`), **recall@100 = 0.9000**.

---

## 3. Tier T4 Sharding Design (10⁹⁺ Compounds — Unrun Design Only)

> [!NOTE]
> **Status: Designed and documented only — NOT executed locally.** Do not cite T4 numbers as measured results.

At `10⁹` compounds (e.g., Enamine REAL Space scale), packed 2048-bit fingerprints occupy **256 GB** (`238.4 GiB`), Parquet SMILES/InChIKey metadata occupies **~60–90 GB** compressed, and 384-dim `float16` ChemBERTa embeddings occupy **~768 GB** (plus ~1.1 TB HNSW graph overhead).

### Sharded Architecture
1. **Partitioning:** Partition compounds into **64 static shards** (~15.6M compounds / ~4.0 GB packed FP per shard) hashed by InChIKey connectivity block (first 14 chars) so deduplication is strictly shard-local.
2. **Storage:** Store immutable shard bundles (`fingerprints.bin`, `metadata.parquet`, `substruct.bin`, optional IVF-PQ vector index) in object storage (S3 / GCS) with SHA-256 manifests.
3. **Query Fan-Out & Merge:**
   - **Similarity:** Stateless worker pool (or 8 × `c7i.4xlarge` / `r7i.4xlarge` nodes with local NVMe cache holding 8 shards each, 32 GB RAM/node). Each node scans its 8 local shards in parallel across 8 cores using `_tanimoto.c` (based on our measured `132 ms / 10⁷` single-core T2 rate, ~15.6M/shard on 8 cores ≈ **200–300 ms per node**), then merges 64 local top-k heaps in `< 5 ms`.
   - **Substructure:** Sharded RDKit `SubstructLibrary` across nodes (each 15.6M shard fits in ~12–16 GB RAM).
   - **Embeddings:** Replace uncompressed HNSW with **IVF-PQ (e.g., 65k centroids, PQ32×8)** to compress 768 GB embeddings down to ~32–48 GB RAM across the cluster, followed by optional exact rescoring on top-1000 candidates.

### Indicative Cloud Cost Estimate (Unrun, AWS `us-east-1` on-demand order-of-magnitude)
- **One-time ingestion & fingerprinting (10⁹ SMILES):** at ~5,700 mol/s per 6-core worker (~1,000 mol/s/core), 10⁹ compounds requires ~280,000 vCPU-seconds ≈ 78 vCPU-hours → ~2 hours on 40 vCPUs (~$3–$6 on spot `c7i` compute).
- **Object storage (S3 Standard, ~400 GB FP + metadata + IVF-PQ):** ~$9–$10 / month.
- **Always-on low-latency query cluster (8 × `r7i.2xlarge`, 64 GB RAM each, 512 GB total):** ~$4,000 / month on-demand (~$1,600 / month reserved), OR **serverless/batch fan-out** for occasional DMTA queries (~$0.05–$0.20 per batch of 100 queries via ephemeral spot workers).
