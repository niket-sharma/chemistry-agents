"""Streaming, resumable, parallel chemical ingestion to Parquet shards."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from rdkit import Chem

from .distributed import ChunkExecutor
from .standardize import standardize_smiles

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    PYARROW_AVAILABLE = True
except ImportError:
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]
    PYARROW_AVAILABLE = False


@dataclass
class IngestReport:
    """Summary of a completed (or resumed) ingestion run."""

    input_path: str
    out_dir: str
    source_name: str
    licence: str
    access_date: str
    n_input: int
    n_valid: int
    n_invalid: int
    n_shards: int
    wall_s: float
    throughput_mol_s: float
    sha256: str
    shard_paths: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _standardize_chunk_worker(
    args: Tuple[List[Tuple[str, str]], bool],
) -> Tuple[List[Dict[str, str]], int]:
    """Top-level picklable worker standardizing a chunk of (compound_id, raw_smiles)."""
    rows, canonical_tautomer = args
    out: List[Dict[str, str]] = []
    n_invalid = 0
    for cid, raw_smi in rows:
        rec = standardize_smiles(raw_smi, canonical_tautomer=canonical_tautomer)
        if rec is None:
            n_invalid += 1
            continue
        out.append(
            {
                "compound_id": cid,
                "smiles": rec.smiles,
                "inchikey": rec.inchikey,
            }
        )
    return out, n_invalid


def iter_raw_molecules(
    input_path: Path | str,
    *,
    chunk_size: int = 10_000,
    max_molecules: Optional[int] = None,
) -> Iterator[List[Tuple[str, str]]]:
    """Stream ``(compound_id, raw_smiles)`` chunks from SMILES/CSV/TSV/SDF without loading into RAM."""
    path = Path(input_path)
    suffix = path.suffix.lower()
    buf: List[Tuple[str, str]] = []
    total = 0

    if suffix == ".sdf":
        suppl = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
        for idx, mol in enumerate(suppl):
            if mol is None:
                continue
            cid = mol.GetProp("_Name") if mol.HasProp("_Name") and mol.GetProp("_Name") else f"SDF_{idx:08d}"
            try:
                smi = Chem.MolToSmiles(mol)
            except Exception:
                continue
            buf.append((cid, smi))
            total += 1
            if len(buf) >= chunk_size:
                yield buf
                buf = []
            if max_molecules is not None and total >= max_molecules:
                break
    else:
        with open(path, "r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if idx == 0 and stripped.lower().startswith(("smiles", "canonical_smiles")):
                    continue
                if "\t" in stripped:
                    parts = stripped.split("\t")
                elif "," in stripped:
                    parts = stripped.split(",")
                else:
                    parts = stripped.split()
                smi = parts[0].strip()
                cid = parts[1].strip() if len(parts) > 1 and parts[1].strip() else f"MOL_{total:08d}"
                buf.append((cid, smi))
                total += 1
                if len(buf) >= chunk_size:
                    yield buf
                    buf = []
                if max_molecules is not None and total >= max_molecules:
                    break

    if buf:
        yield buf


def _write_shard(rows: Sequence[Dict[str, str]], shard_path: Path) -> None:
    if PYARROW_AVAILABLE:
        table = pa.Table.from_pylist(
            list(rows),
            schema=pa.schema(
                [
                    ("compound_id", pa.string()),
                    ("smiles", pa.string()),
                    ("inchikey", pa.string()),
                ]
            ),
        )
        pq.write_table(table, shard_path, compression="snappy")
    else:
        with open(shard_path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")


def read_shard(shard_path: Path | str) -> List[Dict[str, str]]:
    """Read a Parquet (or JSONL fallback) shard written by ``ingest_to_shards``."""
    p = Path(shard_path)
    if p.suffix == ".parquet":
        if not PYARROW_AVAILABLE:
            raise ImportError(
                "pyarrow is required to read parquet shards. Install with: pip install 'chemistry-agents[chemstore]'"
            )
        return pq.read_table(p).to_pylist()
    with open(p, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def ingest_to_shards(
    input_path: Path | str,
    out_dir: Path | str,
    *,
    chunk_size: int = 10_000,
    workers: int = 1,
    backend: str = "process",
    canonical_tautomer: bool = False,
    resume: bool = True,
    max_molecules: Optional[int] = None,
    source_name: str = "local",
    licence: str = "unknown",
) -> IngestReport:
    """Ingest, standardize, and write resumable Parquet shards with SHA-256 checksum."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ext = ".parquet" if PYARROW_AVAILABLE else ".jsonl"

    t0 = time.perf_counter()
    executor = ChunkExecutor(workers=workers, backend=backend)

    # Batch chunks into waves matching workers so memory stays bounded
    wave_size = max(1, workers * 2)
    shard_idx = 0
    n_input = 0
    n_valid = 0
    n_invalid = 0
    shard_paths: List[str] = []
    hasher = hashlib.sha256()

    wave: List[Tuple[int, List[Tuple[str, str]]]] = []

    def _flush_wave(items: List[Tuple[int, List[Tuple[str, str]]]]) -> None:
        nonlocal n_valid, n_invalid
        to_run: List[Tuple[int, List[Tuple[str, str]]]] = []
        for idx_s, raw_rows in items:
            sp = out_path / f"shard_{idx_s:05d}{ext}"
            if resume and sp.exists():
                existing = read_shard(sp)
                n_valid += len(existing)
                for r in existing:
                    hasher.update((r["smiles"] + "\n").encode("utf-8"))
                shard_paths.append(str(sp))
            else:
                to_run.append((idx_s, raw_rows))

        if not to_run:
            return
        results = executor.map_chunks(
            _standardize_chunk_worker,
            [(rows, canonical_tautomer) for _, rows in to_run],
        )
        for (idx_s, _), (std_rows, inv_cnt) in zip(to_run, results):
            sp = out_path / f"shard_{idx_s:05d}{ext}"
            _write_shard(std_rows, sp)
            n_valid += len(std_rows)
            n_invalid += inv_cnt
            for r in std_rows:
                hasher.update((r["smiles"] + "\n").encode("utf-8"))
            shard_paths.append(str(sp))

    for chunk in iter_raw_molecules(input_path, chunk_size=chunk_size, max_molecules=max_molecules):
        n_input += len(chunk)
        wave.append((shard_idx, chunk))
        shard_idx += 1
        if len(wave) >= wave_size:
            _flush_wave(wave)
            wave = []

    if wave:
        _flush_wave(wave)

    wall_s = max(1e-6, time.perf_counter() - t0)
    report = IngestReport(
        input_path=str(input_path),
        out_dir=str(out_path),
        source_name=source_name,
        licence=licence,
        access_date=datetime.now(timezone.utc).date().isoformat(),
        n_input=n_input,
        n_valid=n_valid,
        n_invalid=n_invalid,
        n_shards=len(shard_paths),
        wall_s=round(wall_s, 4),
        throughput_mol_s=round(n_input / wall_s, 2),
        sha256=hasher.hexdigest(),
        shard_paths=sorted(shard_paths),
    )

    with open(out_path / "ingest_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2, sort_keys=True)
    return report
