"""Packed 2048-bit Morgan fingerprint store with np.memmap support for T0–T3 scale."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .ingest import PYARROW_AVAILABLE, read_shard
from .standardize import standardize_smiles

if PYARROW_AVAILABLE:
    import pyarrow as pa
    import pyarrow.parquet as pq

FP_BITS = 2048
FP_BYTES = FP_BITS // 8  # 256 bytes per compound
FP_WORDS = FP_BITS // 64  # 32 uint64 words per compound


def smiles_to_packed_fp(smiles: str, *, radius: int = 2) -> Optional[np.ndarray]:
    """Compute a 2048-bit Morgan fingerprint packed into shape ``(32,)`` ``uint64``."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=FP_BITS)
    bits = gen.GetFingerprintAsNumPy(mol)
    packed_bytes = np.packbits(bits, bitorder="little")
    return np.frombuffer(packed_bytes.tobytes(), dtype=np.uint64).copy()


def batch_smiles_to_packed_fps(smiles_list: Sequence[str], *, radius: int = 2) -> Tuple[np.ndarray, List[int]]:
    """Compute packed ``(M, 32) uint64`` fingerprints for valid molecules + their input indices."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=FP_BITS)
    fps: List[np.ndarray] = []
    valid_indices: List[int] = []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        bits = gen.GetFingerprintAsNumPy(mol)
        packed = np.packbits(bits, bitorder="little").view(np.uint64)
        fps.append(packed.copy())
        valid_indices.append(idx)
    if not fps:
        return np.empty((0, FP_WORDS), dtype=np.uint64), []
    return np.vstack(fps), valid_indices


class PackedFPStore:
    """Fixed-width binary fingerprint store + Parquet/JSONL sidecar supporting ``np.memmap``.

    Layout on disk::

        <store_dir>/
          fingerprints.bin   # raw little-endian uint64 array of shape (N, 32) = 256*N bytes
          metadata.parquet   # row_id -> compound_id, smiles, inchikey (or metadata.jsonl)
          store_meta.json    # n_rows, fp_bits, radius, metadata_file
    """

    def __init__(
        self,
        store_dir: Path | str,
        fps: np.ndarray,
        metadata: Optional[List[Dict[str, str]]] = None,
        *,
        radius: int = 2,
        meta_path: Optional[Path] = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.fps = fps
        self.radius = int(radius)
        self._metadata: Optional[List[Dict[str, str]]] = metadata
        self._meta_path = meta_path
        self._pq_table: Any = None

    @property
    def n_rows(self) -> int:
        return int(self.fps.shape[0])

    def get_metadata(self, row_id: int) -> Dict[str, str]:
        if self._metadata is not None:
            return self._metadata[row_id]
        if self._pq_table is not None:
            return {
                "compound_id": str(self._pq_table["compound_id"][row_id].as_py()),
                "smiles": str(self._pq_table["smiles"][row_id].as_py()),
                "inchikey": str(self._pq_table["inchikey"][row_id].as_py()),
            }
        return {"compound_id": f"ROW_{row_id}", "smiles": "", "inchikey": ""}

    def all_smiles(self) -> List[str]:
        if self._metadata is not None:
            return [r["smiles"] for r in self._metadata]
        if self._pq_table is not None:
            return [str(s) for s in self._pq_table["smiles"].to_pylist()]
        return []

    def close(self) -> None:
        if isinstance(self.fps, np.memmap) and getattr(self.fps, "_mmap", None) is not None:
            self.fps._mmap.close()

    @classmethod
    def build_from_smiles(
        cls,
        smiles_list: Sequence[str],
        out_dir: Path | str,
        *,
        compound_ids: Optional[Sequence[str]] = None,
        radius: int = 2,
        standardize: bool = True,
    ) -> "PackedFPStore":
        """Build a packed fingerprint store on disk from an in-memory SMILES sequence."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        rows: List[Dict[str, str]] = []
        clean_smiles: List[str] = []
        for idx, raw_smi in enumerate(smiles_list):
            cid = str(compound_ids[idx]) if compound_ids is not None else f"MOL_{idx:08d}"
            if standardize:
                rec = standardize_smiles(raw_smi)
                if rec is None:
                    continue
                clean_smiles.append(rec.smiles)
                rows.append({"compound_id": cid, "smiles": rec.smiles, "inchikey": rec.inchikey})
            else:
                mol = Chem.MolFromSmiles(raw_smi)
                if mol is None:
                    continue
                clean_smiles.append(raw_smi)
                rows.append({"compound_id": cid, "smiles": raw_smi, "inchikey": Chem.MolToInchiKey(mol)})

        fps, valid_idx = batch_smiles_to_packed_fps(clean_smiles, radius=radius)
        valid_rows = [rows[i] for i in valid_idx]

        fp_path = out_path / "fingerprints.bin"
        fps.astype(np.uint64, copy=False).tofile(fp_path)

        meta_file = "metadata.parquet" if PYARROW_AVAILABLE else "metadata.jsonl"
        meta_path = out_path / meta_file
        if PYARROW_AVAILABLE:
            table = pa.Table.from_pylist(
                valid_rows,
                schema=pa.schema(
                    [
                        ("compound_id", pa.string()),
                        ("smiles", pa.string()),
                        ("inchikey", pa.string()),
                    ]
                ),
            )
            pq.write_table(table, meta_path, compression="snappy")
        else:
            with open(meta_path, "w", encoding="utf-8") as fh:
                for r in valid_rows:
                    fh.write(json.dumps(r) + "\n")

        with open(out_path / "store_meta.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "n_rows": len(valid_rows),
                    "fp_bits": FP_BITS,
                    "fp_bytes": FP_BYTES,
                    "fp_words": FP_WORDS,
                    "radius": radius,
                    "metadata_file": meta_file,
                },
                fh,
                indent=2,
                sort_keys=True,
            )

        return cls.open(out_path, mmap=True)

    @classmethod
    def build_from_shards(
        cls,
        shards_dir: Path | str,
        out_dir: Path | str,
        *,
        radius: int = 2,
    ) -> "PackedFPStore":
        """Stream-build a packed FP store from standardized Parquet/JSONL shards into disk."""
        sdir = Path(shards_dir)
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        shard_files = sorted(list(sdir.glob("shard_*.parquet")) + list(sdir.glob("shard_*.jsonl")))
        if not shard_files:
            raise FileNotFoundError(f"No shard_*.parquet or shard_*.jsonl found in {sdir}")

        fp_path = out_path / "fingerprints.bin"
        meta_file = "metadata.parquet" if PYARROW_AVAILABLE else "metadata.jsonl"
        meta_path = out_path / meta_file

        total_rows = 0
        pq_writer = None
        jsonl_fh = None
        schema = (
            pa.schema([("compound_id", pa.string()), ("smiles", pa.string()), ("inchikey", pa.string())])
            if PYARROW_AVAILABLE
            else None
        )

        try:
            with open(fp_path, "wb") as fp_fh:
                if PYARROW_AVAILABLE:
                    pq_writer = pq.ParquetWriter(meta_path, schema, compression="snappy")
                else:
                    jsonl_fh = open(meta_path, "w", encoding="utf-8")

                for sf in shard_files:
                    rows = read_shard(sf)
                    if not rows:
                        continue
                    smiles_chunk = [r["smiles"] for r in rows]
                    fps, valid_idx = batch_smiles_to_packed_fps(smiles_chunk, radius=radius)
                    if len(valid_idx) == 0:
                        continue
                    fp_fh.write(fps.astype(np.uint64, copy=False).tobytes())
                    valid_rows = [rows[i] for i in valid_idx]
                    total_rows += len(valid_rows)

                    if pq_writer is not None:
                        pq_writer.write_table(pa.Table.from_pylist(valid_rows, schema=schema))
                    elif jsonl_fh is not None:
                        for r in valid_rows:
                            jsonl_fh.write(json.dumps(r) + "\n")
        finally:
            if pq_writer is not None:
                pq_writer.close()
            if jsonl_fh is not None:
                jsonl_fh.close()

        with open(out_path / "store_meta.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "n_rows": total_rows,
                    "fp_bits": FP_BITS,
                    "fp_bytes": FP_BYTES,
                    "fp_words": FP_WORDS,
                    "radius": radius,
                    "metadata_file": meta_file,
                },
                fh,
                indent=2,
                sort_keys=True,
            )

        return cls.open(out_path, mmap=True)

    @classmethod
    def open(cls, store_dir: Path | str, *, mmap: bool = True, load_metadata: bool = True) -> "PackedFPStore":
        """Open an existing packed fingerprint store (memmapped by default for low RAM)."""
        sdir = Path(store_dir)
        with open(sdir / "store_meta.json", "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        n_rows = int(meta["n_rows"])
        radius = int(meta.get("radius", 2))
        fp_path = sdir / "fingerprints.bin"

        if n_rows == 0:
            fps = np.empty((0, FP_WORDS), dtype=np.uint64)
        elif mmap:
            fps = np.memmap(fp_path, dtype=np.uint64, mode="r", shape=(n_rows, FP_WORDS))
        else:
            fps = np.fromfile(fp_path, dtype=np.uint64).reshape(n_rows, FP_WORDS)

        meta_file = meta.get("metadata_file")
        meta_path = sdir / meta_file if meta_file else None
        store = cls(sdir, fps, metadata=None, radius=radius, meta_path=meta_path)

        if load_metadata and meta_path is not None and meta_path.exists():
            if meta_path.suffix == ".parquet" and PYARROW_AVAILABLE:
                store._pq_table = pq.read_table(meta_path)
            elif meta_path.suffix == ".jsonl":
                store._metadata = read_shard(meta_path)
        return store
