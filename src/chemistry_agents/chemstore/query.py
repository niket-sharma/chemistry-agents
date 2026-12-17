"""Unified offline chemical search interface: similarity, substructure, and embedding search."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..design.base import DesignConstraints
from ..design.filters import check_pains, check_property_window
from .fpstore import PackedFPStore, smiles_to_packed_fp
from .standardize import standardize_smiles
from .substructure import SubstructureIndex
from .tanimoto import topk as tanimoto_topk
from .vectorstore import HNSWVectorStore

VALID_SEARCH_MODES = frozenset({"similarity", "substructure", "embedding"})


@dataclass
class SearchHit:
    """Single ranked hit returned by ``ChemStore.search`` with provenance."""

    row_id: int
    compound_id: str
    smiles: str
    inchikey: str
    score: float
    mode: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SearchResult:
    """Structured search result with latency and diagnostics."""

    query: str
    mode: str
    hits: List[SearchHit]
    latency_ms: float
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "n_hits": len(self.hits),
            "latency_ms": round(self.latency_ms, 4),
            "extra": dict(self.extra),
            "hits": [h.to_dict() for h in self.hits],
        }


class ChemStore:
    """Unified chemical store combining packed FP similarity, RDKit substructure, and HNSW embeddings."""

    def __init__(
        self,
        fp_store: PackedFPStore,
        *,
        substruct_index: Optional[SubstructureIndex] = None,
        vector_store: Optional[HNSWVectorStore] = None,
        embedder: Optional[Callable[[str], np.ndarray]] = None,
    ) -> None:
        self.fp_store = fp_store
        self.substruct_index = substruct_index
        self.vector_store = vector_store
        self.embedder = embedder

    @property
    def n_compounds(self) -> int:
        return self.fp_store.n_rows

    def _passes_filters(self, smiles: str, filters: Optional[Dict[str, Any]]) -> bool:
        if not filters:
            return True
        if filters.get("exclude_pains") and check_pains(smiles):
            return False
        if any(k in filters for k in ("mw_range", "logp_range", "tpsa_range", "hbd_max", "hba_max", "rotbonds_max")):
            dc = DesignConstraints(
                mw_range=tuple(filters.get("mw_range", (0.0, 10_000.0))),  # type: ignore[arg-type]
                logp_range=tuple(filters.get("logp_range", (-50.0, 50.0))),  # type: ignore[arg-type]
                tpsa_range=tuple(filters.get("tpsa_range", (0.0, 10_000.0))),  # type: ignore[arg-type]
                hbd_max=int(filters.get("hbd_max", 100)),
                hba_max=int(filters.get("hba_max", 100)),
                rotbonds_max=int(filters.get("rotbonds_max", 100)),
                exclude_pains=False,
            )
            if check_property_window(smiles, dc):
                return False
        return True

    def search(
        self,
        query: str,
        *,
        mode: str = "similarity",
        k: int = 10,
        threshold: float = 0.0,
        filters: Optional[Dict[str, Any]] = None,
        query_embedding: Optional[np.ndarray] = None,
        backend: str = "auto",
    ) -> SearchResult:
        """Execute a unified similarity, substructure, or embedding search."""
        if mode not in VALID_SEARCH_MODES:
            raise ValueError(f"Unsupported search mode {mode!r}; expected one of {sorted(VALID_SEARCH_MODES)}")

        t0 = time.perf_counter()
        extra: Dict[str, Any] = {}
        fetch_k = k * 4 if filters else k
        hits: List[SearchHit] = []

        if mode == "similarity":
            std = standardize_smiles(query)
            q_smi = std.smiles if std is not None else query
            q_fp = smiles_to_packed_fp(q_smi, radius=self.fp_store.radius)
            if q_fp is None:
                raise ValueError(f"Invalid query SMILES for similarity search: {query!r}")
            idxs, scores = tanimoto_topk(q_fp, self.fp_store.fps, k=fetch_k, threshold=threshold, backend=backend)
            for row_id, sc in zip(idxs, scores):
                meta = self.fp_store.get_metadata(row_id)
                if not self._passes_filters(meta["smiles"], filters):
                    continue
                hits.append(
                    SearchHit(
                        row_id=row_id,
                        compound_id=meta["compound_id"],
                        smiles=meta["smiles"],
                        inchikey=meta["inchikey"],
                        score=float(sc),
                        mode=mode,
                    )
                )
                if len(hits) >= k:
                    break

        elif mode == "substructure":
            if self.substruct_index is None:
                raise RuntimeError("SubstructureIndex is not loaded on this ChemStore.")
            sub_res = self.substruct_index.search(query, max_results=fetch_k)
            extra = {
                "n_matches_total": sub_res.n_matches_total,
                "n_prescreen_survivors": sub_res.n_prescreen_survivors,
                "prescreen_selectivity": sub_res.prescreen_selectivity,
            }
            for row_id in sub_res.matches:
                meta = self.fp_store.get_metadata(row_id)
                if not self._passes_filters(meta["smiles"], filters):
                    continue
                hits.append(
                    SearchHit(
                        row_id=row_id,
                        compound_id=meta["compound_id"],
                        smiles=meta["smiles"],
                        inchikey=meta["inchikey"],
                        score=1.0,
                        mode=mode,
                    )
                )
                if len(hits) >= k:
                    break

        elif mode == "embedding":
            if self.vector_store is None:
                raise RuntimeError("HNSWVectorStore is not loaded on this ChemStore.")
            if query_embedding is not None:
                q_vec = query_embedding
            elif self.embedder is not None:
                q_vec = self.embedder(query)
            else:
                raise ValueError("embedding search requires either query_embedding or an embedder configured.")
            idxs, scores = self.vector_store.search(q_vec, k=fetch_k)
            for row_id, sc in zip(idxs, scores):
                if sc < threshold:
                    continue
                meta = self.fp_store.get_metadata(row_id)
                if not self._passes_filters(meta["smiles"], filters):
                    continue
                hits.append(
                    SearchHit(
                        row_id=row_id,
                        compound_id=meta["compound_id"],
                        smiles=meta["smiles"],
                        inchikey=meta["inchikey"],
                        score=float(sc),
                        mode=mode,
                    )
                )
                if len(hits) >= k:
                    break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResult(query=query, mode=mode, hits=hits, latency_ms=latency_ms, extra=extra)

    def is_known(self, smiles: str, *, threshold: float = 0.999) -> bool:
        """Return True if ``smiles`` (or near-identical compound >= threshold) is in the store."""
        res = self.search(smiles, mode="similarity", k=1, threshold=threshold)
        return len(res.hits) > 0

    def nearest_neighbors(self, smiles: str, *, k: int = 5, threshold: float = 0.3) -> List[SearchHit]:
        """Return top-k nearest neighbors for SAR context."""
        return self.search(smiles, mode="similarity", k=k, threshold=threshold).hits

    @classmethod
    def from_smiles(
        cls,
        smiles_list: Sequence[str],
        out_dir: Path | str,
        *,
        compound_ids: Optional[Sequence[str]] = None,
        build_substructure: bool = True,
        embeddings: Optional[np.ndarray] = None,
        embedder: Optional[Callable[[str], np.ndarray]] = None,
    ) -> "ChemStore":
        """Build a complete ChemStore directory from SMILES."""
        out_path = Path(out_dir)
        fp_store = PackedFPStore.build_from_smiles(smiles_list, out_path, compound_ids=compound_ids)
        sub_idx: Optional[SubstructureIndex] = None
        if build_substructure:
            sub_idx = SubstructureIndex.build_from_smiles(fp_store.all_smiles())
            sub_idx.save(out_path / "substruct.bin")
        vec_store: Optional[HNSWVectorStore] = None
        if embeddings is not None:
            vec_store = HNSWVectorStore.build(embeddings)
            vec_store.save(out_path / "vector")
        return cls(fp_store, substruct_index=sub_idx, vector_store=vec_store, embedder=embedder)

    @classmethod
    def open(
        cls,
        index_dir: Path | str,
        *,
        mmap: bool = True,
        embedder: Optional[Callable[[str], np.ndarray]] = None,
    ) -> "ChemStore":
        """Open an existing ChemStore directory on disk."""
        idir = Path(index_dir)
        fp_store = PackedFPStore.open(idir, mmap=mmap)
        sub_path = idir / "substruct.bin"
        sub_idx = SubstructureIndex.load(sub_path) if sub_path.exists() else None
        vec_dir = idir / "vector"
        vec_store = HNSWVectorStore.load(vec_dir) if (vec_dir / "vector_meta.json").exists() else None
        return cls(fp_store, substruct_index=sub_idx, vector_store=vec_store, embedder=embedder)
