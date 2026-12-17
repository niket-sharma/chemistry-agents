"""Approximate nearest-neighbor vector search over molecular embeddings using hnswlib."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple
import warnings

import numpy as np

from .fpstore import batch_smiles_to_packed_fps

try:
    import hnswlib

    HNSWLIB_AVAILABLE = True
except ImportError:
    hnswlib = None  # type: ignore[assignment]
    HNSWLIB_AVAILABLE = False


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def brute_force_cosine_topk(
    query_vec: np.ndarray,
    embeddings: np.ndarray,
    k: int = 10,
) -> Tuple[List[int], List[float]]:
    """Exact brute-force cosine similarity top-k (ground truth for recall@k evaluation)."""
    if len(embeddings) == 0 or k <= 0:
        return [], []
    q = _l2_normalize(query_vec)
    e = _l2_normalize(embeddings)
    sims = e @ q
    k_eff = min(int(k), len(sims))
    if k_eff < len(sims):
        part = np.argpartition(sims, -k_eff)[-k_eff:]
        order = part[np.argsort(sims[part])[::-1]]
    else:
        order = np.argsort(sims)[::-1]
    return [int(i) for i in order], [float(sims[i]) for i in order]


def embed_smiles_random_projection(
    smiles_list: Sequence[str],
    *,
    dim: int = 64,
    seed: int = 0,
) -> np.ndarray:
    """Fast deterministic offline embedding via Johnson-Lindenstrauss projection of Morgan FPs.

    Used for offline CI tests and fast local benchmarks when ChemBERTa weights are not loaded.
    """
    packed, valid_idx = batch_smiles_to_packed_fps(smiles_list)
    out = np.zeros((len(smiles_list), dim), dtype=np.float32)
    if len(valid_idx) == 0:
        return out
    bits = np.unpackbits(
        packed.view(np.uint8).reshape(len(valid_idx), -1),
        axis=1,
        bitorder="little",
    ).astype(np.float32)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((bits.shape[1], dim), dtype=np.float32) / np.sqrt(dim)
    emb = _l2_normalize(bits @ proj)
    for pos, orig_idx in enumerate(valid_idx):
        out[orig_idx] = emb[pos]
    return out


def embed_smiles_chemberta(smiles_list: Sequence[str], chemberta_agent: Optional[Any] = None) -> np.ndarray:
    """Compute ChemBERTa embeddings using the existing ``ChemBERTaAgent``."""
    if chemberta_agent is None:
        from ..agents.chemberta_agent import ChemBERTaAgent

        chemberta_agent = ChemBERTaAgent()
        chemberta_agent.load_model()
    vecs = [np.asarray(chemberta_agent.get_molecular_embedding(s), dtype=np.float32) for s in smiles_list]
    if not vecs:
        return np.empty((0, 384), dtype=np.float32)
    return _l2_normalize(np.vstack(vecs))


class HNSWVectorStore:
    """HNSW approximate nearest-neighbor store with exact NumPy fallback if hnswlib is absent."""

    def __init__(
        self,
        dim: int,
        *,
        index: Optional[Any] = None,
        fallback_embeddings: Optional[np.ndarray] = None,
        ef_search: int = 128,
    ) -> None:
        self.dim = int(dim)
        self._index = index
        self._fallback_embeddings = fallback_embeddings
        self.ef_search = int(ef_search)

    @property
    def n_rows(self) -> int:
        if self._index is not None:
            return int(self._index.get_current_count())
        if self._fallback_embeddings is not None:
            return int(self._fallback_embeddings.shape[0])
        return 0

    @classmethod
    def build(
        cls,
        embeddings: np.ndarray,
        *,
        M: int = 32,
        ef_construction: int = 200,
        ef_search: int = 200,
        seed: int = 0,
        num_threads: int = 1,
    ) -> "HNSWVectorStore":
        arr = _l2_normalize(np.asarray(embeddings, dtype=np.float32))
        n_rows, dim = arr.shape
        if not HNSWLIB_AVAILABLE or hnswlib is None:
            warnings.warn(
                "hnswlib not installed; HNSWVectorStore using exact NumPy brute-force fallback.",
                UserWarning,
                stacklevel=2,
            )
            return cls(dim, index=None, fallback_embeddings=arr, ef_search=ef_search)

        idx = hnswlib.Index(space="cosine", dim=dim)
        idx.init_index(max_elements=max(1, n_rows), ef_construction=ef_construction, M=M, random_seed=seed)
        idx.set_num_threads(int(num_threads))
        if n_rows > 0:
            idx.add_items(arr, np.arange(n_rows, dtype=np.int64))
        idx.set_ef(max(ef_search, 64))
        return cls(dim, index=idx, fallback_embeddings=None, ef_search=ef_search)

    def search(self, query_vec: np.ndarray, k: int = 10) -> Tuple[List[int], List[float]]:
        """Return ``(row_indices, cosine_similarities)`` sorted descending."""
        if self.n_rows == 0 or k <= 0:
            return [], []
        k_eff = min(int(k), self.n_rows)
        q = _l2_normalize(np.asarray(query_vec, dtype=np.float32))

        if self._index is not None:
            self._index.set_ef(max(self.ef_search, k_eff * 2))
            labels, distances = self._index.knn_query(q.reshape(1, -1), k=k_eff)
            idxs = [int(i) for i in labels[0]]
            # hnswlib cosine distance = 1 - cosine_similarity
            sims = [float(1.0 - d) for d in distances[0]]
            return idxs, sims

        assert self._fallback_embeddings is not None
        return brute_force_cosine_topk(q, self._fallback_embeddings, k=k_eff)

    def save(self, out_dir: Path | str) -> Path:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        meta = {
            "dim": self.dim,
            "n_rows": self.n_rows,
            "ef_search": self.ef_search,
            "backend": "hnswlib" if self._index is not None else "numpy",
        }
        if self._index is not None:
            self._index.save_index(str(out_path / "hnsw.bin"))
        elif self._fallback_embeddings is not None:
            np.save(out_path / "embeddings.npy", self._fallback_embeddings)
        with open(out_path / "vector_meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
        return out_path

    @classmethod
    def load(cls, out_dir: Path | str) -> "HNSWVectorStore":
        in_path = Path(out_dir)
        with open(in_path / "vector_meta.json", "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        dim = int(meta["dim"])
        ef_search = int(meta.get("ef_search", 128))
        if meta.get("backend") == "hnswlib" and (in_path / "hnsw.bin").exists():
            if not HNSWLIB_AVAILABLE or hnswlib is None:
                raise ImportError(
                    "hnswlib is required to load hnsw.bin. Install with: pip install 'chemistry-agents[chemstore]'"
                )
            idx = hnswlib.Index(space="cosine", dim=dim)
            idx.load_index(str(in_path / "hnsw.bin"), max_elements=max(1, int(meta["n_rows"])))
            idx.set_ef(ef_search)
            return cls(dim, index=idx, ef_search=ef_search)
        arr = np.load(in_path / "embeddings.npy")
        return cls(dim, fallback_embeddings=arr, ef_search=ef_search)


def measure_recall_at_k(
    store: HNSWVectorStore,
    embeddings: np.ndarray,
    query_indices: Sequence[int],
    k: int = 100,
) -> float:
    """Measure mean recall@k of ``store`` against exact brute-force cosine search."""
    if len(query_indices) == 0:
        return 1.0
    recalls: List[float] = []
    for qi in query_indices:
        q = embeddings[qi]
        bf_idx, _ = brute_force_cosine_topk(q, embeddings, k=k)
        ann_idx, _ = store.search(q, k=k)
        recalls.append(len(set(bf_idx) & set(ann_idx)) / max(1, len(bf_idx)))
    return float(np.mean(recalls))
