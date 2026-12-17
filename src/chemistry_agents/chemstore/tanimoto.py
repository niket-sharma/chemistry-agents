"""Tanimoto similarity over packed 2048-bit fingerprints (C extension + NumPy fallback)."""

from __future__ import annotations

from typing import List, Tuple
import warnings

import numpy as np

from .fpstore import FP_WORDS

try:
    from . import _tanimoto as _c_tanimoto  # type: ignore[attr-defined]

    C_EXTENSION_AVAILABLE = True
except ImportError:
    _c_tanimoto = None
    C_EXTENSION_AVAILABLE = False

_FALLBACK_WARNED = False

# 256-entry byte popcount lookup table for portable NumPy fallback
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def has_avx2() -> bool:
    """Return True if the compiled C extension has the AVX2 popcount path enabled."""
    if not C_EXTENSION_AVAILABLE or _c_tanimoto is None:
        return False
    return bool(_c_tanimoto.has_avx2())


def _warn_fallback_once() -> None:
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED:
        _FALLBACK_WARNED = True
        warnings.warn(
            "chemstore._tanimoto C extension not compiled; using portable NumPy fallback. "
            "Build locally with `pip install --no-deps --no-build-isolation -e .` for C speedup.",
            UserWarning,
            stacklevel=3,
        )


def _as_packed_query(query_fp: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(query_fp, dtype=np.uint64).reshape(-1)
    if arr.shape != (FP_WORDS,):
        raise ValueError(f"Expected query_fp shape ({FP_WORDS},) uint64, got {arr.shape}")
    return arr


def _as_packed_store(store_fps: np.ndarray) -> np.ndarray:
    if store_fps.ndim != 2 or store_fps.shape[1] != FP_WORDS or store_fps.dtype != np.uint64:
        raise ValueError(f"Expected store_fps shape (N, {FP_WORDS}) uint64, got {store_fps.shape} {store_fps.dtype}")
    # Preserve memmap without copying if already C-contiguous
    return store_fps if store_fps.flags["C_CONTIGUOUS"] else np.ascontiguousarray(store_fps, dtype=np.uint64)


def _numpy_batch_tanimoto(query_fp: np.ndarray, store_fps: np.ndarray) -> np.ndarray:
    """Exact vectorized NumPy Tanimoto using byte-popcount LUT."""
    n_rows = store_fps.shape[0]
    if n_rows == 0:
        return np.empty((0,), dtype=np.float64)

    q_bytes = query_fp.view(np.uint8)
    s_bytes = store_fps.view(np.uint8).reshape(n_rows, -1)

    q_pop = int(_POPCOUNT_LUT[q_bytes].sum())
    inter = _POPCOUNT_LUT[np.bitwise_and(s_bytes, q_bytes)].sum(axis=1, dtype=np.uint32)
    s_pop = _POPCOUNT_LUT[s_bytes].sum(axis=1, dtype=np.uint32)
    union = q_pop + s_pop - inter

    scores = np.zeros(n_rows, dtype=np.float64)
    nonzero = union > 0
    scores[nonzero] = inter[nonzero] / union[nonzero]
    return scores


def batch_tanimoto(
    query_fp: np.ndarray,
    store_fps: np.ndarray,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """Compute exact Tanimoto similarity between ``query_fp`` and every row of ``store_fps``."""
    q = _as_packed_query(query_fp)
    s = _as_packed_store(store_fps)
    n_rows = s.shape[0]
    if n_rows == 0:
        return np.empty((0,), dtype=np.float64)

    use_c = backend == "c" or (backend == "auto" and C_EXTENSION_AVAILABLE)
    if use_c:
        if not C_EXTENSION_AVAILABLE or _c_tanimoto is None:
            raise RuntimeError("C Tanimoto extension requested (backend='c') but not compiled.")
        return np.asarray(_c_tanimoto.similarity_batch(memoryview(q), memoryview(s), n_rows), dtype=np.float64)

    if backend == "auto":
        _warn_fallback_once()
    elif backend != "numpy":
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'c', or 'numpy'")
    return _numpy_batch_tanimoto(q, s)


def topk(
    query_fp: np.ndarray,
    store_fps: np.ndarray,
    k: int = 10,
    threshold: float = 0.0,
    *,
    backend: str = "auto",
    chunk_rows: int = 200_000,
) -> Tuple[List[int], List[float]]:
    """Return ``(indices, scores)`` of the top-``k`` rows with Tanimoto >= ``threshold``.

    Uses the zero-copy C extension when available, falling back to a memory-bounded
    chunked NumPy scan (safe for ``np.memmap`` stores).
    """
    q = _as_packed_query(query_fp)
    s = _as_packed_store(store_fps)
    n_rows = s.shape[0]
    if n_rows == 0 or k <= 0:
        return [], []

    use_c = backend == "c" or (backend == "auto" and C_EXTENSION_AVAILABLE)
    if use_c:
        if not C_EXTENSION_AVAILABLE or _c_tanimoto is None:
            raise RuntimeError("C Tanimoto extension requested (backend='c') but not compiled.")
        idxs, scores = _c_tanimoto.topk(memoryview(q), memoryview(s), n_rows, int(k), float(threshold))
        return [int(i) for i in idxs], [float(v) for v in scores]

    if backend == "auto":
        _warn_fallback_once()
    elif backend != "numpy":
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'c', or 'numpy'")

    # Chunked NumPy scan keeps peak RAM small even on multi-GB np.memmap stores
    best_indices: List[int] = []
    best_scores: List[float] = []
    for start in range(0, n_rows, chunk_rows):
        end = min(n_rows, start + chunk_rows)
        chunk_scores = _numpy_batch_tanimoto(q, s[start:end])
        mask = chunk_scores >= threshold
        if not np.any(mask):
            continue
        local_idx = np.nonzero(mask)[0]
        local_scores = chunk_scores[local_idx]
        if len(local_idx) > k:
            part = np.argpartition(local_scores, -k)[-k:]
            local_idx = local_idx[part]
            local_scores = local_scores[part]
        best_indices.extend((start + local_idx).tolist())
        best_scores.extend(local_scores.tolist())

    if not best_indices:
        return [], []

    paired = sorted(zip(best_indices, best_scores), key=lambda p: (-p[1], p[0]))[:k]
    return [int(i) for i, _ in paired], [float(v) for _, v in paired]
