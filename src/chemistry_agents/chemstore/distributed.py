"""Unified parallel chunk executor (ProcessPoolExecutor default + optional Dask backend)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable, List, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class ChunkExecutor:
    """Execute chunked embarrassingly-parallel work with identical single- and multi-process API.

    - ``workers == 1``: runs synchronously in-process (ideal for CI and debugging).
    - ``workers > 1`` and ``backend == "process"``: ``concurrent.futures.ProcessPoolExecutor``.
    - ``backend == "dask"``: optional Dask delayed/bag backend when ``dask`` is installed.
    """

    def __init__(self, workers: int = 1, backend: str = "process") -> None:
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        if backend not in {"process", "dask"}:
            raise ValueError(f"Unsupported backend {backend!r}; expected 'process' or 'dask'")
        self.workers = int(workers)
        self.backend = backend

    def map_chunks(self, fn: Callable[[T], R], chunks: Iterable[T]) -> List[R]:
        chunk_list = list(chunks)
        if not chunk_list:
            return []

        if self.workers == 1:
            return [fn(c) for c in chunk_list]

        if self.backend == "dask":
            try:
                import dask  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "dask is required for ChunkExecutor(backend='dask'). "
                    "Install with: pip install 'chemistry-agents[chemstore]'"
                ) from exc
            tasks = [dask.delayed(fn)(c) for c in chunk_list]
            return list(dask.compute(*tasks, scheduler="processes", num_workers=self.workers))

        with ProcessPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(fn, chunk_list))
