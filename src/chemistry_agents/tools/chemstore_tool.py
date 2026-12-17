"""Offline, trajectory-traced ChemStore search tool for agent workflows (v2 Phase 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..chemstore.query import ChemStore, SearchResult
from ..telemetry.instrument import traced_tool


class ChemStoreTool:
    """Local, offline-capable chemical search tool exposing ``ChemStore.search`` to agents."""

    TOOL_METADATA: Dict[str, Any] = {
        "name": "chemstore_search",
        "description": (
            "Search a local indexed chemical store by Morgan fingerprint similarity, "
            "SMARTS substructure, or learned embedding nearest neighbors (no network required)."
        ),
        "parameters": {
            "query": "SMILES (similarity/embedding) or SMARTS (substructure)",
            "mode": "similarity | substructure | embedding",
            "k": "Maximum number of hits to return",
            "threshold": "Minimum similarity threshold in [0, 1]",
            "filters": "Optional property/PAINS filter dictionary",
        },
    }

    def __init__(self, store: ChemStore) -> None:
        self.store = store

    @classmethod
    def from_index_dir(cls, index_dir: Path | str, *, mmap: bool = True) -> "ChemStoreTool":
        return cls(ChemStore.open(index_dir, mmap=mmap))

    @traced_tool(tool_name="ChemStoreTool.search", is_oracle_call=False, implicit_step_kind="search")
    def search(
        self,
        query: str,
        *,
        mode: str = "similarity",
        k: int = 10,
        threshold: float = 0.0,
        filters: Optional[Dict[str, Any]] = None,
    ) -> SearchResult:
        """Execute a traced local search query without any network access."""
        return self.store.search(
            query,
            mode=mode,
            k=k,
            threshold=threshold,
            filters=filters,
        )

    @traced_tool(tool_name="ChemStoreTool.is_known", is_oracle_call=False, implicit_step_kind="search")
    def is_known(self, smiles: str, *, threshold: float = 0.999) -> bool:
        """Check whether ``smiles`` already exists in the local store (novelty filter)."""
        return self.store.is_known(smiles, threshold=threshold)
