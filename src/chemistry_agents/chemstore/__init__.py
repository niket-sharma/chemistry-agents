"""Scalable local chemical indexing and search (v2 Phase 5)."""

from .distributed import ChunkExecutor
from .fpstore import FP_BITS, FP_BYTES, FP_WORDS, PackedFPStore, batch_smiles_to_packed_fps, smiles_to_packed_fp
from .ingest import PYARROW_AVAILABLE, IngestReport, ingest_to_shards, iter_raw_molecules, read_shard
from .query import ChemStore, SearchHit, SearchResult, VALID_SEARCH_MODES
from .standardize import StandardizedMolecule, standardize_smiles, standardize_to_smiles
from .substructure import SubstructureIndex, SubstructureSearchResult
from .tanimoto import C_EXTENSION_AVAILABLE, batch_tanimoto, has_avx2, topk
from .vectorstore import (
    HNSWLIB_AVAILABLE,
    HNSWVectorStore,
    brute_force_cosine_topk,
    embed_smiles_chemberta,
    embed_smiles_random_projection,
    measure_recall_at_k,
)

__all__ = [
    "StandardizedMolecule",
    "standardize_smiles",
    "standardize_to_smiles",
    "ChunkExecutor",
    "PYARROW_AVAILABLE",
    "IngestReport",
    "iter_raw_molecules",
    "read_shard",
    "ingest_to_shards",
    "FP_BITS",
    "FP_BYTES",
    "FP_WORDS",
    "smiles_to_packed_fp",
    "batch_smiles_to_packed_fps",
    "PackedFPStore",
    "C_EXTENSION_AVAILABLE",
    "has_avx2",
    "batch_tanimoto",
    "topk",
    "SubstructureSearchResult",
    "SubstructureIndex",
    "HNSWLIB_AVAILABLE",
    "HNSWVectorStore",
    "brute_force_cosine_topk",
    "embed_smiles_random_projection",
    "embed_smiles_chemberta",
    "measure_recall_at_k",
    "VALID_SEARCH_MODES",
    "SearchHit",
    "SearchResult",
    "ChemStore",
]
