"""Substructure search via RDKit SubstructLibrary with pattern-fingerprint prescreening."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Sequence

from rdkit import Chem, DataStructs
from rdkit.Chem import rdSubstructLibrary


@dataclass
class SubstructureSearchResult:
    """Result of a substructure query including prescreen selectivity metrics."""

    query_smarts: str
    matches: List[int]
    n_matches_total: int
    n_library: int
    n_prescreen_survivors: int
    prescreen_selectivity: float
    latency_ms: float


class SubstructureIndex:
    """RDKit ``SubstructLibrary`` backed by ``CachedTrustedSmilesMolHolder`` + ``PatternHolder``.

    Scoped to T0–T2 (up to ~10^7 molecules in 32 GB RAM; T3/T4 require sharding).
    """

    def __init__(
        self,
        library: rdSubstructLibrary.SubstructLibrary,
        fp_holder: rdSubstructLibrary.PatternHolder,
    ) -> None:
        self.library = library
        self.fp_holder = fp_holder

    @property
    def n_rows(self) -> int:
        return int(len(self.library))

    @classmethod
    def build_from_smiles(cls, smiles_list: Sequence[str]) -> "SubstructureIndex":
        mol_holder = rdSubstructLibrary.CachedTrustedSmilesMolHolder()
        fp_holder = rdSubstructLibrary.PatternHolder()
        lib = rdSubstructLibrary.SubstructLibrary(mol_holder, fp_holder)
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
            if mol is not None:
                lib.AddMol(mol)
        return cls(lib, fp_holder)

    def _count_prescreen_survivors(self, query_mol: Chem.Mol) -> int:
        """Count fraction of library passing the RDKit PatternFingerprint prescreen."""
        q_fp = self.fp_holder.MakeFingerprint(query_mol)
        n = len(self.library)
        survivors = 0
        for i in range(n):
            row_fp = self.fp_holder.GetFingerprint(i)
            if DataStructs.AllProbeBitsMatch(q_fp, row_fp):
                survivors += 1
        return survivors

    def search(
        self,
        query_smarts: str,
        *,
        max_results: int = 100,
        num_threads: int = 1,
        compute_selectivity: bool = True,
    ) -> SubstructureSearchResult:
        """Run substructure query and optionally compute pattern-FP prescreen selectivity."""
        query_mol = Chem.MolFromSmarts(query_smarts)
        if query_mol is None:
            query_mol = Chem.MolFromSmiles(query_smarts)
        if query_mol is None:
            raise ValueError(f"Invalid SMARTS/SMILES substructure query: {query_smarts!r}")

        t0 = time.perf_counter()
        all_matches = list(
            self.library.GetMatches(
                query_mol,
                recursionPossible=True,
                useChirality=False,
                useQueryQueryMatches=False,
                numThreads=int(num_threads),
                maxResults=max(int(max_results), 1_000_000) if compute_selectivity else int(max_results),
            )
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        n_lib = self.n_rows
        if compute_selectivity and n_lib > 0:
            n_survivors = self._count_prescreen_survivors(query_mol)
            selectivity = n_survivors / n_lib
        else:
            n_survivors = len(all_matches)
            selectivity = (n_survivors / n_lib) if n_lib > 0 else 0.0

        return SubstructureSearchResult(
            query_smarts=query_smarts,
            matches=[int(i) for i in all_matches[:max_results]],
            n_matches_total=len(all_matches),
            n_library=n_lib,
            n_prescreen_survivors=n_survivors,
            prescreen_selectivity=round(float(selectivity), 6),
            latency_ms=round(latency_ms, 4),
        )

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(self.library.Serialize())
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> "SubstructureIndex":
        data = Path(path).read_bytes()
        lib = rdSubstructLibrary.SubstructLibrary(data)
        fp_holder = lib.GetFpHolder()
        return cls(lib, fp_holder)
