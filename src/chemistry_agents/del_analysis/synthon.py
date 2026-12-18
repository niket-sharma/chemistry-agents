"""DNA-Encoded Library (DEL) synthon representation and lazy on-demand enumeration (Appendix D).

A 3-cycle library with 1,000 synthons per cycle spans 10^9 virtual products; products are
enumerated lazily on demand via RDKit attachment-point / SMARTS coupling and never materialized
as a full Cartesian product.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem

from ..design.base import SynthesisRoute
from ..telemetry.chem import canonical


@dataclass(frozen=True)
class Synthon:
    """Single building-block synthon belonging to one DEL synthesis cycle."""

    synthon_id: str
    cycle: int
    smiles: str
    label: str = ""


@dataclass(frozen=True)
class DELProduct:
    """Lazily enumerated off-DNA DEL product with barcode and synthetic route."""

    barcode: Tuple[int, ...]
    synthon_ids: Tuple[str, ...]
    smiles: str
    route: SynthesisRoute


# Default off-DNA 2-step coupling reactions for 3-cycle DELs:
# Cycle 0: carboxylic acid + amine core -> amide; Cycle 1 + Cycle 2: coupling via attachment tags [*:1]/[*:2]
# Using RDKit dummy-atom bond-formation reactions keeps 3-cycle enumeration clean, deterministic, and verifiable.
DEFAULT_COUPLING_SMARTS = (
    "[*:1][99*].[99*][*:2]>>[*:1][*:2]",
    "[*:1][98*].[98*][*:2]>>[*:1][*:2]",
)


def _couple_two_fragments(smiles_a: str, smiles_b: str, tag_isotope: int) -> Optional[str]:
    """Deterministically join two synthon fragments at matching dummy-atom isotope tags."""
    rxn_smarts = f"[*:1][{tag_isotope}*].[{tag_isotope}*][*:2]>>[*:1][*:2]"
    rxn = AllChem.ReactionFromSmarts(rxn_smarts)
    m_a = Chem.MolFromSmiles(smiles_a)
    m_b = Chem.MolFromSmiles(smiles_b)
    if rxn is None or m_a is None or m_b is None:
        return None
    try:
        prods = rxn.RunReactants((m_a, m_b))
    except Exception:
        return None
    if not prods:
        return None
    for prod_tuple in prods:
        mol = prod_tuple[0]
        try:
            Chem.SanitizeMol(mol)
            smi = Chem.MolToSmiles(mol, canonical=True)
            if smi:
                return smi
        except Exception:
            continue
    return None


class DELLibrary:
    """Lazy multi-cycle DNA-Encoded Library representation."""

    def __init__(
        self,
        name: str,
        cycles: Sequence[Sequence[Synthon]],
        *,
        reaction_names: Optional[Sequence[str]] = None,
        coupling_isotopes: Tuple[int, ...] = (99, 98),
    ) -> None:
        if len(cycles) < 2:
            raise ValueError("DELLibrary requires at least 2 synthon cycles.")
        self.name = name
        self.cycles: List[List[Synthon]] = [list(c) for c in cycles]
        self.n_cycles = len(self.cycles)
        self.coupling_isotopes = coupling_isotopes
        self.reaction_names = (
            list(reaction_names)
            if reaction_names is not None
            else [f"del_cycle_{i + 1}_coupling" for i in range(self.n_cycles - 1)]
        )
        self._id_maps: List[Dict[str, int]] = [
            {s.synthon_id: idx for idx, s in enumerate(cyc)} for cyc in self.cycles
        ]

    @property
    def cycle_sizes(self) -> Tuple[int, ...]:
        return tuple(len(c) for c in self.cycles)

    @property
    def virtual_size(self) -> int:
        """Total cardinality of the unenumerated product space."""
        return int(math.prod(len(c) for c in self.cycles))

    def enumerate_one(self, barcode: Tuple[int, ...]) -> Optional[DELProduct]:
        """Lazily enumerate a single barcode tuple into its canonical off-DNA product."""
        if len(barcode) != self.n_cycles:
            raise ValueError(f"Expected barcode of length {self.n_cycles}, got {len(barcode)}")

        synthons = [self.cycles[c][idx] for c, idx in enumerate(barcode)]
        current_smi = synthons[0].smiles
        for step_idx in range(1, self.n_cycles):
            iso = self.coupling_isotopes[min(step_idx - 1, len(self.coupling_isotopes) - 1)]
            next_smi = _couple_two_fragments(current_smi, synthons[step_idx].smiles, iso)
            if next_smi is None:
                return None
            current_smi = next_smi

        # Strip any residual dummy atoms if present and canonicalize
        canon = canonical(current_smi)
        if canon is None or "*" in canon:
            return None

        route = SynthesisRoute(
            reaction_name="+".join(self.reaction_names),
            reaction_smarts=";".join(
                f"[*:1][{iso}*].[{iso}*][*:2]>>[*:1][*:2]" for iso in self.coupling_isotopes[: self.n_cycles - 1]
            ),
            reactants=[s.smiles for s in synthons],
            building_block_ids=[s.synthon_id for s in synthons],
            depth=self.n_cycles - 1,
        )
        return DELProduct(
            barcode=tuple(barcode),
            synthon_ids=tuple(s.synthon_id for s in synthons),
            smiles=canon,
            route=route,
        )

    def iter_products(self, barcodes: Sequence[Tuple[int, ...]]) -> Iterator[DELProduct]:
        """Yield enumerated DELProduct instances lazily for the requested barcodes only."""
        for bc in barcodes:
            prod = self.enumerate_one(bc)
            if prod is not None:
                yield prod

    @classmethod
    def make_synthetic_3cycle_library(
        cls,
        cycle_sizes: Tuple[int, int, int] = (500, 500, 500),
        *,
        name: str = "synthetic_del_3cycle",
    ) -> "DELLibrary":
        """Construct a valid 3-cycle virtual DEL (default 500^3 = 1.25e8 virtual products).

        Uses realistic substituted aryl/heteroaryl/aliphatic scaffolds with [99*] and [98*]
        coupling handles so any queried barcode enumerates cleanly into a drug-like off-DNA molecule
        without ever materializing the full product space.
        """
        # Cycle 0: cap/headgroups with [99*] attachment (amide-ready acyl/aryl caps)
        c0_bases = [
            "c1ccc([99*])cc1",
            "Cc1ccc([99*])cc1",
            "Fc1ccc([99*])cc1",
            "Clc1ccc([99*])cc1",
            "COc1ccc([99*])cc1",
            "CC(C)c1ccc([99*])cc1",
            "c1ccncc1[99*]",
            "c1cnc([99*])cn1",
            "Cn1cc([99*])cn1",
            "O=C([99*])c1ccccc1",
            "O=C([99*])c1ccc(F)cc1",
            "O=C([99*])c1ccc(Cl)cc1",
            "O=C([99*])c1ccc(C)cc1",
            "O=C([99*])c1ccc(OC)cc1",
            "O=C([99*])c1ccncc1",
            "O=C([99*])C1CCCCC1",
            "O=C([99*])C1CCCC1",
            "O=C([99*])Cc1ccccc1",
            "O=S(=O)([99*])c1ccccc1",
            "O=S(=O)([99*])c1ccc(C)cc1",
        ]
        # Cycle 1: bifunctional central linkers with both [99*] and [98*] handles
        c1_bases = [
            "[99*]Nc1ccc(C(=O)[98*])cc1",
            "[99*]Nc1cccc(C(=O)[98*])c1",
            "[99*]N1CCC(C(=O)[98*])CC1",
            "[99*]N1CCN(C(=O)[98*])CC1",
            "[99*]NCC(C)C(=O)[98*]",
            "[99*]NCCC(=O)[98*]",
            "[99*]NC(C)c1ccc([98*])cc1",
            "[99*]Nc1ncc(C(=O)[98*])cn1",
            "[99*]N1CC(C(=O)[98*])C1",
            "[99*]N1CCCC1C(=O)[98*]",
        ]
        # Cycle 2: amine/tail building blocks with [98*] attachment
        c2_bases = [
            "[98*]Nc1ccccc1",
            "[98*]Nc1ccc(F)cc1",
            "[98*]Nc1ccc(Cl)cc1",
            "[98*]Nc1ccc(OC)cc1",
            "[98*]Nc1ccncc1",
            "[98*]NCc1ccccc1",
            "[98*]NCc1ccc(F)cc1",
            "[98*]NC1CCCCC1",
            "[98*]N1CCOCC1",
            "[98*]N1CCN(C)CC1",
            "[98*]NCCO",
            "[98*]NC(C)C",
            "[98*]NCC(F)(F)F",
            "[98*]Nc1ccc(C#N)cc1",
            "[98*]Nc1cccc(C)c1",
        ]

        r_subs = ["", "C", "CC", "F", "Cl", "OC", "C(F)(F)F", "C#N", "CO", "CC(C)"]

        def _expand_cycle(bases: Sequence[str], target_n: int, cycle_idx: int, prefix: str) -> List[Synthon]:
            synthons: List[Synthon] = []
            for idx in range(target_n):
                base = bases[idx % len(bases)]
                # Introduce subtle aliphatic chain variation deterministically for larger cycle sizes
                variant_tier = idx // len(bases)
                smi = base
                if variant_tier > 0 and cycle_idx == 0 and "c1ccccc1" in smi:
                    sub = r_subs[variant_tier % len(r_subs)]
                    if sub:
                        smi = smi.replace("c1ccccc1", f"c1ccc({sub})cc1", 1)
                elif variant_tier > 0 and cycle_idx == 2 and "c1ccccc1" in smi:
                    sub = r_subs[variant_tier % len(r_subs)]
                    if sub:
                        smi = smi.replace("c1ccccc1", f"c1ccc({sub})cc1", 1)
                synthons.append(
                    Synthon(
                        synthon_id=f"{prefix}_{idx:04d}",
                        cycle=cycle_idx,
                        smiles=smi,
                        label=f"v{variant_tier}",
                    )
                )
            return synthons

        cycles = [
            _expand_cycle(c0_bases, cycle_sizes[0], 0, "C0"),
            _expand_cycle(c1_bases, cycle_sizes[1], 1, "C1"),
            _expand_cycle(c2_bases, cycle_sizes[2], 2, "C2"),
        ]
        return cls(
            name=name,
            cycles=cycles,
            reaction_names=["del_amide_coupling_c0_c1", "del_amide_coupling_c1_c2"],
            coupling_isotopes=(99, 98),
        )
