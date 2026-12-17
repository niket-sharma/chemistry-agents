"""Route-backed synthesizable chemical space enumeration (v2 Phase 2).

Every proposed molecule carries a complete ``SynthesisRoute`` (reaction SMARTS +
reactant SMILES + building-block IDs) so it is synthesizable by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem
import yaml

from ..telemetry.chem import canonical
from ..telemetry.recorder import TrajectoryRecorder
from .base import DesignBatchStats, DesignConstraints, Designer, Proposal, SynthesisRoute
from .filters import filter_proposals

DEFAULT_REACTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "reactions.yaml"


@dataclass(frozen=True)
class ReactionTemplate:
    """Two-component medicinal chemistry reaction with monofunctional reactant filters."""

    name: str
    smarts: str
    reactant_smarts: Tuple[str, str]
    description: str = ""
    reference: str = ""

    def compile(self) -> Tuple[Any, Tuple[Chem.Mol, Chem.Mol]]:
        rxn = AllChem.ReactionFromSmarts(self.smarts)
        if rxn is None or rxn.GetNumReactantTemplates() != 2:
            raise ValueError(f"Reaction {self.name!r} must be a valid 2-reactant SMARTS: {self.smarts}")
        q0 = Chem.MolFromSmarts(self.reactant_smarts[0])
        q1 = Chem.MolFromSmarts(self.reactant_smarts[1])
        if q0 is None or q1 is None:
            raise ValueError(f"Invalid reactant SMARTS in reaction {self.name!r}")
        return rxn, (q0, q1)


def load_reactions(path: Path | str = DEFAULT_REACTIONS_PATH) -> List[ReactionTemplate]:
    """Load curated reaction templates from YAML."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    templates: List[ReactionTemplate] = []
    for item in payload.get("reactions", []):
        r_smarts = item["reactant_smarts"]
        if len(r_smarts) != 2:
            raise ValueError(f"Expected 2 reactant_smarts for reaction {item['name']!r}")
        templates.append(
            ReactionTemplate(
                name=str(item["name"]),
                smarts=str(item["smarts"]),
                reactant_smarts=(str(r_smarts[0]), str(r_smarts[1])),
                description=str(item.get("description", "")),
                reference=str(item.get("reference", "")),
            )
        )
    return templates


@dataclass(frozen=True)
class BuildingBlock:
    """Standardized, deduplicated building block entry."""

    bb_id: str
    smiles: str


class BuildingBlockCatalogue:
    """Standardized, deduplicated building-block catalogue indexed for fast enumeration."""

    def __init__(self, blocks: Sequence[BuildingBlock]) -> None:
        seen: Set[str] = set()
        unique: List[BuildingBlock] = []
        self._mols: Dict[str, Chem.Mol] = {}

        for blk in blocks:
            canon = canonical(blk.smiles)
            if canon is None or canon in seen:
                continue
            mol = Chem.MolFromSmiles(canon)
            if mol is None:
                continue
            seen.add(canon)
            unique.append(BuildingBlock(bb_id=blk.bb_id, smiles=canon))
            self._mols[canon] = mol

        self.blocks: List[BuildingBlock] = unique

    def __len__(self) -> int:
        return len(self.blocks)

    @property
    def smiles_set(self) -> Set[str]:
        return set(self._mols.keys())

    def get_mol(self, smiles: str) -> Optional[Chem.Mol]:
        return self._mols.get(smiles)

    @classmethod
    def from_smiles(cls, smiles_list: Sequence[str], prefix: str = "BB") -> "BuildingBlockCatalogue":
        blocks = [BuildingBlock(bb_id=f"{prefix}_{i:05d}", smiles=s) for i, s in enumerate(smiles_list)]
        return cls(blocks)

    @classmethod
    def from_file(cls, path: Path | str) -> "BuildingBlockCatalogue":
        """Load building blocks from a SMILES (.smi/.txt) or delimited (.tsv/.csv) file."""
        blocks: List[BuildingBlock] = []
        with open(path, "r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if idx == 0 and stripped.lower().startswith("smiles"):
                    continue
                if "\t" in stripped:
                    parts = stripped.split("\t")
                elif "," in stripped:
                    parts = stripped.split(",")
                else:
                    parts = stripped.split()
                smi = parts[0].strip()
                bb_id = parts[1].strip() if len(parts) > 1 else f"BB_{idx:05d}"
                blocks.append(BuildingBlock(bb_id=bb_id, smiles=smi))
        return cls(blocks)

    @classmethod
    def make_toy_catalogue(cls, size: int = 100) -> "BuildingBlockCatalogue":
        """Generate a deterministic, chemically clean toy catalogue of monofunctional building blocks.

        Designed for offline CI tests and benchmarks (no external bulk data committed).
        """
        amines = [
            "CN", "CCN", "CCCN", "CCCCN", "CC(C)N", "CC(C)CN", "C1CCNCC1", "C1COCCN1",
            "C1CCNC1", "CN1CCNCC1", "NCc1ccccc1", "NCc1ccncc1", "NCc1ccco1", "NCc1cccs1",
            "Nc1ccccc1", "Nc1ccc(F)cc1", "Nc1ccc(Cl)cc1", "Nc1ccc(OC)cc1", "Nc1ccc(C)cc1",
            "Nc1ccc(C#N)cc1", "Nc1ccc(C(F)(F)F)cc1", "Nc1ccncc1", "NCC(F)(F)F", "NCCOC",
            "NCC1CC1", "NC1CC1", "NC1CCC1", "NC1CCCC1", "NC1CCCCC1", "NCC1CCCC1",
            "CNC", "CCNC", "CCNCC", "CCCNC", "CC(C)NC",
        ]
        carboxylic_acids = [
            "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "CC(C)C(=O)O", "O=C(O)C1CC1",
            "O=C(O)C1CCC1", "O=C(O)C1CCCC1", "O=C(O)C1CCCCC1", "O=C(O)c1ccccc1",
            "O=C(O)c1ccc(F)cc1", "O=C(O)c1ccc(Cl)cc1", "O=C(O)c1ccc(C)cc1",
            "O=C(O)c1ccc(OC)cc1", "O=C(O)c1ccc(C#N)cc1", "O=C(O)c1ccc(C(F)(F)F)cc1",
            "O=C(O)c1ccncc1", "O=C(O)c1ccco1", "O=C(O)c1cccs1", "O=C(O)Cc1ccccc1",
            "O=C(O)Cc1ccc(F)cc1", "O=C(O)Cc1ccncc1", "O=C(O)CCc1ccccc1",
            "O=C(O)C(F)(F)F", "COCC(=O)O", "O=C(O)c1cccc(F)c1",
        ]
        aryl_halides = [
            "Brc1ccccc1", "Brc1ccc(F)cc1", "Brc1ccc(C)cc1", "Brc1ccc(OC)cc1",
            "Brc1ccc(C#N)cc1", "Brc1ccc(C(F)(F)F)cc1", "Brc1ccncc1", "Brc1ccco1",
            "Brc1cccs1", "Brc1cccc(F)c1", "Brc1cccc(OC)c1", "Brc1cccc(C)c1",
            "Clc1ccccn1", "Clc1ccncc1", "Fc1ccccn1",
        ]
        boronic_acids = [
            "OB(O)c1ccccc1", "OB(O)c1ccc(F)cc1", "OB(O)c1ccc(C)cc1", "OB(O)c1ccc(OC)cc1",
            "OB(O)c1ccc(C#N)cc1", "OB(O)c1ccncc1", "OB(O)c1ccco1", "OB(O)c1cccs1",
            "OB(O)c1cccc(F)c1", "OB(O)c1cccc(C)c1",
        ]
        aldehydes = [
            "O=Cc1ccccc1", "O=Cc1ccc(F)cc1", "O=Cc1ccc(OC)cc1", "O=Cc1ccc(C)cc1",
            "O=Cc1ccncc1", "O=Cc1ccco1", "O=Cc1cccs1", "O=CC1CC1",
        ]
        sulfonyl_chlorides = [
            "CS(=O)(=O)Cl", "CCS(=O)(=O)Cl", "O=S(=O)(Cl)c1ccccc1",
            "O=S(=O)(Cl)c1ccc(F)cc1", "O=S(=O)(Cl)c1ccc(C)cc1", "O=S(=O)(Cl)c1ccncc1",
            "O=S(=O)(Cl)C1CC1",
        ]

        all_smiles = (
            amines + carboxylic_acids + aryl_halides + boronic_acids + aldehydes + sulfonyl_chlorides
        )
        return cls.from_smiles(all_smiles[:size], prefix="TOYBB")

    def matching_blocks(self, query_mol: Chem.Mol, *, monofunctional: bool = True) -> List[BuildingBlock]:
        """Return building blocks matching ``query_mol`` (exactly once if monofunctional)."""
        matched: List[BuildingBlock] = []
        for blk in self.blocks:
            mol = self._mols[blk.smiles]
            matches = mol.GetSubstructMatches(query_mol)
            if monofunctional:
                if len(matches) == 1:
                    matched.append(blk)
            elif matches:
                matched.append(blk)
        return matched


class SynthesizableDesigner(Designer):
    """Forward reaction enumerator producing route-backed proposals by construction."""

    name = "synthesizable"

    def __init__(
        self,
        catalogue: BuildingBlockCatalogue,
        *,
        reactions_path: Optional[Path | str] = None,
        reactions: Optional[Sequence[ReactionTemplate]] = None,
        monofunctional: bool = True,
        apply_filters: bool = True,
    ) -> None:
        self.catalogue = catalogue
        self.reactions = (
            list(reactions)
            if reactions is not None
            else load_reactions(reactions_path or DEFAULT_REACTIONS_PATH)
        )
        self.monofunctional = monofunctional
        self.apply_filters = apply_filters

        # Precompile reactions and index compatible building blocks per (reaction, slot)
        self._compiled: Dict[str, Tuple[ReactionTemplate, Any, Tuple[Chem.Mol, Chem.Mol]]] = {}
        self._slot_index: Dict[Tuple[str, int], List[BuildingBlock]] = {}
        for tmpl in self.reactions:
            rxn, (q0, q1) = tmpl.compile()
            self._compiled[tmpl.name] = (tmpl, rxn, (q0, q1))
            self._slot_index[(tmpl.name, 0)] = catalogue.matching_blocks(q0, monofunctional=monofunctional)
            self._slot_index[(tmpl.name, 1)] = catalogue.matching_blocks(q1, monofunctional=monofunctional)

    def _matches_slot(self, mol: Chem.Mol, query: Chem.Mol) -> bool:
        matches = mol.GetSubstructMatches(query)
        return len(matches) == 1 if self.monofunctional else len(matches) >= 1

    def enumerate_for_scaffold(
        self,
        scaffold_smiles: str,
        *,
        max_products: int = 200,
        reaction_names: Optional[Sequence[str]] = None,
        seed: int = 0,
    ) -> List[Proposal]:
        """Enumerate route-backed products from a single scaffold across compatible reactions."""
        scaffold_canon = canonical(scaffold_smiles)
        if scaffold_canon is None:
            return []
        scaffold_mol = Chem.MolFromSmiles(scaffold_canon)
        if scaffold_mol is None:
            return []

        names = list(reaction_names) if reaction_names else list(self._compiled.keys())
        rng = random.Random(seed)
        if seed != 0:
            rng.shuffle(names)

        seen_products: Set[str] = {scaffold_canon}
        proposals: List[Proposal] = []

        for rname in names:
            if rname not in self._compiled:
                continue
            tmpl, rxn, (q0, q1) = self._compiled[rname]

            for scaffold_slot, partner_slot in ((0, 1), (1, 0)):
                query = q0 if scaffold_slot == 0 else q1
                if not self._matches_slot(scaffold_mol, query):
                    continue

                partners = list(self._slot_index[(rname, partner_slot)])
                if seed != 0:
                    rng.shuffle(partners)

                for partner in partners:
                    partner_mol = self.catalogue.get_mol(partner.smiles)
                    if partner_mol is None:
                        continue
                    reactant_mols = (scaffold_mol, partner_mol) if scaffold_slot == 0 else (partner_mol, scaffold_mol)
                    reactant_smiles = (
                        [scaffold_canon, partner.smiles] if scaffold_slot == 0 else [partner.smiles, scaffold_canon]
                    )
                    bb_ids = ["scaffold", partner.bb_id] if scaffold_slot == 0 else [partner.bb_id, "scaffold"]

                    try:
                        product_sets = rxn.RunReactants(reactant_mols)
                    except Exception:
                        continue

                    for pset in product_sets:
                        if not pset:
                            continue
                        pmol = pset[0]
                        try:
                            Chem.SanitizeMol(pmol)
                            prod_smiles = canonical(Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=True))
                        except Exception:
                            continue
                        if prod_smiles is None or prod_smiles in seen_products:
                            continue
                        seen_products.add(prod_smiles)
                        route = SynthesisRoute(
                            reaction_name=tmpl.name,
                            reaction_smarts=tmpl.smarts,
                            reactants=reactant_smiles,
                            depth=1,
                            building_block_ids=bb_ids,
                        )
                        proposals.append(
                            Proposal(
                                smiles=prod_smiles,
                                parent_smiles=scaffold_canon,
                                transform_name=tmpl.name,
                                provenance=f"{self.name}:{tmpl.name}",
                                route=route,
                                metadata={"partner_bb_id": partner.bb_id, "partner_smiles": partner.smiles},
                            )
                        )
                        if len(proposals) >= max_products:
                            return proposals
        return proposals

    def enumerate_catalogue(
        self,
        *,
        max_products: int = 2000,
        reaction_names: Optional[Sequence[str]] = None,
    ) -> List[Proposal]:
        """Enumerate route-backed products across all compatible building-block pairs in the catalogue."""
        names = list(reaction_names) if reaction_names else list(self._compiled.keys())
        seen_products: Set[str] = set()
        proposals: List[Proposal] = []

        for rname in names:
            if rname not in self._compiled:
                continue
            tmpl, rxn, _ = self._compiled[rname]
            slot0 = self._slot_index[(rname, 0)]
            slot1 = self._slot_index[(rname, 1)]
            for b0 in slot0:
                m0 = self.catalogue.get_mol(b0.smiles)
                if m0 is None:
                    continue
                for b1 in slot1:
                    if b0.smiles == b1.smiles:
                        continue
                    m1 = self.catalogue.get_mol(b1.smiles)
                    if m1 is None:
                        continue
                    try:
                        product_sets = rxn.RunReactants((m0, m1))
                    except Exception:
                        continue
                    for pset in product_sets:
                        if not pset:
                            continue
                        pmol = pset[0]
                        try:
                            Chem.SanitizeMol(pmol)
                            prod_smiles = canonical(Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=True))
                        except Exception:
                            continue
                        if prod_smiles is None or prod_smiles in seen_products:
                            continue
                        seen_products.add(prod_smiles)
                        route = SynthesisRoute(
                            reaction_name=tmpl.name,
                            reaction_smarts=tmpl.smarts,
                            reactants=[b0.smiles, b1.smiles],
                            depth=1,
                            building_block_ids=[b0.bb_id, b1.bb_id],
                        )
                        proposals.append(
                            Proposal(
                                smiles=prod_smiles,
                                parent_smiles=b0.smiles,
                                transform_name=tmpl.name,
                                provenance=f"{self.name}:{tmpl.name}",
                                route=route,
                                metadata={"reactant_bb_ids": [b0.bb_id, b1.bb_id]},
                            )
                        )
                        if len(proposals) >= max_products:
                            return proposals
        return proposals

    def _propose_impl(
        self,
        parents: List[str],
        n: int,
        constraints: Optional[DesignConstraints],
        *,
        seed: int = 0,
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> Tuple[List[Proposal], DesignBatchStats]:
        raw_proposals: List[Proposal] = []
        seen_global: Set[str] = set(parents)
        if constraints is not None:
            seen_global.update(constraints.normalized_seen())

        per_parent_cap = max(n * 3, 50)
        for parent in parents:
            for prop in self.enumerate_for_scaffold(parent, max_products=per_parent_cap, seed=seed):
                if prop.smiles not in seen_global:
                    seen_global.add(prop.smiles)
                    raw_proposals.append(prop)

        if self.apply_filters and constraints is not None:
            report = filter_proposals(raw_proposals, constraints)
            kept = report.kept[:n]
        else:
            kept = raw_proposals[:n]

        n_raw = len(raw_proposals)
        stats = DesignBatchStats(
            designer_name=self.name,
            n_requested=n,
            n_raw=n_raw,
            n_valid=n_raw,
            n_invalid=0,
            n_returned=len(kept),
            validity_rate=1.0,
            invalid_generations=[],
        )
        return kept, stats
