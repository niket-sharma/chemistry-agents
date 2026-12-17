"""Synthetic feasibility assessment separating route-backed vs score-estimated evidence.

Per Plan Appendix C: never conflate route-backed synthesizability (from
``synthesizable.py``) with SA-score estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import sys
from typing import Optional, Set

from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, rdMolDescriptors

from ..telemetry.chem import canonical
from .base import Proposal

_SASCORER_MODULE = None
_SASCORER_CHECKED = False


def _load_rdkit_sascorer():
    global _SASCORER_MODULE, _SASCORER_CHECKED
    if _SASCORER_CHECKED:
        return _SASCORER_MODULE
    _SASCORER_CHECKED = True
    contrib_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if os.path.isdir(contrib_dir):
        if contrib_dir not in sys.path:
            sys.path.append(contrib_dir)
        try:
            import sascorer  # type: ignore[import-not-found]

            _SASCORER_MODULE = sascorer
        except Exception:
            _SASCORER_MODULE = None
    return _SASCORER_MODULE


def compute_sa_score(smiles: str) -> Optional[float]:
    """Compute Ertl–Schuffenhauer SA score in [1.0, 10.0] (1=easy, 10=hard).

    Uses RDKit's official Contrib ``sascorer`` when available; falls back to a
    deterministic topological complexity heuristic if RDContribDir is absent.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scorer = _load_rdkit_sascorer()
    if scorer is not None:
        return float(scorer.calculateScore(mol))

    # Deterministic complexity fallback (bounded to [1.0, 10.0])
    n_atoms = max(1, mol.GetNumHeavyAtoms())
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    ring_info = mol.GetRingInfo()
    macrocycles = sum(1 for r in ring_info.AtomRings() if len(r) > 8)
    raw = (
        1.5
        + 0.4 * math.log1p(n_atoms)
        + 0.6 * n_chiral
        + 0.8 * n_spiro
        + 0.8 * n_bridge
        + 1.2 * macrocycles
    )
    return float(min(10.0, max(1.0, raw)))


def verify_route(proposal: Proposal) -> bool:
    """Re-enumerate ``proposal.route`` via RDKit and confirm it produces ``proposal.smiles``."""
    if proposal.route is None:
        return False
    target = canonical(proposal.smiles)
    if target is None:
        return False

    rxn = AllChem.ReactionFromSmarts(proposal.route.reaction_smarts)
    if rxn is None:
        return False

    reactant_mols = []
    for smi in proposal.route.reactants:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return False
        reactant_mols.append(mol)

    if len(reactant_mols) != rxn.GetNumReactantTemplates():
        return False

    try:
        product_sets = rxn.RunReactants(tuple(reactant_mols))
    except Exception:
        return False

    for pset in product_sets:
        for pmol in pset:
            try:
                Chem.SanitizeMol(pmol)
                if canonical(Chem.MolToSmiles(pmol)) == target:
                    return True
            except Exception:
                continue
    return False


@dataclass
class FeasibilityReport:
    """Synthesizability report explicitly separating route-backed vs score-estimated evidence."""

    smiles: str
    synthesizability_kind: str  # "route_backed" | "score_estimated"
    sa_score: Optional[float]
    route_verified: Optional[bool]
    route_depth: Optional[int]
    building_blocks_available: Optional[bool]
    feasible: bool


def assess_feasibility(
    proposal: Proposal,
    *,
    available_building_blocks: Optional[Set[str]] = None,
    max_sa_score: float = 4.5,
    max_route_depth: int = 2,
) -> FeasibilityReport:
    """Assess feasibility of a proposal without conflating route vs SA-score evidence."""
    canon = canonical(proposal.smiles) or proposal.smiles
    sa = compute_sa_score(canon)

    if proposal.route is not None:
        route_ok = verify_route(proposal)
        depth_ok = proposal.route.depth <= max_route_depth
        bb_ok: Optional[bool] = None
        if available_building_blocks is not None:
            norm_bbs = {c for s in available_building_blocks if (c := canonical(s)) is not None}
            reactant_canons = [canonical(r) for r in proposal.route.reactants]
            # At least the building-block partner(s) (or all reactants) are available
            bb_ok = all(r in norm_bbs for r in reactant_canons if r is not None)
        feasible = bool(route_ok and depth_ok and (bb_ok is not False))
        return FeasibilityReport(
            smiles=canon,
            synthesizability_kind="route_backed",
            sa_score=sa,
            route_verified=route_ok,
            route_depth=proposal.route.depth,
            building_blocks_available=bb_ok,
            feasible=feasible,
        )

    feasible = sa is not None and sa <= max_sa_score
    return FeasibilityReport(
        smiles=canon,
        synthesizability_kind="score_estimated",
        sa_score=sa,
        route_verified=None,
        route_depth=None,
        building_blocks_available=None,
        feasible=feasible,
    )
