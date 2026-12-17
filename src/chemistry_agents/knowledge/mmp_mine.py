"""Matched Molecular Pair (MMP) mining via RDKit rdMMPA (v2 Phase 6 Part B).

Supports strict temporal hygiene: pass only prior (year <= split_year) compounds
during Phase 6 replay ablations to prevent future-SAR leakage.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMMPA
from rdkit.Chem.Scaffolds import MurckoScaffold

from ..telemetry.chem import canonical


@dataclass
class MinedMMPStats:
    """Aggregated statistics for one matched molecular pair transform (lhs -> rhs)."""

    lhs: str
    rhs: str
    smarts: str
    property_name: str
    support: int
    mean_delta: float
    std_delta: float
    ci_low: float
    ci_high: float
    scaffold_context: str
    example_pairs: List[Tuple[str, str, float]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _fragment_single_cut(smiles: str, *, max_rgroup_heavy: int = 10) -> List[Tuple[str, str]]:
    """Return list of ``(core_key, rgroup_smiles)`` from single acyclic bond cuts."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() < 4:
        return []

    cuts = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False)
    results: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()

    for _, frag_pair in cuts:
        if not frag_pair or "." not in frag_pair:
            continue
        parts = frag_pair.split(".")
        if len(parts) != 2:
            continue
        f0, f1 = parts[0], parts[1]
        m0 = Chem.MolFromSmiles(f0)
        m1 = Chem.MolFromSmiles(f1)
        if m0 is None or m1 is None:
            continue
        # Subtract 1 for the dummy attachment atom [*:1]
        h0 = m0.GetNumHeavyAtoms() - 1
        h1 = m1.GetNumHeavyAtoms() - 1

        if 1 <= h0 <= max_rgroup_heavy and h1 >= h0:
            pair = (f1, f0)
            if pair not in seen:
                seen.add(pair)
                results.append(pair)
        if 1 <= h1 <= max_rgroup_heavy and h0 >= h1:
            pair = (f0, f1)
            if pair not in seen:
                seen.add(pair)
                results.append(pair)
    return results


def _rgroup_pair_to_smarts(lhs: str, rhs: str) -> Optional[str]:
    """Convert a pair of ``[*:1]``-tagged R-group SMILES into a verified RDKit reaction SMARTS."""
    # Ensure attachment dummy atom carries atom map :1 consistently
    lhs_smarts = lhs.replace("[*:1]", "[#6:1]")
    rhs_smarts = rhs.replace("[*:1]", "[#6:1]")
    if "[#6:1]" not in lhs_smarts or "[#6:1]" not in rhs_smarts:
        return None
    smarts = f"{lhs_smarts}>>{rhs_smarts}"
    logger = RDLogger.logger()
    logger.setLevel(RDLogger.CRITICAL)
    try:
        rxn = AllChem.ReactionFromSmarts(smarts)
        if rxn is None or rxn.GetNumReactantTemplates() != 1 or rxn.GetNumProductTemplates() != 1:
            return None
        return smarts
    except Exception:
        return None
    finally:
        logger.setLevel(RDLogger.WARNING)


def _murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "global"
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf or "acyclic"
    except Exception:
        return "global"


def mine_mmps(
    smiles_list: Sequence[str],
    values: Sequence[float],
    *,
    property_name: str = "pchembl_value",
    max_rgroup_heavy: int = 8,
    min_support: int = 3,
    max_pairs_per_core: int = 200,
) -> List[MinedMMPStats]:
    """Mine matched molecular pairs and compute mean delta, std, and 95% CIs."""
    # Deduplicate by canonical SMILES
    mol_values: Dict[str, float] = {}
    for smi, val in zip(smiles_list, values):
        c = canonical(smi)
        if c is not None and not math.isnan(float(val)):
            mol_values[c] = float(val)

    # Map core -> list of (rgroup, smiles, value)
    core_buckets: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)
    for smi, val in mol_values.items():
        for core, rgroup in _fragment_single_cut(smi, max_rgroup_heavy=max_rgroup_heavy):
            core_buckets[core].append((rgroup, smi, val))

    # Accumulate deltas per directed (lhs, rhs) transform (deduplicated per ordered molecule pair)
    transform_obs: Dict[Tuple[str, str], Dict[Tuple[str, str], float]] = defaultdict(dict)
    transform_scaffolds: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)

    for entries in core_buckets.values():
        if len(entries) < 2:
            continue
        # Cap giant homologous series cores deterministically for speed
        limited = entries[:max_pairs_per_core]
        n_ent = len(limited)
        for i in range(n_ent):
            rg_i, smi_i, val_i = limited[i]
            for j in range(i + 1, n_ent):
                rg_j, smi_j, val_j = limited[j]
                if rg_i == rg_j or smi_i == smi_j:
                    continue
                delta_ij = val_j - val_i
                transform_obs[(rg_i, rg_j)][(smi_i, smi_j)] = delta_ij
                transform_obs[(rg_j, rg_i)][(smi_j, smi_i)] = -delta_ij

    mined: List[MinedMMPStats] = []
    for (lhs, rhs), pair_map in transform_obs.items():
        support = len(pair_map)
        if support < min_support:
            continue
        smarts = _rgroup_pair_to_smarts(lhs, rhs)
        if smarts is None:
            continue

        deltas = list(pair_map.values())
        mean_d = sum(deltas) / support
        var_d = sum((d - mean_d) ** 2 for d in deltas) / max(1, support - 1) if support > 1 else 0.0
        std_d = math.sqrt(var_d)
        half_ci = 1.96 * (std_d / math.sqrt(support)) if support > 1 else 0.0

        # Determine dominant Bemis-Murcko scaffold context from observed pairs
        scaf_counts: Counter[str] = transform_scaffolds[(lhs, rhs)]
        for s1, _ in list(pair_map.keys())[:25]:
            scaf_counts[_murcko_scaffold(s1)] += 1
        top_scaf = scaf_counts.most_common(1)[0][0] if scaf_counts else "global"

        examples = [(s1, s2, round(d, 3)) for (s1, s2), d in list(pair_map.items())[:3]]
        mined.append(
            MinedMMPStats(
                lhs=lhs,
                rhs=rhs,
                smarts=smarts,
                property_name=property_name,
                support=support,
                mean_delta=round(mean_d, 4),
                std_delta=round(std_d, 4),
                ci_low=round(mean_d - half_ci, 4),
                ci_high=round(mean_d + half_ci, 4),
                scaffold_context=top_scaf,
                example_pairs=examples,
            )
        )

    # Sort deterministically by lower confidence bound (conservative positive effect) then support
    mined.sort(key=lambda m: (-m.ci_low, -m.support, m.lhs, m.rhs))
    return mined
