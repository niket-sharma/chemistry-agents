"""Validity, novelty, PAINS/REOS structural alert, and property-window filters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog

from ..telemetry.chem import canonical
from .base import DesignConstraints, Proposal


def _build_catalog(catalog_type: Any) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(catalog_type)
    return FilterCatalog.FilterCatalog(params)


_PAINS_CATALOG: Optional[FilterCatalog.FilterCatalog] = None
_BRENK_CATALOG: Optional[FilterCatalog.FilterCatalog] = None

# Additional simple REOS/reactive SMARTS alerts complementing Brenk
_REOS_EXTRA_SMARTS: Dict[str, str] = {
    "acyl_halide": "[CX3](=O)[F,Cl,Br,I]",
    "sulfonyl_halide": "[SX4](=O)(=O)[F,Cl,Br,I]",
    "isocyanate": "[NX2]=[CX2]=[OX1]",
    "epoxide": "C1OC1",
    "nitro_aromatic": "[c][N+](=O)[O-]",
    "michael_acceptor_enol": "[CX3]=[CX3][CX3]=O",
}
_REOS_PATTERNS: Optional[Dict[str, Chem.Mol]] = None


def _get_pains_catalog() -> FilterCatalog.FilterCatalog:
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        _PAINS_CATALOG = _build_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return _PAINS_CATALOG


def _get_brenk_catalog() -> FilterCatalog.FilterCatalog:
    global _BRENK_CATALOG
    if _BRENK_CATALOG is None:
        _BRENK_CATALOG = _build_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return _BRENK_CATALOG


def _get_reos_patterns() -> Dict[str, Chem.Mol]:
    global _REOS_PATTERNS
    if _REOS_PATTERNS is None:
        _REOS_PATTERNS = {
            name: mol
            for name, smarts in _REOS_EXTRA_SMARTS.items()
            if (mol := Chem.MolFromSmarts(smarts)) is not None
        }
    return _REOS_PATTERNS


def check_pains(smiles: str) -> List[str]:
    """Return list of matched PAINS alert descriptions (empty if clean)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ["invalid_smiles"]
    matches = _get_pains_catalog().GetMatches(mol)
    return [entry.GetDescription() for entry in matches]


def check_reos(smiles: str) -> List[str]:
    """Return list of matched Brenk/REOS structural alerts (empty if clean)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ["invalid_smiles"]
    alerts = [entry.GetDescription() for entry in _get_brenk_catalog().GetMatches(mol)]
    for name, pat in _get_reos_patterns().items():
        if mol.HasSubstructMatch(pat):
            alerts.append(f"REOS:{name}")
    return alerts


def compute_physchem(smiles: str) -> Optional[Dict[str, float]]:
    """Compute basic RDKit physicochemical descriptors used by property-window filters."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "logp": float(Descriptors.MolLogP(mol)),
        "tpsa": float(Descriptors.TPSA(mol)),
        "hbd": float(Descriptors.NumHDonors(mol)),
        "hba": float(Descriptors.NumHAcceptors(mol)),
        "rotbonds": float(Descriptors.NumRotatableBonds(mol)),
    }


def check_property_window(smiles: str, constraints: DesignConstraints) -> List[str]:
    """Return list of property-window violations (empty if within window)."""
    props = compute_physchem(smiles)
    if props is None:
        return ["invalid_smiles"]

    violations: List[str] = []
    mw_lo, mw_hi = constraints.mw_range
    if not (mw_lo <= props["mw"] <= mw_hi):
        violations.append(f"mw={props['mw']:.1f} outside [{mw_lo}, {mw_hi}]")

    logp_lo, logp_hi = constraints.logp_range
    if not (logp_lo <= props["logp"] <= logp_hi):
        violations.append(f"logp={props['logp']:.2f} outside [{logp_lo}, {logp_hi}]")

    tpsa_lo, tpsa_hi = constraints.tpsa_range
    if not (tpsa_lo <= props["tpsa"] <= tpsa_hi):
        violations.append(f"tpsa={props['tpsa']:.1f} outside [{tpsa_lo}, {tpsa_hi}]")

    if props["hbd"] > constraints.hbd_max:
        violations.append(f"hbd={int(props['hbd'])} > {constraints.hbd_max}")
    if props["hba"] > constraints.hba_max:
        violations.append(f"hba={int(props['hba'])} > {constraints.hba_max}")
    if props["rotbonds"] > constraints.rotbonds_max:
        violations.append(f"rotbonds={int(props['rotbonds'])} > {constraints.rotbonds_max}")
    return violations


@dataclass
class FilterReport:
    """Explicit accounting of kept and rejected proposals."""

    kept: List[Proposal]
    rejected: List[Dict[str, object]] = field(default_factory=list)
    rejection_counts: Dict[str, int] = field(default_factory=dict)

    def _record_rejection(self, smiles: str, reason: str, detail: str = "") -> None:
        self.rejection_counts[reason] = self.rejection_counts.get(reason, 0) + 1
        self.rejected.append({"smiles": smiles, "reason": reason, "detail": detail})


def filter_proposals(
    proposals: Sequence[Proposal],
    constraints: Optional[DesignConstraints] = None,
    *,
    seen_smiles: Optional[Set[str]] = None,
) -> FilterReport:
    """Filter proposals on validity, novelty, PAINS, REOS, route, and property window."""
    cfg = constraints or DesignConstraints()
    seen: Set[str] = set(cfg.normalized_seen())
    if seen_smiles:
        for s in seen_smiles:
            c = canonical(s)
            if c is not None:
                seen.add(c)

    report = FilterReport(kept=[])
    local_seen: Set[str] = set()

    for prop in proposals:
        canon = canonical(prop.smiles)
        if canon is None:
            report._record_rejection(prop.smiles, "invalid_smiles")
            continue

        parent_canon = canonical(prop.parent_smiles)
        if parent_canon is not None and canon == parent_canon:
            report._record_rejection(canon, "identical_to_parent")
            continue

        if canon in seen or canon in local_seen:
            report._record_rejection(canon, "duplicate_or_seen")
            continue

        if cfg.require_route and not prop.is_route_backed:
            report._record_rejection(canon, "missing_route")
            continue

        if cfg.exclude_pains:
            pains_hits = check_pains(canon)
            if pains_hits:
                report._record_rejection(canon, "pains_alert", "; ".join(pains_hits))
                continue

        if cfg.exclude_reos:
            reos_hits = check_reos(canon)
            if reos_hits:
                report._record_rejection(canon, "reos_alert", "; ".join(reos_hits))
                continue

        prop_violations = check_property_window(canon, cfg)
        if prop_violations:
            report._record_rejection(canon, "property_window", "; ".join(prop_violations))
            continue

        local_seen.add(canon)
        # Ensure kept proposal stores canonical SMILES
        if prop.smiles != canon:
            prop = Proposal(
                smiles=canon,
                parent_smiles=parent_canon or prop.parent_smiles,
                transform_name=prop.transform_name,
                provenance=prop.provenance,
                route=prop.route,
                metadata=dict(prop.metadata),
            )
        report.kept.append(prop)

    return report
