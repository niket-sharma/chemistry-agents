"""Canonical molecular standardization pipeline (single source of truth across the repo).

Reuses ``telemetry.chem.canonical`` and RDKit ``rdMolStandardize`` to ensure
deterministic, idempotent molecular identity (largest organic fragment, salt
stripping, charge neutralization, optional canonical tautomer, canonical SMILES,
and InChIKey).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from ..telemetry.chem import canonical

_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMER_ENUM: Optional[rdMolStandardize.TautomerEnumerator] = None


def _get_tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    global _TAUTOMER_ENUM
    if _TAUTOMER_ENUM is None:
        _TAUTOMER_ENUM = rdMolStandardize.TautomerEnumerator()
        _TAUTOMER_ENUM.SetMaxTautomers(256)
        _TAUTOMER_ENUM.SetMaxTransforms(256)
    return _TAUTOMER_ENUM


@dataclass(frozen=True)
class StandardizedMolecule:
    """Standardized molecular identity record."""

    smiles: str
    inchikey: str
    raw_smiles: str


def standardize_smiles(
    smiles: Optional[str],
    *,
    canonical_tautomer: bool = False,
    isomeric: bool = True,
) -> Optional[StandardizedMolecule]:
    """Deterministically standardize ``smiles`` into canonical form + InChIKey.

    Idempotent: ``standardize_smiles(standardize_smiles(s).smiles).smiles``
    equals ``standardize_smiles(s).smiles``.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    logger = RDLogger.logger()
    logger.setLevel(RDLogger.CRITICAL)
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None or mol.GetNumAtoms() == 0:
            return None

        # Cleanup -> largest organic fragment (removes salts/counterions) -> neutralize
        mol = rdMolStandardize.Cleanup(mol)
        mol = _LARGEST_FRAGMENT.choose(mol)
        mol = _UNCHARGER.uncharge(mol)

        if canonical_tautomer:
            mol = _get_tautomer_enumerator().Canonicalize(mol)

        Chem.SanitizeMol(mol)
        raw_canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)
        canon_smi = canonical(raw_canon, isomeric=isomeric)
        if canon_smi is None:
            return None

        canon_mol = Chem.MolFromSmiles(canon_smi)
        if canon_mol is None:
            return None
        ik = Chem.MolToInchiKey(canon_mol)
        return StandardizedMolecule(smiles=canon_smi, inchikey=ik, raw_smiles=smiles)
    except Exception:
        return None
    finally:
        logger.setLevel(RDLogger.WARNING)


def standardize_to_smiles(
    smiles: Optional[str],
    *,
    canonical_tautomer: bool = False,
    isomeric: bool = True,
) -> Optional[str]:
    """Convenience helper returning only the standardized canonical SMILES or ``None``."""
    rec = standardize_smiles(smiles, canonical_tautomer=canonical_tautomer, isomeric=isomeric)
    return rec.smiles if rec is not None else None
