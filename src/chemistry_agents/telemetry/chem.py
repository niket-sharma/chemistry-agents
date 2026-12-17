"""Canonical SMILES and molecular identity helpers.

Single source of truth for SMILES canonicalization used across telemetry
logging (Phase 1) and later reused by chemstore standardization (Phase 5).
"""

from __future__ import annotations

from typing import Optional

from rdkit import Chem, RDLogger


def canonical(smiles: Optional[str], *, isomeric: bool = True) -> Optional[str]:
    """Return the RDKit canonical SMILES for ``smiles``, or ``None`` if invalid.

    Suppresses RDKit stderr parse warnings so invalid candidate strings do not
    pollute logs or CLI output.
    """
    if not isinstance(smiles, str):
        return None
    stripped = smiles.strip()
    if not stripped:
        return None

    logger = RDLogger.logger()
    logger.setLevel(RDLogger.CRITICAL)
    try:
        mol = Chem.MolFromSmiles(stripped)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)
    except Exception:
        return None
    finally:
        logger.setLevel(RDLogger.WARNING)


def is_valid_smiles(smiles: Optional[str]) -> bool:
    """Return ``True`` iff ``smiles`` parses and sanitizes under RDKit."""
    return canonical(smiles) is not None


def inchikey(smiles: Optional[str]) -> Optional[str]:
    """Return the InChIKey for ``smiles``, or ``None`` if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    logger = RDLogger.logger()
    logger.setLevel(RDLogger.CRITICAL)
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None
    finally:
        logger.setLevel(RDLogger.WARNING)
