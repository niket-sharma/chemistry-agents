"""ChEMBL bioactivity ingestion and standardization for retrospective replay (Phase 6)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from ...chemstore.standardize import standardize_smiles

CHEMBL_API_BASE = "https://www.ebi.ac.uk/chembl/api/data"
CHEMBL_LICENCE = "CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/)"


def fetch_chembl_status(timeout: int = 20) -> Dict[str, Any]:
    """Fetch current ChEMBL database release metadata."""
    resp = requests.get(f"{CHEMBL_API_BASE}/status.json", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_target_activities(
    target_chembl_id: str,
    *,
    standard_types: str = "IC50,Ki",
    page_limit: int = 1000,
    max_records: Optional[int] = None,
    timeout: int = 30,
) -> List[Dict[str, Any]]:
    """Download paginated pChEMBL bioactivity records for ``target_chembl_id``."""
    records: List[Dict[str, Any]] = []
    offset = 0

    while True:
        params = {
            "target_chembl_id": target_chembl_id,
            "standard_type__in": standard_types,
            "pchembl_value__isnull": "false",
            "limit": page_limit,
            "offset": offset,
        }
        resp = requests.get(f"{CHEMBL_API_BASE}/activity.json", params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("activities", [])
        if not batch:
            break

        records.extend(batch)
        if max_records is not None and len(records) >= max_records:
            records = records[:max_records]
            break

        page_meta = payload.get("page_meta", {})
        if not page_meta.get("next"):
            break
        offset += page_limit

    return records


def standardize_and_deduplicate_activities(raw_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Standardize SMILES via ``chemstore.standardize`` and collapse to unique compounds.

    Per canonical SMILES, preserves the **earliest publication year** (``first_year``)
    so temporal splitting has zero leakage from later re-measurements, along with
    median ``pchembl_value`` and record count.
    """
    rows: List[Dict[str, Any]] = []
    for rec in raw_records:
        raw_smi = rec.get("canonical_smiles")
        pchembl = rec.get("pchembl_value")
        doc_year = rec.get("document_year")
        if not raw_smi or pchembl is None or doc_year is None:
            continue
        try:
            pval = float(pchembl)
            yr = int(doc_year)
        except (TypeError, ValueError):
            continue

        std = standardize_smiles(str(raw_smi))
        if std is None:
            continue

        rows.append(
            {
                "smiles": std.smiles,
                "inchikey": std.inchikey,
                "molecule_chembl_id": str(rec.get("molecule_chembl_id") or ""),
                "pchembl_value": pval,
                "document_year": yr,
                "standard_type": str(rec.get("standard_type") or ""),
                "assay_chembl_id": str(rec.get("assay_chembl_id") or ""),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["smiles", "inchikey", "molecule_chembl_id", "pchembl_value", "first_year", "n_measurements"]
        )

    df = pd.DataFrame(rows)
    grouped = (
        df.sort_values(["smiles", "document_year", "molecule_chembl_id"])
        .groupby("smiles", as_index=False)
        .agg(
            inchikey=("inchikey", "first"),
            molecule_chembl_id=("molecule_chembl_id", "first"),
            pchembl_value=("pchembl_value", "median"),
            first_year=("document_year", "min"),
            n_measurements=("pchembl_value", "count"),
        )
        .sort_values(["first_year", "smiles"])
        .reset_index(drop=True)
    )
    return grouped


def ingest_chembl_target(
    target_chembl_id: str,
    out_dir: Path | str,
    *,
    max_records: Optional[int] = None,
) -> Dict[str, Any]:
    """Download, standardize, and save a ChEMBL target bioactivity parquet + provenance metadata."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    status = fetch_chembl_status()
    raw = fetch_target_activities(target_chembl_id, max_records=max_records)
    df = standardize_and_deduplicate_activities(raw)

    parquet_path = out_path / "bioactivity.parquet"
    df.to_parquet(parquet_path, index=False)

    # Compute deterministic content checksum over sorted canonical SMILES + values
    hasher = hashlib.sha256()
    for smi, val, yr in zip(df["smiles"], df["pchembl_value"], df["first_year"]):
        hasher.update(f"{smi}\t{val:.4f}\t{int(yr)}\n".encode("utf-8"))
    content_sha256 = hasher.hexdigest()

    meta = {
        "target_chembl_id": target_chembl_id,
        "chembl_release": status.get("chembl_db_version", "unknown"),
        "chembl_release_date": status.get("chembl_release_date", "unknown"),
        "licence": CHEMBL_LICENCE,
        "access_date": datetime.now(timezone.utc).date().isoformat(),
        "n_raw_records": len(raw),
        "n_unique_compounds": int(len(df)),
        "year_min": int(df["first_year"].min()) if len(df) else None,
        "year_max": int(df["first_year"].max()) if len(df) else None,
        "sha256": content_sha256,
        "parquet_path": str(parquet_path),
    }
    with open(out_path / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    return meta
