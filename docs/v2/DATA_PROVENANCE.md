# Data Provenance

Every external chemical dataset or building-block catalogue fetched or referenced by this repository must be recorded here with its licence, version, access date, fetch script, and checksum before use (Plan Rule 7). Bulk third-party chemical data is never committed to git.

| Dataset / Source | Version / Release | Licence | Access Date | Fetch Script | Checksum (SHA-256) | Notes |
|---|---|---|---|---|---|---|
| ChEMBL AKT1 (`CHEMBL4282`) IC50/Ki bioactivity | `ChEMBL_37` (`2026-05-01`) | CC BY-SA 3.0 | 2026-12-17 | `scripts/download_chembl.py` | `d327ca619c7a284f9e336b0a5170fadfe1c1ae4dcbac67ac7c16bdfe92a256ee` | 6,146 raw records → 3,472 unique standardized compounds (`2000–2025`); bulk parquet gitignored under `data/chembl/akt1/`. |
