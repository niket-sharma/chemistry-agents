# Architecture Decision Records (ADRs)

Short entries documenting non-obvious design choices in v2.

## ADR-001: Python >=3.10 and `rdkit` over `rdkit-pypi`
- **Date:** 2026-12-16
- **Context:** `pyproject.toml` listed Python `>=3.8` with exact pinned versions (`torch==2.4.0`, `rdkit==2024.3.3`) while `requirements-core.txt` and `setup.py` specified `rdkit-pypi`, which is unmaintained and lacks wheels on modern Python versions.
- **Decision:** Standardize on Python `>=3.10` (CI matrix `3.10` and `3.12`), replace `rdkit-pypi` with `rdkit`, and use compatible `>=` ranges in `pyproject.toml`.
- **Consequence:** Clean CPU installs on Python 3.10–3.12 via `pip` and `uv` without version deadlocks when adding v2 extras.

## ADR-002: Single source of package metadata in `pyproject.toml`
- **Date:** 2026-12-16
- **Context:** `setup.py` and `pyproject.toml` had drifted dependencies and metadata.
- **Decision:** Keep all package metadata in `pyproject.toml` and reduce `setup.py` to a minimal shim reserved exclusively for Phase 5's optional C extension (`_tanimoto.c`).
- **Consequence:** No metadata drift; optional C compilation remains easy to hook in Phase 5.

## ADR-003: Blocking-only `ruff` rules on legacy modules in Phase 0
- **Date:** 2026-12-16
- **Context:** Legacy modules contain dozens of unused imports; refactoring all existing agents would violate Plan Rule 3 ("Do not rewrite working code").
- **Decision:** Configure `[tool.ruff.lint]` with blocking syntax/undefined-name checks (`E9, F63, F7, F82`) repository-wide in Phase 0, and enforce stricter style/import hygiene on all newly added v2 packages.
- **Consequence:** CI immediately catches real breakage while keeping Phase 0 diffs minimal and reviewable.

## ADR-004: Reproducible QSAR surrogates (Phase 2.5) and LLM adapter before DMTA/Replay
- **Date:** 2026-12-16
- **Context:** Pre-v2 audit confirmed `PropertyPredictionAgent._predict_transformer()` outputs `tanh(mean(embedding))` with no trained head and `ChemistryLLMAgent` makes no live LLM calls.
- **Decision:** Introduce a deterministic Morgan-FP QSAR surrogate (`BaseChemistryAgent` subclass supporting scaffold and temporal splits) and a minimal `LLMClient` adapter (with deterministic offline mock) in Phase 2/2.5 before running Phase 3 DMTA loops and Phase 6 retrospective replays.
- **Consequence:** Closed-loop DMTA and time-split replay run against real, calibrated, non-leaky predictors rather than placeholder outputs.

## ADR-005: Single retrospective target (AKT1, `CHEMBL4282`) and `split_year = 2015`
- **Date:** 2026-12-17
- **Context:** Phase 6 specifies picking one deep-SAR target (AKT1 or DRD2) with a defensible temporal split.
- **Decision:** Selected AKT1 (`CHEMBL4282`, 3,472 unique standardized compounds across 2000–2025 in `ChEMBL_37`) with `split_year = 2015` (2,734 prior compounds / 1,351 actives; 738 held-out 2016–2025 future compounds / 430 actives).
- **Consequence:** Balanced 10-year held-out horizon with sufficient prior density for both time-split QSAR training and single-cut MMP mining, reproducible in ~2–3 minutes on CPU.

## ADR-006: Package name `del_analysis` for Appendix D DEL module
- **Date:** 2026-12-17
- **Context:** Appendix D of the v2 plan sketches `src/chemistry_agents/del/`, but `del` is a reserved Python keyword (`import chemistry_agents.del` is a `SyntaxError`).
- **Decision:** Name the package `src/chemistry_agents/del_analysis/` containing `synthon.py`, `counts.py`, `ml.py`, and `hits.py`.
- **Consequence:** Clean standard Python imports while keeping the module self-contained and matching the four-module layout specified in Appendix D.
