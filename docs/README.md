# Documentation Index

## v2 Engineering Documentation (`docs/v2/`)

- [CHANGELOG-v2.md](v2/CHANGELOG-v2.md) — Phase-by-phase changes and minimal fixes to existing modules.
- [DECISIONS.md](v2/DECISIONS.md) — Architecture Decision Records (ADRs).
- [BLOCKERS.md](v2/BLOCKERS.md) — Recorded blockers and security/audit checks.
- [DATA_PROVENANCE.md](v2/DATA_PROVENANCE.md) — External dataset licences, versions, access dates, and checksums.
- [TRAJECTORY_SCHEMA.md](v2/TRAJECTORY_SCHEMA.md) — Versioned trajectory JSONL/manifest schema and instrumentation API.
- [FAILURE_TAXONOMY.md](v2/FAILURE_TAXONOMY.md) — Agent failure taxonomy, baseline rates, cited excerpts, and Phase 4B before/after remediation results.
- [SEARCH_ARCHITECTURE.md](v2/SEARCH_ARCHITECTURE.md) — ChemStore indexing architecture, C/AVX2 vs. NumPy benchmarks (T0–T3), and unrun T4 sharding design.
- [REPLAY_RESULTS.md](v2/REPLAY_RESULTS.md) — Phase 6 retrospective ChEMBL_37 AKT1 replay (5 seeds, pool + de novo + MMP ablation, threats to validity).
- [DESIGN_RULES.md](v2/DESIGN_RULES.md) — Top mined AKT1 prior-split matched molecular pair design rules with support counts and 95% CIs.
- [MLOPS.md](v2/MLOPS.md) — Phase 7 MLOps lifecycle, versioned registry, drift/AD monitoring thresholds, human-gated retraining runbook, and containerized serving.
- [model_cards/solubility-1.0.0.md](v2/model_cards/solubility-1.0.0.md) and [model_cards/toxicity-1.0.0.md](v2/model_cards/toxicity-1.0.0.md) — Generated production model cards with held-out scaffold metrics and 95% bootstrap CIs.
- [RELEASE_CRITERIA.md](v2/RELEASE_CRITERIA.md) — Phase 8 declared beta release criteria, human-oversight table per agent/model, and re-baselining change protocol.
- [ENGINEERING_NOTES.md](v2/ENGINEERING_NOTES.md) — Concise before/after narrative from v0.1 prototype to v2.0.0 evaluated DMTA system.
- [BUILD_VS_BUY.md](v2/BUILD_VS_BUY.md) — Phase 10.3 empirical comparison of `chemistry-agents v2` vs. `ChemCrow 0.3.24` through the Phase 4 evaluation harness.
- [PAPER_DRAFT.md](v2/PAPER_DRAFT.md) — Phase 10.5 workshop paper draft framing the trajectory harness, failure taxonomy, and retrospective MMP ablation.
- [ROADMAP.md](v2/ROADMAP.md) — Strategic post-v2.0.0 roadmap: where predictive tooling accelerates DMTA and build-vs-buy priorities.

## User & Developer Guides

- [START_HERE.md](START_HERE.md) — Original repository orientation guide.
- [CPU_OPTIMIZATION_GUIDE.md](CPU_OPTIMIZATION_GUIDE.md) — Running models on CPU-only environments.
- [CACHING_GUIDE.md](CACHING_GUIDE.md) and [CACHING_SUMMARY.md](CACHING_SUMMARY.md) — Two-tier memory/SQLite prediction and embedding caching.
- [LLM_AGENT_README.md](LLM_AGENT_README.md) — Original notes on conversational and hybrid agent demos.
- [TOOLS_AND_SIMULATION.md](TOOLS_AND_SIMULATION.md) — PubChem, LAMMPS, and simulation-AI coupling tools.
- [PACKAGE_DISTRIBUTION_GUIDE.md](PACKAGE_DISTRIBUTION_GUIDE.md) and [PYPI_PUBLISHING_GUIDE.md](PYPI_PUBLISHING_GUIDE.md) — Packaging and distribution workflow.
- [CHANGES_SUMMARY.md](CHANGES_SUMMARY.md) — Historical v0.1 change summary.

## Archived Pre-v2 Documents (`docs/legacy/`)

> [!NOTE]
> The documents under `docs/legacy/` predate the v2 evaluation harness and contain unverified benchmark claims. They are preserved for historical reference only and do not represent measured v2 metrics.

- [legacy/V2_IMPLEMENTATION_SUMMARY.md](legacy/V2_IMPLEMENTATION_SUMMARY.md) — Earlier summary of the PubChem/LAMMPS tools PR.
- [legacy/TECHNICAL_REPORT.md](legacy/TECHNICAL_REPORT.md) — Unverified pre-v2 technical report draft.
