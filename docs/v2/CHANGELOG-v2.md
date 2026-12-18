# Chemistry Agents v2 Changelog

All changes made during the v2 implementation, including every minimal edit to pre-existing modules (per Rule 3 of the implementation plan).

## Post-`v2.0.0` Completion — Phase 5 T3, Phase 9 Dashboard, Phase 10.3/10.5, and Appendix D DEL (`main`)

### Added
- **Phase 5 T3 (`10^8` memmap) & `10^4` idempotence:** Executed `benchmarks/chemstore/run_benchmarks.py --workers 6 --include-t3` (`23.84 GiB` `np.memmap`, built in `42.98 s`, `32.49 s` p50 / `33.53 s` p95 disk-bound scan without OOM; T0–T2 C/AVX2 speedup `79.5–111.0×`), updated `docs/v2/SEARCH_ARCHITECTURE.md`, and added `@pytest.mark.slow` 10,000-molecule standardization idempotence test in `tests/test_chemstore.py`.
- **Phase 9 Static Dashboard (`dashboard/`):** Zero-backend TypeScript + React (Vite) SPA reading 7 committed real JSON artifacts exported by `scripts/export_dashboard_data.py` (`runs.json`, `eval_summary.json`, `replay.json`, `chemstore.json`, `mlops.json`, `gate.json`, `history.json`), with all 9 views (run list, cycle timeline, Pareto-front movement, failure taxonomy, routing confusion matrix, ChEMBL replay & MMP ablation, ChemStore tier benchmarks, MLOps registry & drift monitor, and nightly trend charts) plus `.github/workflows/dashboard.yml` for CI build and GitHub Pages deployment.
- **Phase 10.3 Build-vs-Buy (`docs/v2/BUILD_VS_BUY.md`):** Reproducible head-to-head offline Phase 4 harness comparison (`benchmarks/build_vs_buy/run_chemcrow_comparison.py`, `benchmarks/build_vs_buy/results.json`) against `ChemCrow 0.3.24`, documenting setup friction (Python `<3.12`, undeclared `paperscraper` & `pkg_resources` blockers, 187 pkgs / 1.1 GB), ChemCrow's `.`-delimiter salt bug on `MolSimilarity`, `FuncGroups` over-matching on aspirin, and ChemCrow's strengths (`ControlChemCheck`, literature/IBM RXN connectors).
- **Phase 10.5 Workshop Paper Draft (`docs/v2/PAPER_DRAFT.md`):** Workshop-length draft framing the trajectory evaluation harness, empirical failure taxonomy, and retrospective AKT1 mined-MMP ablation using exclusively verified repository metrics.
- **Appendix D DEL Analysis (`src/chemistry_agents/del_analysis/`):** Lazy multi-cycle DEL representation (`synthon.py`, spanning `10^9` virtual products without materialization), Negative Binomial dispersion count enrichment & ground-truth simulator (`counts.py`), additive + pairwise interaction synthon models with exact factorized lazy scoring over `>= 10^8`–`10^9` products (`ml.py`: `10^9` scored in `1.56 ms` evaluating 440 candidates, `100%` planted synthon recovery), and route-backed + `chemstore`-diversified off-DNA hit selection (`hits.py`), covered by `tests/test_del_analysis.py` and documented in ADR-006 (`docs/v2/DECISIONS.md`).

### Minimal fixes to pre-existing modules (CI hardening)
- `src/chemistry_agents/models/transformer_model.py`, `src/chemistry_agents/models/__init__.py`, `src/chemistry_agents/utils/__init__.py`, `src/chemistry_agents/__init__.py`: guarded optional `transformers` imports so minimal CPU serving containers (`Dockerfile`) run `mlops.pipeline` and `mlops.serve` without requiring `transformers`.
- `.github/workflows/dashboard.yml`: added `actions/configure-pages@v5` (`enablement: true`) before `upload-pages-artifact@v3` to auto-enable GitHub Pages for GitHub Actions deployments.

## Phase 10 — `v2.0.0` write-up and release (`main`, tag `v2.0.0`)

### Added
- `docs/v2/ENGINEERING_NOTES.md`: concise before/after engineering narrative summarizing v0.1 prototype gaps, Phase 4 baseline defects, Phases 0–8 architecture, measured metrics, and honest null result on the de novo mined-MMP ablation.
- `docs/v2/ROADMAP.md`: one-page strategic roadmap covering DMTA leverage points, build-vs-buy recommendations, and deferred post-`v2.0.0` items (Phase 9 dashboard, Phase 10.3 external agent comparison, Phase 10.5 workshop paper, Appendix D DEL module).

### Updated
- `README.md`: finalized v2.0.0 architecture diagram, complete verified results table (zero `TBD`s), verified CPU offline quickstart, full repository layout, and honest scope limitations.
- `pyproject.toml` and `src/chemistry_agents/__init__.py`: bumped package version `0.1.0` -> `2.0.0`.
- `docs/README.md`: linked `ENGINEERING_NOTES.md` and `ROADMAP.md`.

## Phase 8 — Release criteria and regression gates (`main`)

### Added
- `data/evals/smoke/dmta_smoke.yaml`: fast 2-cycle deterministic DMTA smoke config (~3s on CPU, offline, `$0.00`).
- `configs/release_criteria.yaml`: declared beta release thresholds, each traced to measured Phase 4–7 baselines (SMILES validity `>= 0.99`, tool fidelity `== 1.0`, budget honesty `== 1.0`, route integrity `== 1.0`, routing accuracy `>= 0.95`, determinism `pass`, loop cost `<= $0.10`, ChemStore T0 p95 `<= 1.0 ms` C / `<= 45.0 ms` NumPy CI, and required production model cards).
- `src/chemistry_agents/evals/gate.py`: executable release-criteria gate (`python -m chemistry_agents.evals.gate`) emitting `gate_report.json` and `gate_summary.md` and exiting non-zero with per-criterion failure messages on any regression.
- `.github/workflows/evals.yml`: PR/push smoke release gate with automated PR summary comment + nightly fuller evaluation & trend history workflow (`eval_results/history/YYYY-MM-DD/`).
- `docs/v2/RELEASE_CRITERIA.md`: beta criteria, explicit scope boundaries, per-agent/per-model human-oversight matrix, and re-baselining Change Protocol.
- `tests/test_release_gate.py`: verifies clean pass (9/9 criteria, exit 0) and proves regression blocking on deliberately degraded metrics and injected non-deterministic scorers (exit 1 with readable failure reasons).

### Existing modules modified
- None.

## Phase 7 — MLOps and model lifecycle (`main`)

### Added
- `src/chemistry_agents/mlops/`:
  - `registry.py`: local-first versioned `ModelRegistry` with MLflow tracking mirror (`sqlite:///` or local file store via `MLFLOW_TRACKING_URI`), `model@stage` / `model@version` resolution, backward-compatible path loading, and hard gate rejecting `production` promotion without a model card.
  - `pipeline.py`: deterministic end-to-end Bemis–Murcko scaffold-split training pipeline (`python -m chemistry_agents.mlops.pipeline`) using `ModelEvaluator` + 200-sample bootstrap 95% CIs and training reference snapshot generation.
  - `model_card.py`: Markdown model card generator (`docs/v2/model_cards/<model>-<version>.md`).
  - `monitoring.py`: `ModelMonitor` computing prediction PSI, descriptor PSI (MW/LogP/TPSA), novel scaffold rate, alert records, and per-call `chemstore` Tanimoto applicability domain with gated `low_confidence_warning`.
  - `retrain.py`: human-gated retraining candidate builder emitting Markdown metric-diff PR bodies (`auto_promoted=False`, never mutates live production).
  - `serve.py`: minimal FastAPI `/health` and `/predict` service for registered predictors.
- `configs/monitoring.yaml`, `configs/pipelines/{solubility.yaml,toxicity.yaml}`.
- `docs/v2/MLOPS.md` and generated model cards `docs/v2/model_cards/{solubility-1.0.0.md,toxicity-1.0.0.md}` (reproducible from `--seed 0`: solubility `RMSE=0.2770`, `R²=0.8398`; toxicity `ROC-AUC=0.9868`, `F1=0.9342`).
- `Dockerfile` (CPU-only FastAPI predictor image) and `.github/workflows/retrain.yml` (weekly dry-run cron + `workflow_dispatch`, human-gated PR only).
- `tests/test_mlops.py` (reproducibility, registry round-trip & card gate, drift/AD detection, non-promoting retrain, FastAPI `/health` & `/predict`).

### Existing modules modified
- `.gitignore`: anchored `/models/` to repo root so `src/chemistry_agents/models/qsar_surrogate.py` is tracked while runtime `models/registry/` artifacts remain ignored.
- `src/chemistry_agents/models/qsar_surrogate.py`: added to git tracking and updated `QSARSurrogateAgent.load_model()` to transparently resolve `model_name@stage` registry specs via `ModelRegistry` while preserving direct filesystem path loading.
- `.github/workflows/ci.yml`: added `mlflow-skinny fastapi uvicorn httpx` to CI test job and added `docker-smoke` job building `Dockerfile` and hitting `/health` and `/predict`.

## Phase 6 — Retrospective ChEMBL replay & medchem knowledge extraction (`main`)

### Added
- `src/chemistry_agents/evals/replay/`:
  - `chembl_ingest.py` & `scripts/download_chembl.py`: ChEMBL REST API fetcher (`ChEMBL_37`, CC BY-SA 3.0), `chemstore.standardize` standardization, earliest-year deduplication, and SHA-256 provenance tracking.
  - `timesplit.py`: strict non-overlapping temporal split (`first_year <= split_year` vs `>`).
  - `baselines.py`: pool and de novo baselines (random, static/hill-climb property-greedy, and `chemstore` prior nearest neighbors) reusing `MetricsCalculator.calculate_enrichment_factor`.
  - `replay.py` & `scripts/run_phase6_replay.py`: 5-seed pool active-learning DMTA replay + de novo replay + time-split mined-MMP ablation.
- `src/chemistry_agents/knowledge/`:
  - `mmp_mine.py`: RDKit `rdMMPA.FragmentMol` single-cut MMP miner computing support, mean Δ, std, 95% CI, and scaffold context.
  - `rules.py` & `export.py`: ranked medchem design rules exported back into Phase 2 `transforms.yaml` format and Markdown (`docs/v2/DESIGN_RULES.md`).
- `benchmarks/replay/akt1_results.json`, `benchmarks/replay/akt1_mined_transforms.yaml`, `docs/v2/REPLAY_RESULTS.md`, `docs/v2/DESIGN_RULES.md`, and `tests/test_phase6_replay_and_knowledge.py`.

### Existing modules modified
- `src/chemistry_agents/models/qsar_surrogate.py`: set `max_features="sqrt"` on `RandomForestRegressor` (standard for 2048-bit Morgan fingerprints; ~40× faster fit with comparable/better generalization).

## Phase 5 — Chemical search and analytics at scale (`main`)

### Added
- `src/chemistry_agents/chemstore/`:
  - `standardize.py`: deterministic, idempotent RDKit molecular standardization (largest organic fragment, salt stripping, neutralization, optional tautomer canonicalization, canonical SMILES + InChIKey).
  - `distributed.py`: `ChunkExecutor` (single-process for CI, `ProcessPoolExecutor` locally, optional guarded Dask backend).
  - `ingest.py`: streaming, resumable chunked SMILES/CSV/TSV/SDF ingestion to Snappy Parquet shards (with JSONL fallback) and SHA-256 provenance manifest.
  - `fpstore.py`: packed 2048-bit Morgan fingerprint store (`256 B/mol`, `uint64[32]`) with `np.memmap` support and Parquet sidecar.
  - `_tanimoto.c` & `tanimoto.py`: zero-copy C Tanimoto top-k min-heap kernel (GIL-released, `__builtin_popcountll` + optional AVX2 SIMD nibble-LUT popcount) with chunked NumPy fallback; measured **69–97× speedup** over NumPy at T0–T2.
  - `substructure.py`: RDKit `SubstructLibrary` (`CachedTrustedSmilesMolHolder` + `PatternHolder`) reporting prescreen selectivity.
  - `vectorstore.py`: `HNSWVectorStore` (`hnswlib` cosine ANN with exact NumPy fallback and `measure_recall_at_k()`).
  - `query.py`: unified `ChemStore.search(query, mode={similarity, substructure, embedding}, k, threshold, filters)`.
- `src/chemistry_agents/tools/chemstore_tool.py`: traced, strictly offline `ChemStoreTool`.
- `scripts/build_index.py`: resumable index builder CLI.
- `benchmarks/chemstore/run_benchmarks.py` & `benchmarks/chemstore/results.json`: reproducible T0/T1/T2 benchmarks (plus opt-in T3).
- `docs/v2/SEARCH_ARCHITECTURE.md`: architecture, hardware specs, measured T0–T2 numbers, and unrun T4 sharding design + cloud cost estimate.
- `tests/test_chemstore.py`: standardization idempotence (>1,000 molecules), C vs NumPy 10k exact agreement + fallback test, substructure + prescreen selectivity, HNSW `recall@100 >= 0.95` on 10k, offline `ChemStoreTool` socket-blocked test, and DMTA wiring test.

### Existing modules modified
- `setup.py`: added optional `OptionalBuildExt` building `chemistry_agents.chemstore._tanimoto` (portable `-O3` default, `-march=native` opt-in via `CHEMISTRY_AGENTS_NATIVE=1`, degrades cleanly to NumPy fallback on compile failure or `CHEMISTRY_AGENTS_NO_C_EXT=1`).
- `src/chemistry_agents/tools/__init__.py`: exported `ChemStoreTool`.
- `src/chemistry_agents/loop/orchestrator.py`: added optional `chemstore` novelty filter in `design` and SAR neighbor lookup in `analyze`.

## Phase 4 & 4B — Agent-level evaluation harness and remediation (`main`)

### Added
- `src/chemistry_agents/evals/taxonomy.py`: 10-category failure taxonomy (`invalid_generation`, `hallucinated_property`, `ignored_constraint`, `premature_convergence`, `budget_exhaustion`, `tool_error`, `routing_error`, `scorer_mismatch`, `route_break`, `nondeterminism`), `CheckFailure`, `CheckResult`, and `aggregate_taxonomy()`.
- `src/chemistry_agents/evals/checks.py`: deterministic trajectory checks (`smiles_validity`, `tool_argument_fidelity`, `tool_errors`, `scorer_identity`, `constraint_respect`, `budget_honesty`, `no_phantom_properties`, `route_integrity`, `convergence_and_budget`, `determinism`) reporting offending `step_index` pointers.
- `src/chemistry_agents/evals/routing_eval.py` and `data/evals/routing_v1.jsonl`: 120-query balanced routing benchmark (with canary string `CANARY:chemistry-agents-routing-eval-v1-do-not-train`) computing accuracy, per-class P/R/F1, and confusion matrix.
- `src/chemistry_agents/evals/runner.py` & `run.py`: CLI `python -m chemistry_agents.evals.run --runs ... --out ...` emitting `summary.json` and `summary.md`, exiting non-zero and printing failing `step_index` on any failed check.
- `docs/v2/FAILURE_TAXONOMY.md`: baseline Phase 4 failure rates, cited trajectory/routing excerpts, root-cause analysis, and Phase 4B before/after comparison.
- `tests/test_evals.py`: clean + sabotaged trajectory tests covering all checks, CLI exit codes, and routing eval.

### Existing modules modified (Phase 4B remediation)
- `src/chemistry_agents/agents/intelligent_chemberta_agent.py`: fixed case-sensitivity bug in `task_patterns` (`logS`/`LD50`/`IC50`/`EC50` never matched `query.lower()`), replaced bare substring matching with word-boundary regex (eliminating false positives like `active` inside `reactive`), and expanded medicinal-chemistry/ADMET domain vocabulary; routing regression accuracy on `routing_v1.jsonl` (n=120) improved from 74.17% (89/120) to 100.0% (120/120).

## Phase 3 — DMTA loop orchestrator (`main`)

### Added
- `src/chemistry_agents/loop/config.py`: `ObjectiveSpec`, `DMTAConfig`, YAML loader, and deterministic `config_hash()`.
- `src/chemistry_agents/loop/objectives.py`: desirability scaling (`maximize`/`minimize`/`range`), weighted geometric-mean aggregate, hard-constraint validation, Pareto non-dominated front extraction, exact recursive-slicing dominated hypervolume, and `scorer_hash()`.
- `src/chemistry_agents/loop/orchestrator.py`: `DMTALoop`, `CompoundRecord`, `CycleSummary`, `LoopResult`, built-in offline RDKit property calculators, optional RDKit ETKDGv3 + MMFF94 3D strain validation, `DrugDiscoveryAgent.optimize_lead_compound` strategy-prior wiring, and first-class gated human-in-the-loop review (`review_request.json` / `review_decision.json`).
- `src/chemistry_agents/loop/report.py`: per-run `report.md` and `report.json` with cycle-by-cycle hypervolume movement, per-transform SAR attribution, full provenance chains, and separated `route_backed` vs `score_estimated` synthesizability reporting.
- `src/chemistry_agents/loop/cli.py`: `python -m chemistry_agents.loop.cli --config ... --seed ...`.
- `configs/dmta/akt1.yaml` and `configs/dmta/drd2.yaml`.
- `tests/test_loop.py`: hypervolume monotonicity, determinism, gated review block/resume/stop, `DrugDiscoveryAgent` strategy-prior wiring, hard-constraint enforcement, and AKT1/DRD2 CLI tests.

### Existing modules modified
- None.

## Phase 2 & 2.5 — Design arm, LLM adapter, and QSAR surrogate (`main`)

### Added
- `src/chemistry_agents/llm/client.py`: `LLMClient` protocol, deterministic `MockLLMClient`, and guarded `OpenAICompatibleClient` (default `temperature=0.0`, prompt/response SHA-256 hashing into `TrajectoryRecorder`).
- `src/chemistry_agents/data/transforms.yaml`: 39 curated RDKit reaction-SMARTS medicinal-chemistry transforms (halogen scans, alkyl/polar walks, aza-scans, acid/ester/ether bioisosteres, R-group swaps, ring-size changes).
- `src/chemistry_agents/data/reactions.yaml`: 10 robust two-component medicinal-chemistry reaction SMARTS with monofunctional building-block filters.
- `src/chemistry_agents/design/`:
  - `base.py`: `Designer` ABC (auto-instrumented as `Step(kind="design")`), `Proposal`, `SynthesisRoute`, `DesignConstraints`, `DesignBatchStats`.
  - `filters.py`: validity, novelty, RDKit PAINS + Brenk/REOS alerts, and physicochemical property-window filter with explicit rejection accounting.
  - `feasibility.py`: SA score (`sascorer` + deterministic fallback), `verify_route()` re-enumeration check, and `assess_feasibility()` strictly separating `route_backed` vs `score_estimated` evidence.
  - `rdkit_transforms.py`: `RDKitTransformDesigner` with strategy-tag prioritization.
  - `synthesizable.py`: `BuildingBlockCatalogue` (including deterministic toy catalogue) and `SynthesizableDesigner` enumerating route-backed products by construction.
  - `llm_designer.py`: constrained `LLMDesigner` recording every rejected SMILES as `invalid_generation`.
  - `mmp.py`: `MMPDesigner` / `MinedMMPTransform` scaffold for Phase 6 mined knowledge.
  - `reinvent_designer.py`: optional guarded REINVENT 4 shim (CI passes without it).
- `src/chemistry_agents/models/qsar_surrogate.py`: deterministic Morgan-FP + RDKit descriptor `QSARSurrogateAgent` (`BaseChemistryAgent` subclass) with ensemble uncertainty, Tanimoto applicability domain, `scaffold_split()`, `temporal_split()`, and joblib save/load.
- `tests/test_design.py` and `tests/test_qsar_surrogate.py`.

### Existing modules modified
- `src/chemistry_agents/models/__init__.py`: exported `QSARSurrogateAgent`, `QSARSurrogateConfig`, `scaffold_split`, `temporal_split`.

## Phase 1 — Trajectory instrumentation (`v2/phase-1-telemetry`)

### Added
- `src/chemistry_agents/telemetry/schema.py`: versioned (`SCHEMA_VERSION = "1.0"`) `ToolCall`, `Step`, and `RunManifest` dataclasses with bounded JSON serialization (`summarize_value`).
- `src/chemistry_agents/telemetry/chem.py`: `canonical()`, `is_valid_smiles()`, and `inchikey()` RDKit identity primitives with suppressed stderr noise.
- `src/chemistry_agents/telemetry/recorder.py`: crash-safe append-only `TrajectoryRecorder` (`start_run`, `step`, `record_tool_call`, `finish_run`), `ContextVar` active recorder lookup, and `load_trajectory()`.
- `src/chemistry_agents/telemetry/instrument.py`: `@traced_tool` decorator and idempotent recursive `wrap_agent()` covering `BaseChemistryAgent`, `PubChemTool`, `LAMMPSTool`, `SimulationAICoupler`, and `DomainSpecificChemistryAgent` without modifying `agents/` or `tools/`.
- `docs/v2/TRAJECTORY_SCHEMA.md`: complete schema and instrumentation specification.
- `tests/test_telemetry.py`: round-trip, crash-resilience, canonical SMILES, real `UnitOperationsAgent` run, recursive `DrugDiscoveryAgent` wrapping, tool wrapping, and decorator tests.

### Existing modules modified
- None (`git diff --stat v2-main -- src/chemistry_agents/agents src/chemistry_agents/tools` is empty).

## Phase 0 — Hygiene and CI baseline (`v2/phase-0-hygiene-ci`)

### Repository organization
- Flattened repo root from ~35 Python scripts to 1 (`setup.py`):
  - Moved interactive/demo scripts to `scripts/demos/`.
  - Moved training, benchmarking, dataset, and packaging scripts to `scripts/`.
  - Moved standalone root `test_*.py` and `quick_test.py` scripts to `tests/legacy/`.
  - Moved markdown guides to `docs/` and archived pre-v2 reports (`V2_IMPLEMENTATION_SUMMARY.md`, `TECHNICAL_REPORT.md`) under `docs/legacy/`.
  - Added `docs/README.md` and `docs/v2/` scaffolding (`CHANGELOG-v2.md`, `DECISIONS.md`, `BLOCKERS.md`, `DATA_PROVENANCE.md`).
- Removed tracked `.pypirc` (verified via `git log -p -- .pypirc` that only placeholder tokens were ever committed) and added `.pypirc` to `.gitignore`.
- Updated `.gitignore` to ignore bulk data directories (`data/chembl/`, `data/index/`, `data/raw/`, `data/processed/`, `data/building_blocks/`, `runs/`) without ignoring tracked evaluation fixtures under `data/evals/`.
- Rewrote `README.md` with accurate clone URL, architecture diagram, honest `TBD` results table, and explicit current limitations.
- Added `.github/workflows/ci.yml` testing Python 3.10 and 3.12 on CPU with `ruff` and `pytest`.

### Packaging and configuration
- `requirements-core.txt`: replaced deprecated `rdkit-pypi>=2022.3.0` with `rdkit>=2023.9.1`.
- `pyproject.toml`: updated `requires-python = ">=3.10"`, relaxed exact `==` pins to compatible `>=` ranges, added v2 optional extras (`evals`, `replay`, `chemstore`, `mlops`, `llm`, `reinvent`), configured `[tool.ruff]` and `[tool.pytest.ini_options]` markers/norecursedirs, and fixed `[project.urls]`.
- `setup.py`: reduced to minimal `setuptools.setup()` delegating metadata to `pyproject.toml`.

### Minimal fixes to pre-existing code and tests
- `src/chemistry_agents/__init__.py`: replaced unconditional `print()` on import with `logging.getLogger(__name__).debug()`.
- `src/chemistry_agents/models/__init__.py`: guarded optional `GraphNeuralNetwork` (`torch_geometric`) import so core imports succeed on CPU-only installs without `torch_geometric`.
- `src/chemistry_agents/agents/base_agent.py`: fixed truthiness bug (`if self.prediction_cache:` -> `if self.prediction_cache is not None:`) that prevented an empty dict cache from ever storing entries.
- `src/chemistry_agents/agents/cached_agent_wrapper.py`: fixed broken `BaseAgent` references -> `BaseChemistryAgent`.
- `src/chemistry_agents/agents/drug_discovery_agent.py`: guarded `hba > 0` before `mw / hba` in Ghose filter and changed `if solubility_pred` -> `if solubility_pred is not None`.
- `src/chemistry_agents/utils/evaluation.py`: removed unused module-level `matplotlib.pyplot` and `seaborn` imports so core imports do not require `seaborn`.
- `src/chemistry_agents/utils/model_hub.py`: replaced undefined `pd.Timestamp.now()` with `datetime.now().isoformat()`.
- `src/chemistry_agents/utils/performance_profiler.py`: guarded optional `psutil` import with `resource.getrusage` fallback.
- `src/chemistry_agents/utils/prediction_cache.py`: fixed `get_stats_by_type()` to read `prediction_type` from entry metadata (fixes bug when `model_name` contains underscores).
- `src/chemistry_agents/utils/api_integration.py`: updated Colab snippet (`yourusername` -> `niket-sharma`, `rdkit-pypi` -> `rdkit`) and handled dict responses in `APIModelWrapper.predict()`.
- `scripts/fine_tune_transformer.py`: imported `AdamW` from `torch.optim` (removed in `transformers>=5`).
- `tests/`: fixed syntax error in `test_cache_system.py:407`, updated moved guide paths in `test_basic_structure.py` and `test_minimal.py`, removed stale `conftest.py.bak` assertion, fixed `google.colab` and `MolecularPropertyPredictor` mock targets, and isolated `HUGGINGFACE_API_KEY` env checks.
