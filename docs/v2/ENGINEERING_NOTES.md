# Engineering Notes — From v0.1 Prototype to v2.0.0 Evaluated DMTA System

This note summarizes what `chemistry-agents` originally did, what broke when audited and placed under deterministic evaluation, what was built across Phases 0–8, and what the measured results—including an honest null ablation—actually showed.

---

## 1. What the v0.1 Prototype Actually Did

An initial code-level audit of v0.1 surfaced a common gap in early AI-for-science prototypes: the repository had rich demo scripts and ambitious documentation, but lacked verifiable engineering foundations underneath:

- **Broken packaging and hygiene:** ~35 standalone `.py` scripts lived at the repo root, `.pypirc` (containing placeholder tokens) was tracked in git, `requirements-core.txt` depended on deprecated `rdkit-pypi`, and there was no CI workflow.
- **Silent runtime bugs:** `BaseChemistryAgent` checked `if self.prediction_cache:` (falsy on an empty dict, so in-memory caching never populated); `CachedAgentWrapper` referenced an undefined `BaseAgent`; `DrugDiscoveryAgent` divided `mw / hba` without guarding `hba == 0`; `PredictionCache.get_stats_by_type()` broke whenever `model_name` contained underscores; core imports crashed when optional `torch_geometric`, `seaborn`, or `psutil` were absent.
- **Non-operational ML/agent claims:**
  - `PropertyPredictionAgent._predict_transformer()` pooled raw pretrained ChemBERTa embeddings via `tanh(mean(embedding))` with no trained regression head.
  - `ChemistryLLMAgent` was keyword/template parsing rather than a testable LLM adapter.
  - `DrugDiscoveryAgent.optimize_lead_compound()` returned text advice instead of executing a Design–Make–Test–Analyze (DMTA) loop.
  - `LAMMPSTool` generated a toy single-parameter Lennard-Jones/harmonic script with zero partial charges.
  - No trajectory logging, no model registry or drift monitoring, no indexed chemical search, and no reproducible retrospective validation existed.

---

## 2. What Broke Under Evaluation (Phase 4 Baseline)

Rather than tuning blindly, we instrumented all agent/tool calls first (Phase 1: crash-safe append-only `trajectory.jsonl` + `manifest.json`) and built a deterministic evaluation harness (Phase 4) with a 10-category failure taxonomy (`docs/v2/FAILURE_TAXONOMY.md`) and a 120-query specialist routing benchmark (`data/evals/routing_v1.jsonl` with canary string).

Running the unmodified specialist router (`IntelligentChemBERTaAgent.detect_task_type`) against `routing_v1.jsonl` immediately uncovered **3 real defects**, yielding **`74.17%` accuracy (89/120)**:

1. **Case-sensitivity mismatch:** `task_patterns` contained mixed-case literals (`"logS"`, `"LD50"`, `"IC50"`, `"EC50"`) matched against `query.lower()`, making them dead code.
2. **Substring collisions:** Unanchored `"active"` matched `"reactive"` in toxicity/reactivity queries.
3. **Domain vocabulary gaps:** Common medicinal-chemistry terms (`pIC50`, `Ki`, `hERG`, `AMES`, `microsomal`, `aqueous`) fell through to default routing.

Fixing those three defects in Phase 4B lifted regression accuracy on `routing_v1.jsonl` from **`74.17%` → `100.0%` (120/120)** (explicitly documented as a regression set rather than blind OOD generalization).

---

## 3. What Was Rebuilt (Phases 0–8)

| Layer | Key Modules | Design Principle |
|---|---|---|
| **Hygiene & CI (Phase 0)** | `pyproject.toml`, `.github/workflows/ci.yml` | CPU-only, offline, zero-API-key CI across Python 3.10 & 3.12; all legacy bugs fixed with minimal targeted diffs. |
| **Telemetry (Phase 1)** | `telemetry/{schema,chem,recorder,instrument}.py` | Append-only JSONL + atomic `manifest.json`; recursive idempotent `wrap_agent()` without rewriting legacy agent classes. |
| **Designers & Surrogates (Phases 2 & 2.5)** | `design/`, `llm/client.py`, `models/qsar_surrogate.py` | Strict separation between `route_backed` synthesis (`SynthesizableDesigner` over 10 RDKit reactions) and `score_estimated` SA heuristics; deterministic `QSARSurrogateAgent` with Bemis–Murcko scaffold splits, temporal splits, tree uncertainty, and Tanimoto AD. |
| **Closed DMTA Loop (Phase 3)** | `loop/{config,objectives,orchestrator,report,cli}.py` | Multi-objective desirability, hard constraints, exact recursive-slicing Pareto hypervolume, `scorer_hash()`, budget stops, and human-in-the-loop `gated` review mode. |
| **Eval Harness & Release Gate (Phases 4 & 8)** | `evals/{checks,taxonomy,routing_eval,runner,gate}.py`, `configs/release_criteria.yaml` | 9 CI-enforced beta criteria grounded in measured baselines; PR comment summaries + nightly trend history. |
| **Chemical Search (Phase 5)** | `chemstore/{standardize,ingest,fpstore,_tanimoto.c,tanimoto,substructure,vectorstore,query}.py` | Packed 256 B/mol fingerprints with `np.memmap`, optional C/AVX2 top-k min-heap kernel (69–97× over NumPy, portable fallback in CI), RDKit `SubstructLibrary`, HNSW vector search, and unrun T4 `10^9+` sharding design. |
| **Retrospective Replay & MMP Mining (Phase 6)** | `evals/replay/`, `knowledge/{mmp_mine,rules,export}.py` | Live `ChEMBL_37` AKT1 (`CHEMBL4282`, 3,472 unique standardized compounds, split year 2015), 5-seed active-learning + de novo replay against 3 baselines, and strict prior-only (`<= 2015`) MMP rule extraction exported back to Phase 2. |
| **MLOps Lifecycle (Phase 7)** | `mlops/{registry,pipeline,model_card,monitoring,retrain,serve}.py`, `Dockerfile` | Versioned registry + MLflow mirror, reproducible scaffold pipelines, generated model cards (`solubility@1.0.0`, `toxicity@1.0.0`), PSI + scaffold + ChemStore AD monitoring, human-gated retraining PRs (never auto-promotes), and containerized FastAPI serving. |

---

## 4. Before / After Summary & Honest Negative Result

| Dimension | v0.1 Prototype | v2.0.0 Measured |
|---|---|---|
| CI & test suite (CPU, offline) | None; multiple import & logic crashes | Python 3.10/3.12 CI + Docker smoke; `216 passed, 2 skipped`, `0` ruff errors |
| Specialist query routing (`routing_v1.jsonl`) | `74.17%` (89/120; 3 logic bugs) | `100.0%` (120/120 regression gate) |
| DMTA trajectory checks & determinism | None (advisory text only) | `100.0%` SMILES validity, tool fidelity, budget honesty, route integrity; deterministic pass |
| Similarity search (`10^4` / `10^6` / `10^7` top-100) | In-memory Python list scan | `0.140 / 12.252 / 131.911 ms` C/AVX2 (`69–97×` vs NumPy); `1.000` HNSW recall@100 at T0 |
| Retrospective AKT1 (`ChEMBL_37`, 5 seeds, pool 100/738) | Unvalidated | `dmta_ucb_agent` `92.0 ± 1.4%` active recall (`1.581×` EF) vs `baseline_random` `59.4 ± 6.0%` (`1.023×` EF) |
| Model lifecycle & governance | Unversioned paths; untrained transformer head | 2 scaffold-split models registered + carded (`solubility R²=0.8398`, `toxicity ROC-AUC=0.9868`), PSI/AD monitoring, human-merge promotion only |

### What Did Not Improve: The De Novo Mined-MMP Ablation

Mining matched molecular pairs strictly from `<= 2015` AKT1 prior records yielded 1,852 MMPs and 30 ranked design rules (`docs/v2/DESIGN_RULES.md`). However, feeding those 30 mined transforms into the de novo replay loop produced a **null result**: nearest-neighbor active recovery (`Tc >= 0.70`) was **`0.3428 ± 0.0103` with mined MMPs vs. `0.3426 ± 0.0098` without** (and in pool replay, iterative UCB `92.0 ± 1.4%` roughly tied static greedy `92.6 ± 1.1%` and prior-NN `92.0%` because AKT1 post-2015 series are closely congeneric with pre-2015 chemotypes).

Reporting null results alongside wins is the entire point of a retrospective harness: generic single-cut R-group swaps without scaffold-conditional context rarely outperform a broad hand-curated transform library on congeneric series, and iterative active learning adds most value when exploring scaffold hops rather than dense follow-on SAR.
