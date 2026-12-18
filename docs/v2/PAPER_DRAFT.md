# Evaluating Agentic DMTA Systems: A Deterministic Trajectory Harness, Empirical Failure Taxonomy, and Retrospective Mined-Knowledge Ablation

*Workshop Paper Draft (Target Venues: NeurIPS / ICML AI4Science, ICLR Machine Learning for Drug Discovery — Phase 10.5)*
*Repository: `github.com/niket-sharma/chemistry-agents` (`v2.0.0`)*

---

## Abstract

Agentic AI systems for small-molecule Design–Make–Test–Analyze (DMTA) discovery are frequently evaluated only on predictor-level regression metrics (RMSE, $R^2$, ROC-AUC) or cherry-picked qualitative transcripts. Such evaluations miss agent-level failure modes—misrouted specialist tools, malformed SMILES, unverified synthetic routes, silent budget overruns, and salt-delimiter collisions—and rarely test whether iterative design loops or mined medicinal-chemistry rules improve retrospective hit finding over simple baselines. We present an open-source, offline-reproducible **evaluation harness and 10-category failure taxonomy** for agentic DMTA workflows, built on crash-safe append-only trajectory instrumentation and enforced as a CI release gate. Applying the harness to an existing multi-agent chemistry prototype (`chemistry-agents`) and to an external open chemistry agent (`ChemCrow 0.3.24`) immediately surfaces concrete, reproducible defects: three routing defects reducing specialist query accuracy to `74.17%` (`89/120`, remediated to `100.0%` on the regression suite), a SMILES salt-delimiter bug in `ChemCrow.MolSimilarity`, and packaging/offline-execution blockers. We further evaluate closed-loop DMTA and time-split matched molecular pair (MMP) knowledge extraction on a strict temporal split (`split_year = 2015`) of `ChEMBL_37` AKT1 (`CHEMBL4282`, 3,472 unique standardized compounds, 5 seeds). In pool-based active-learning replay (100 selections from 738 held-out `2016–2025` compounds), iterative RF+UCB (`92.0 ± 1.4%` active hit rate, `1.581 ± 0.023×` enrichment) strongly outperforms random sampling (`59.4 ± 6.0%`, `1.023×`) while tying prior-only static greedy (`92.6 ± 1.1%`) and prior nearest neighbors (`92.0%`). In de novo analog replay, adding 30 ranked single-cut MMP rules mined from 1,852 prior (`<= 2015`) pairs produces a **null ablation result** (`0.3428 ± 0.0103` vs. `0.3426 ± 0.0098` mean max-Tanimoto to future actives). Rather than proposing a new foundation agent, our contribution is the **evaluation harness, failure taxonomy, retrospective ablation methodology, and CI governance substrate** required to audit agentic chemistry claims honestly.

---

## 1. Introduction

Large language models (LLMs) coupled with cheminformatics tools (e.g., RDKit, retrosynthesis planners, and QSAR predictors) have motivated numerous "autonomous medicinal chemist" prototypes. Yet three methodological gaps persist across open-source repositories and workshop publications:

1. **Predictor benchmarks masquerading as agent evaluations.** Reporting QSAR $R^2$ or ROC-AUC on held-out molecules does not verify whether an orchestrating agent called the right predictor, respected hard physicochemical constraints, avoided hallucinating uncomputed properties, or generated valid, synthesizable molecules.
2. **Unverified synthesizability and conflated evidence.** Heuristic synthetic accessibility (SA) scores are routinely reported alongside or instead of explicit reaction-backed synthetic routes, obscuring whether proposed analogs are actually accessible from available building blocks.
3. **Lack of temporally clean baselines and honest ablations.** Retrospective evaluations rarely separate prior from future medicinal chemistry by publication year, often omit strong non-agentic baselines (static QSAR ranking, nearest-neighbor retrieval), and rarely publish negative ablations when added complexity fails to beat simple baselines.

We address these gaps by treating **agent evaluation and governance as the primary research artifact**. Starting from a prototype multi-agent chemistry repository (`chemistry-agents v0.1`), we instrumented every agent and tool call without rewriting legacy wrappers, constructed a deterministic trajectory-level evaluation harness and 10-category failure taxonomy, built a temporally rigorous `ChEMBL_37` retrospective replay and MMP-mining ablation framework, and wired the resulting thresholds into automated CI release gates.

### Contributions
- **Crash-safe trajectory instrumentation & deterministic evaluation harness:** Append-only `trajectory.jsonl` + `manifest.json` logging with deterministic assertions (zero LLM-as-a-judge) covering SMILES validity, tool-argument fidelity, scorer identity, constraint respect, budget honesty, phantom properties, synthetic route re-enumeration, and seed determinism.
- **Empirical failure taxonomy & cross-system audit:** Quantitative before/after remediation on `chemistry-agents` (`74.17% → 100.0%` on a 120-query specialist routing benchmark with canary string) and a head-to-head offline harness audit against `ChemCrow 0.3.24`.
- **Retrospective `ChEMBL_37` AKT1 replay & mined-MMP ablation:** Multi-seed (`n = 5`) pool active-learning and de novo replay against three baselines, documenting both strong enrichment over random and an instructive **null result** on context-free single-cut MMP rule injection.
- **Reproducible supporting systems substrate:** A local packed-fingerprint search engine (`ChemStore`) benchmarked from `10^4` to `10^8` compounds (79–111× C/AVX2 speedup over NumPy), plus a scaffold-split MLOps lifecycle with drift/applicability-domain monitoring and human-gated promotion.

---

## 2. Trajectory Instrumentation & Deterministic Evaluation Harness

### 2.1 Versioned Trajectory Schema
Every agent execution emits two append-only artifacts under `runs/<run_id>/`:
- `trajectory.jsonl`: one JSON record per `Step` (`kind ∈ {plan, design, predict, simulate, analyze, decide, review, search}`), containing canonicalized SMILES inputs/outputs, verbatim reasoning text (if any), and nested `ToolCall` records (`tool_name`, exact `arguments`, bounded `returned` payload, `ok`, `error`, `duration_ms`, `cost_usd`, `tokens_in`, `tokens_out`).
- `manifest.json`: `schema_version = "1.0"`, git SHA, RNG seed, SHA-256 hashes of campaign config (`config_hash`) and multi-objective scorer (`scorer_hash`), model identifiers, data versions, and reconciled totals.

Existing agent and tool classes (`BaseChemistryAgent`, `DrugDiscoveryAgent`, `PubChemTool`, `LAMMPSTool`, `SimulationAICoupler`) are wrapped recursively at runtime via `wrap_agent()` without modifying their source implementations. LLM calls pass through a provider-agnostic adapter (`llm/client.py`) running at temperature `0.0` with SHA-256 request/response hashing and a deterministic `MockLLMClient` for offline CI.

### 2.2 Deterministic Trajectory Assertions & Failure Taxonomy
Unlike subjective LLM-as-a-judge rubrics, every check in `chemistry_agents.evals.checks` is deterministic and returns exact offending `step_index` pointers classified into a 10-category failure taxonomy (`invalid_generation`, `hallucinated_property`, `ignored_constraint`, `premature_convergence`, `budget_exhaustion`, `tool_error`, `routing_error`, `scorer_mismatch`, `route_break`, `nondeterminism`):

- **`smiles_validity`:** Parses and sanitizes every emitted SMILES via RDKit and checks that rejected LLM candidates are explicitly logged as `invalid_generation` rather than silently dropped.
- **`tool_argument_fidelity`:** Verifies recorded `ToolCall.arguments` match the structured tool-call intent declared in `Step.inputs`.
- **`scorer_identity`:** Confirms the multi-objective desirability and Pareto hypervolume function executed in `analyze` matches `manifest.config["scorer_hash"]`.
- **`constraint_respect`:** Verifies no compound violating hard physicochemical or alert constraints enters the reported Pareto front.
- **`budget_honesty`:** Reconciles `manifest.totals` against the exact sum of `cost_usd`, `tokens`, and call counts across all recorded `ToolCall` entries.
- **`no_phantom_properties`:** Ensures every property value reported on a final compound traces to a recorded predictor tool call.
- **`route_integrity`:** Re-executes the declared two-component RDKit reaction SMARTS over the declared reactant building blocks for every `route_backed` proposal and verifies canonical product identity. Proposals from `SynthesizableDesigner` (`evidence_type="route_backed"`) are strictly separated from heuristic SA-score proposals (`evidence_type="score_estimated"`).
- **`determinism`:** Compares paired same-seed trajectories to verify identical final Pareto fronts.

---

## 3. Empirical Failure Taxonomy & Cross-System Audit

### 3.1 Baseline Defects & Remediation (`chemistry-agents`)
Before modifying any agent logic, we ran the Phase 4 harness across five Phase 3 DMTA trajectories (including an adversarial malformed-SMILES LLM run and a tight oracle-budget run) plus a 120-query balanced specialist routing benchmark (`data/evals/routing_v1.jsonl`, 30 queries each across `solubility`, `toxicity`, `bioactivity`, `general`, tagged with canary `CANARY:chemistry-agents-routing-eval-v1-do-not-train`).

| Metric / Failure Category | Phase 4 Baseline | Phase 4B Post-Remediation | Root Cause / Notes |
|---|---:|---:|---|
| Specialist routing accuracy (`routing_v1.jsonl`, $n=120$) | **74.17%** (89/120) | **100.0%** (120/120)* | 3 concrete bugs in `IntelligentChemBERTaAgent.detect_task_type()` |
| — `solubility` recall ($n=30$) | 73.33% | 100.0% | Mixed-case `"logS"` never matched `query.lower()` |
| — `toxicity` recall ($n=30$) | 76.67% | 100.0% | Unanchored `"active"` matched inside `"reactive"`; missing `hERG`/`DILI`/`AMES` |
| — `bioactivity` recall ($n=30$) | 50.00% | 100.0% | Mixed-case `"IC50"`/`"EC50"` dead code; missing `pIC50`/`Ki`/`Kd` |
| `invalid_generation` (adversarial LLM run) | 4 events (caught) | Logged explicitly | Constrained `LLMDesigner` rejects & records malformed SMILES |
| Clean DMTA checks (`smiles_validity`, `tool_argument_fidelity`, `budget_honesty`, `route_integrity`, `determinism`) | 29/29 PASS | 29/29 PASS | Verified offline (`$0.00`) across AKT1 & DRD2 configs |

*\*Methodological caveat:* Because `routing_v1.jsonl` was inspected to diagnose the baseline bugs, post-remediation `100.0%` measures **regression compliance** on `routing_v1.jsonl`, not blind out-of-distribution generalization.

### 3.2 Build-vs-Buy Harness Comparison Against `ChemCrow 0.3.24`
To verify harness generality beyond our own codebase, we evaluated `ChemCrow 0.3.24` (Bran et al., 2024) through the same trajectory recorder and Phase 4 checks on a 9-case offline chemistry tool suite (`benchmarks/build_vs_buy/results.json`):

- **Setup & offline burden:** `ChemCrow 0.3.24` requires Python `<3.12` (incompatible with Python 3.12), hard-pins legacy `openai==0.27.8` and `langchain<=0.0.275`, and fails to import on a fresh Python 3.11 install (`106` packages, `769 MB`) due to two undeclared/removed dependencies (`paperscraper` and `pkg_resources` requiring `setuptools<81`, reaching `187` packages / `1.1 GB`). Instantiating `ChemCrow()` offline fails with `ValidationError: Did not find openai_api_key`.
- **Measured tool defects vs. strengths:** Wrapping ChemCrow's offline RDKit/safety tools surfaced a real delimiter bug in `MolSimilarity`—splitting input on `.` crashes on salt-containing SMILES (`O=C([O-])c1ccccc1.[Na+]` vs. `O=C(O)c1ccccc1`), whereas `chemistry-agents` standardizes and returns Tanimoto `1.0`. ChemCrow's `FuncGroups` also over-matched ester/acid substructures in aspirin, falsely reporting ketones, alcohols, and a terminal aldehyde. Conversely, ChemCrow ships a valuable controlled-substance biosecurity screener (`ControlChemCheck`, `13.39 ms` on aspirin) and literature/IBM-RXN connectors that `chemistry-agents` lacks—underscoring that teams should **own the DMTA loop, standardization, and eval harness** while selectively integrating specialized external safety/retrosynthesis tools.

---

## 4. Retrospective `ChEMBL_37` Validation & Mined-MMP Ablation

### 4.1 Dataset, Temporal Hygiene, and Baselines
We fetched all `IC50`/`Ki` bioactivity records for **AKT1 (`CHEMBL4282`)** from `ChEMBL_37` (released `2026-05-01`, CC BY-SA 3.0; 6,146 raw records → **3,472 unique standardized compounds** spanning `2000–2025`, SHA-256 `d327ca61...2a256ee`) and applied a strict non-overlapping temporal split at `split_year = 2015`:
- **Prior (`2000–2015`):** $n = 2,734$ compounds ($1,351$ actives at $\text{pChEMBL} \ge 7.0$, `49.41%`).
- **Held-out future (`2016–2025`):** $n = 738$ compounds ($430$ actives, `58.27%`), zero SMILES or InChIKey overlap.

To eliminate pretrained LLM temporal leakage, all Phase 6 experiments ran **without an LLM**, using a deterministic Morgan-FP + RDKit descriptor Random Forest surrogate (`QSARSurrogateAgent`) trained strictly on `<= 2015` records across 5 random seeds (`0..4`).

### 4.2 Pool-Based Active-Learning DMTA Replay (Hard Ground Truth)
Each policy selects 100 compounds (`10 cycles × 10/cycle` for iterative UCB) from the 738 held-out `2016–2025` compounds with experimental `pChEMBL` outcomes:

| Method | Active Hit Rate (%) | Actives Found (/100) | Active Recall (/430) | Enrichment Factor | Mean pChEMBL |
|---|---:|---:|---:|---:|---:|
| `dmta_ucb_agent` (10-cycle online RF + UCB) | **92.0 ± 1.4%** | 92.0 ± 1.4 | 21.39 ± 0.33% | **1.581 ± 0.023×** | **8.010 ± 0.018** |
| `baseline_static_greedy` (prior-only RF) | **92.6 ± 1.1%** | 92.6 ± 1.1 | 21.54 ± 0.27% | **1.588 ± 0.020×** | **8.032 ± 0.024** |
| `baseline_prior_nn` (`ChemStore` Tanimoto NN) | **92.0 ± 0.0%** | 92.0 ± 0.0 | 21.40 ± 0.00% | **1.578 ± 0.000×** | 7.905 ± 0.000 |
| `baseline_random` (uniform pool sampling) | 59.4 ± 6.0% | 59.4 ± 6.0 | 13.81 ± 1.39% | 1.023 ± 0.101× | 7.181 ± 0.086 |

All three prior-informed policies strongly outperform random (`~92%` vs. `59.4%` active hit rate; `+0.83` pChEMBL $\approx 6.8\times$ lower median $\text{IC}_{50}$). Notably, iterative UCB ties static greedy within $0.5\sigma$ (`1.581×` vs. `1.588×`) because post-2015 AKT1 publications largely elaborate established kinase chemotypes—showing why comparing iterative agents against strong static baselines is essential before claiming active-learning lift.

### 4.3 De Novo Analog Replay & Mined-MMP Ablation (Honest Null Result)
From the `<= 2015` prior set only, we mined **1,852** single-cut matched molecular pairs via RDKit `rdMMPA.FragmentMol` and exported the top **30** positive-delta design rules (each carrying support count and 95% confidence interval) back into `RDKitTransformDesigner`. Seeded with the top 5 prior actives (`3 cycles × 20 proposals = 60` unique proposals/seed, 5 seeds):

| Method | Exact Rediscovery | Scaffold Rediscovery | NN Active ($T_c \ge 0.70$) | Mean Max-$T_c$ to Future Active | Novel & Plausible Count |
|---|---:|---:|---:|---:|---:|
| `dmta_without_mined_mmp` | 0.00% | 0.00% | 0.00% | 0.3426 ± 0.0098 | 60.0 ± 0.0 |
| `dmta_with_mined_mmp` (+30 prior rules) | 0.00% | 0.00% | 0.00% | **0.3428 ± 0.0103** | 60.0 ± 0.0 |
| `baseline_greedy_hill_climb` | 0.00% | 0.00% | 0.00% | 0.3173 ± 0.0104 | 60.0 ± 0.0 |
| `baseline_random_enum` (1-step edits) | 0.00% | 0.75% | 1.33 ± 1.39% | 0.4354 ± 0.0091 | 60.0 ± 0.0 |
| `baseline_prior_nn` (retrieved prior NNs) | 0.00% | 0.75% | 10.00 ± 0.00% | 0.3916 ± 0.0000 | 55.0 ± 0.0 |

**Interpretation of the null ablation (`+0.0002` mean max-$T_c$, within $\pm 0.010$ seed noise):** (1) top single-cut AKT1 MMPs are series-specific R-group swaps whose exact LHS motifs fire sparsely on general scaffolds; (2) 3-cycle DMTA allocates 25% of budget to generic toy building-block enumeration and drifts 3 hops from starting seeds, whereas 1-step `random_enum` remains closer in fingerprint space; and (3) verbatim SMILES rediscovery is `0%` across all de novo methods at budget 60, demonstrating that **pool-based replay provides hard experimental ground truth** while de novo replay requires scaffold/nearest-neighbor metrics and scaffold-conditional MMP matching.

---

## 5. Supporting Infrastructure: Search at Scale, MLOps, and CI Gates

- **Chemical search at scale (`ChemStore`, Phase 5):** Packed 2048-bit Morgan fingerprints (`256 B/mol`, `np.memmap`) scanned by an optional zero-copy C/AVX2 top-$k$ min-heap kernel (falling back cleanly to NumPy in CI) were benchmarked on WSL2 Linux (12 CPU threads, 23 GiB RAM, `gcc 13.3.0`):
  - **T0 (`10^4`, 2.44 MB, E2E RDKit):** `0.133 ms` p50 (`79.5×` vs. NumPy `10.57 ms`), `5,252 mol/s` ingest, `SubstructLibrary` prescreen selectivity `7.30%` (sulfonamide) to `71.77%` (pyridine), `hnswlib` `recall@100 = 1.0000`.
  - **T1 (`10^6`, 256 MB, RAM):** `12.01 ms` p50 (`111.0×` vs. NumPy `1,333.2 ms`); `10^5` HNSW `recall@100 = 0.9000`.
  - **T2 (`10^7`, 2.38 GiB, `np.memmap`):** `144.59 ms` p50 (`93.8×` vs. NumPy `13,558 ms`).
  - **T3 (`10^8`, 23.84 GiB, `np.memmap`):** built in `42.98 s`, `32.49 s` p50 / `33.53 s` p95 (cleanly disk-bandwidth-limited at ~0.75 GB/s without OOM once exceeding 23 GiB RAM).
  - **T4 (`10^9+`):** documented as an unrun 64-shard cloud/HPC design only.
- **MLOps lifecycle & human-gated governance (Phases 7–8):** Bemis–Murcko scaffold-split training pipelines register versioned predictors (`solubility@1.0.0`: `RMSE = 0.2770`, $R^2 = 0.8398$; `toxicity@1.0.0`: `ROC-AUC = 0.9868`, `F1 = 0.9342`) with 200-sample bootstrap 95% CIs, generated model cards, PSI + descriptor + scaffold drift monitoring, per-call ChemStore Tanimoto applicability domain, a containerized FastAPI service, and a weekly retraining workflow that **never auto-promotes** to production. Nine release criteria in `configs/release_criteria.yaml` gate every PR via `.github/workflows/evals.yml` (`9/9 PASS` locally).

---

## 6. Threats to Validity & Limitations

1. **Temporal leakage if LLMs are enabled in replay:** Pretrained LLMs likely memorize `2016–2025` ChEMBL AKT1 literature; our Phase 6 replay intentionally excluded LLMs to preserve temporal hygiene. Any future LLM-guided retrospective study requires pre-cutoff checkpoints or explicit memorization probes.
2. **Assay heterogeneity and publication bias:** ChEMBL aggregates diverse biochemical/cellular assays (`58.27%` future active rate reflects published medicinal chemistry, not random screening decks).
3. **No biological efficacy claims:** Structural plausibility filters (PAINS/REOS) and Tanimoto proximity to historical actives do not establish prospective potency, selectivity, or clinical safety.
4. **Offline proxy training sets in MLOps CI:** Phase 7 CI pipelines train on deterministic offline curated sets (`n = 360`) for zero-network reproducibility; external versioned TDC/MoleculeNet benchmarks are slated for `v2.1`.
5. **Routing benchmark scope:** `routing_v1.jsonl` serves as a regression gate (`120` single-intent queries) rather than a blind multi-intent generalization test.

---

## 7. Conclusion & Reproducibility Statement

Rigorous engineering for agentic chemistry starts with falsifiable evaluation: append-only trajectories, deterministic checks, strong non-agentic baselines, honest reporting of null ablations, and human-gated model promotion. Every metric in this paper is reproducible offline on CPU (or via one public `ChEMBL_37` fetch for Phase 6):

```bash
# Unit suite (216 passed, 2 skipped) + CI release gate (9/9 PASS)
pytest -m "not slow and not network and not legacy and not llm and not gpu and not bigdata" -q
python -m chemistry_agents.evals.gate --criteria configs/release_criteria.yaml --out eval_results/smoke

# Phase 5 ChemStore T0-T3 benchmarks & Phase 6 AKT1 ChEMBL_37 replay
python benchmarks/chemstore/run_benchmarks.py --workers 6 --include-t3 --out benchmarks/chemstore/results.json
python scripts/download_chembl.py --target CHEMBL4282 --out data/chembl/akt1
python scripts/run_phase6_replay.py --data data/chembl/akt1/bioactivity.parquet \
  --meta data/chembl/akt1/metadata.json --split-year 2015 --seeds 0 1 2 3 4 \
  --out benchmarks/replay/akt1_results.json
```
