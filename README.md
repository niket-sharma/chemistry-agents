# chemistry-agents (`v2.0.0`)

`chemistry-agents` is a Python framework for closed-loop Design–Make–Test–Analyze (DMTA) medicinal-chemistry workflows, reproducible QSAR surrogate modeling, local large-scale chemical search, and CI-gated agent evaluation built on RDKit, scikit-learn, and PyTorch.

Version `2.0.0` hardens the original prediction/advisory prototype into an instrumented, evaluated, MLOps-governed system with zero GPU, API-key, or C-compiler requirements in CI. See [docs/v2/ENGINEERING_NOTES.md](docs/v2/ENGINEERING_NOTES.md) for the full before/after story and [docs/v2/ROADMAP.md](docs/v2/ROADMAP.md) for post-`v2.0.0` priorities.

## Architecture

```mermaid
flowchart TD
    Cfg["Campaign YAML / Query"] --> Loop["DMTA Orchestrator (loop/)\nAuto or Human-Gated Review\nPareto HV + Budget Stops"]
    Cfg --> Router["Specialist Router & Legacy Agents\n(agents/, UnitOps, DrugDiscovery)"]
    Loop --> Designers["Designers (design/, llm/)\nRDKit Transforms | Route-Backed Synth\nConstrained LLM | Mined MMPs"]
    Loop --> Models["QSAR Surrogates & MLOps (models/, mlops/)\nScaffold Split | Registry + MLflow\nModel Cards | PSI & AD Monitoring | FastAPI"]
    Loop --> Search["ChemStore (chemstore/, tools/)\nStandardize | Packed FP (C/AVX2 + NumPy)\nSubstructLibrary | HNSW Vector Search"]
    Loop --> Telemetry["Trajectory Recorder (telemetry/)\nAppend-Only JSONL + Manifest"]
    Telemetry --> Evals["Eval Harness & CI Gate (evals/)\nFailure Taxonomy | ChEMBL Replay\nconfigs/release_criteria.yaml"]
    Evals -->|"Mined Prior MMPs (knowledge/)"| Designers
```

## Verified Results & Benchmarks

Every number below was produced by a committed command in this repository on CPU (WSL2 Ubuntu Linux, x86_64, 12 threads, 23 GiB RAM) with zero fabricated values:

| Capability / Metric | Scope | Measured Result | Reproducible Command / Source |
|---|---|---|---|
| Unit test suite (CPU, offline) | `tests/` | `220 passed, 2 skipped` | `pytest -m "not slow and not network and not legacy and not llm and not gpu and not bigdata" -q` |
| Static lint (`ruff`) | `src/`, `tests/` | `0 errors` | `ruff check src/ tests/` |
| Release criteria gate | `configs/release_criteria.yaml` | **9/9 PASS** (`0.12 ms` C / `9.32 ms` NumPy T0 p95) | `python -m chemistry_agents.evals.gate --criteria configs/release_criteria.yaml --out eval_results/smoke` |
| DMTA trajectory checks | Phase 4 / 8 smoke & AKT1 runs | `100.0%` SMILES validity, tool fidelity, budget honesty, route integrity; deterministic pass (`$0.00` offline) | `python -m chemistry_agents.evals.run --runs runs/ --out eval_results/` |
| Specialist routing accuracy | `data/evals/routing_v1.jsonl` (`n=120`) | `74.17%` → **`100.0%`*** (3 bugs fixed) | [docs/v2/FAILURE_TAXONOMY.md](docs/v2/FAILURE_TAXONOMY.md) |
| Chemical similarity top-100 (T0 / T1 / T2 / T3) | `10^4` / `10^6` / `10^7` / `10^8` packed FPs | `0.133 ms` / `12.01 ms` / `144.6 ms` / `32.49 s` C/AVX2 (**79–111×** vs NumPy); `1.000` HNSW recall@100 at T0 | `python benchmarks/chemstore/run_benchmarks.py --include-t3` ([docs/v2/SEARCH_ARCHITECTURE.md](docs/v2/SEARCH_ARCHITECTURE.md)) |
| Retrospective AKT1 pool replay (`ChEMBL_37`) | 5 seeds, `split_year=2015` (100 / 738 future) | `dmta_ucb_agent` **`92.0 ± 1.4%`** active recall (`1.581×` EF) vs `baseline_random` `59.4 ± 6.0%` (`1.023×` EF); static greedy `92.6 ± 1.1%` | `python scripts/run_phase6_replay.py` ([docs/v2/REPLAY_RESULTS.md](docs/v2/REPLAY_RESULTS.md)) |
| De novo mined-MMP ablation (`<= 2015` rules) | 5 seeds, 30 mined rules from 1,852 MMPs | `0.3428 ± 0.0103` (with) vs `0.3426 ± 0.0098` (without) — **null result** | [docs/v2/REPLAY_RESULTS.md](docs/v2/REPLAY_RESULTS.md), [docs/v2/DESIGN_RULES.md](docs/v2/DESIGN_RULES.md) |
| Registered QSAR models (Bemis–Murcko split) | `solubility@1.0.0`, `toxicity@1.0.0` (`seed=0`) | Solubility `RMSE=0.2770`, `R²=0.8398`; Toxicity `ROC-AUC=0.9868`, `F1=0.9342` (bit-for-bit reproducible) | `python -m chemistry_agents.mlops.pipeline --config configs/pipelines/solubility.yaml --seed 0` ([docs/v2/MLOPS.md](docs/v2/MLOPS.md)) |
| DEL lazy virtual-space scoring (`del_analysis/`) | 3-cycle `10^9` virtual library (simulated NB counts) | `10^9` scored in `1.56 ms` (440 candidates evaluated, never materialized); `100%` planted synthon recovery | `pytest tests/test_del_analysis.py -v` |
| Build-vs-buy audit (`ChemCrow 0.3.24`) | 9-case offline Phase 4 harness comparison | `chemistry-agents` `7/7` valid tasks vs `ChemCrow` `5/7` (salt-delimiter bug + no offline design; ChemCrow wins on `ControlChemCheck`) | [docs/v2/BUILD_VS_BUY.md](docs/v2/BUILD_VS_BUY.md) |
| Static Evaluation Dashboard (`dashboard/`) | React + TypeScript (Vite) zero-backend SPA | Reads 7 real JSON artifacts (`runs`, `evals`, `replay`, `chemstore`, `mlops`, `gate`, `history`); Pages CI | `cd dashboard && npm ci && npm run build` |

*\*`100.0%` on `data/evals/routing_v1.jsonl` is post-fix regression accuracy on the diagnosed benchmark, not blind out-of-distribution generalization.*

## Quickstart

Requires Python 3.10+. CPU-only installation (no CUDA, no API key required):

```bash
git clone https://github.com/niket-sharma/chemistry-agents.git
cd chemistry-agents
python -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-core.txt
pip install pyarrow hnswlib mlflow-skinny fastapi uvicorn httpx pytest ruff
pip install --no-deps --no-build-isolation -e .
```

*(Set `CHEMISTRY_AGENTS_NO_C_EXT=1` before `pip install -e .` if no C compiler is present; ChemStore falls back cleanly to portable NumPy.)*

### Run Key Workflows (Offline, CPU)

```bash
# 1. Verify tests & CI release criteria gate (~15s)
pytest -m "not slow and not network and not legacy and not llm and not gpu and not bigdata" -q
python -m chemistry_agents.evals.gate --criteria configs/release_criteria.yaml --out eval_results/smoke

# 2. Run a closed-loop DMTA campaign with trajectory logging & Pareto report
python -m chemistry_agents.loop.cli --config configs/dmta/akt1.yaml --seed 0

# 3. Train, evaluate (scaffold split + 95% CIs), and register a production predictor + model card
python -m chemistry_agents.mlops.pipeline --config configs/pipelines/solubility.yaml --seed 0 --promote production
```

Minimal Python API example:

```python
from chemistry_agents.mlops import load_agent_from_spec

agent, record = load_agent_from_spec("solubility@production")
res = agent.predict_single("CC(=O)Oc1ccccc1C(=O)O")
print(record.version, res.prediction, res.additional_info["in_applicability_domain"])
```

## Repository Layout

```text
src/chemistry_agents/
  agents/     # BaseChemistryAgent, DrugDiscoveryAgent, UnitOperationsAgent, IntelligentChemBERTaAgent, ...
  chemstore/  # Standardizer, streaming Parquet ingest, packed FP store, _tanimoto.c (AVX2), SubstructLibrary, HNSW
  data/       # Curated SMARTS transforms (39) and 2-component reaction schemes (10)
  del_analysis/ # Lazy 3-cycle DEL enumeration (>=10^9), NB enrichment, synthon ML, off-DNA hit triage
  design/     # RDKitTransformDesigner, SynthesizableDesigner (route-backed), LLMDesigner, MMPDesigner, filters
  evals/      # Deterministic trajectory checks, failure taxonomy, routing eval, CI release gate, ChEMBL replay
  knowledge/  # Prior-split RDKit MMP mining, ranked design rules, transforms.yaml export
  llm/        # Provider-agnostic LLMClient, deterministic MockLLMClient, hashed OpenAICompatibleClient
  loop/       # Multi-objective desirability, exact Pareto hypervolume, DMTALoop (auto & gated), report writer
  mlops/      # Versioned ModelRegistry (+ MLflow), scaffold pipelines, model cards, PSI/AD monitor, retrain, FastAPI
  models/     # QSARSurrogateAgent (Morgan FP + RDKit descriptors), legacy neural models
  telemetry/  # Append-only trajectory.jsonl + atomic manifest.json, canonical SMILES, @traced_tool, wrap_agent()
  tools/      # ChemStoreTool, PubChemTool, LAMMPSTool, SimulationAICoupler
  utils/      # ModelEvaluator, MetricsCalculator, caching, profiling
configs/      # DMTA campaign configs, monitoring thresholds, MLOps training pipelines, release_criteria.yaml
dashboard/    # Static React + TypeScript (Vite) evaluation & lifecycle SPA reading public/data/*.json
benchmarks/   # ChemStore T0-T3 benchmarks, Phase 6 AKT1 replay results, Phase 10.3 ChemCrow comparison
data/evals/   # Committed routing_v1.jsonl (120 queries) and smoke DMTA fixture
docs/v2/      # Engineering notes, roadmap, release criteria, MLOps, search architecture, replay results, model cards
tests/        # Offline CPU pytest suite (legacy scripts preserved in tests/legacy/)
```

## Honest Limitations & Scope Boundaries

- **No biological efficacy or clinical safety claims:** Retrospective ChEMBL replay measures agreement with historical SAR, not prospective biological validity or in vivo safety.
- **Route-backed vs. SA-score synthesizability:** Only `SynthesizableDesigner` outputs carry `evidence_type="route_backed"` with verified building blocks and SMARTS steps; all other proposals carry heuristic `score_estimated` SA scores only.
- **No automatic model promotion:** Scheduled retraining (`.github/workflows/retrain.yml`) trains `dev` candidates and emits a metric-diff PR body only; promotion to `production` is always a human review and merge.
- **Tier T4 (`10^9+` compounds) is an unrun design:** Local benchmarks cover T0–T3 (`10^4`–`10^8`); T4 sharding and cloud cost estimates in [docs/v2/SEARCH_ARCHITECTURE.md](docs/v2/SEARCH_ARCHITECTURE.md) are explicitly labelled unrun.
- **Legacy prototypes retained for compatibility:** `PropertyPredictionAgent._predict_transformer()` uses `tanh(mean(embedding))` unless fine-tuned weights are supplied; `ChemistryLLMAgent` is keyword/template-based; `LAMMPSTool` uses a toy zero-charge LJ/harmonic script. Use `QSARSurrogateAgent`, `llm/client.py`, and `chemstore/` for v2 workflows.

## Documentation

- Full index: [docs/README.md](docs/README.md)
- Before/after engineering narrative: [docs/v2/ENGINEERING_NOTES.md](docs/v2/ENGINEERING_NOTES.md)
- Build-vs-buy harness audit (`ChemCrow 0.3.24`): [docs/v2/BUILD_VS_BUY.md](docs/v2/BUILD_VS_BUY.md)
- Workshop paper draft: [docs/v2/PAPER_DRAFT.md](docs/v2/PAPER_DRAFT.md)
- Strategic roadmap: [docs/v2/ROADMAP.md](docs/v2/ROADMAP.md)
- Release criteria & human-oversight matrix: [docs/v2/RELEASE_CRITERIA.md](docs/v2/RELEASE_CRITERIA.md)
- Changelog & ADRs: [docs/v2/CHANGELOG-v2.md](docs/v2/CHANGELOG-v2.md), [docs/v2/DECISIONS.md](docs/v2/DECISIONS.md)

## License

MIT — see [LICENSE](LICENSE).
