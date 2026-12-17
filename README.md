# chemistry-agents

`chemistry-agents` is a Python framework for molecular property prediction, chemical engineering unit operations, and agentic medicinal-chemistry workflows built on RDKit, PyTorch, and Hugging Face Transformers. It is currently undergoing a staged v2 hardening effort (see [docs/v2/CHANGELOG-v2.md](docs/v2/CHANGELOG-v2.md)) to move from standalone prediction/advisory prototypes to a closed-loop, trajectory-instrumented, CI-gated Design–Make–Test–Analyze (DMTA) system with reproducible surrogate models, local chemical search, and retrospective validation.

## Architecture

```mermaid
flowchart TD
    User["Query / DMTA Campaign Config"] --> Agents["Agent Layer (Property, Solubility, Toxicity, DrugDiscovery, UnitOps, ChemBERTa)"]
    Agents --> Models["Model Layer (MolecularPropertyPredictor, MolecularTransformer, GNN [optional])"]
    Agents --> Tools["Tool Layer (PubChemTool, LAMMPSTool, SimulationAICoupler)"]
    Agents --> Infra["Infrastructure (PredictionCache, CacheManager, ModelEvaluator, PerformanceProfiler)"]
    V2["v2 Layers (Planned Phases 1-8: Telemetry, Design, DMTA Loop, Evals, ChemStore, Replay/MMP, MLOps)"] -.-> Agents
```

## Benchmarks & Evaluation Results

All numbers in this table must be reproducible via a committed command in this repository. Unrun metrics are marked `TBD`.

| Metric | Scope | Value | Command / Source |
|---|---|---|---|
| Unit test suite (CPU, offline) | `tests/` | 204 passed, 2 skipped | `pytest -m "not slow and not network and not legacy and not llm and not gpu and not bigdata"` |
| Static lint (`ruff`) | `src/`, `tests/` | 0 errors | `ruff check src/ tests/` |
| Agent SMILES validity (clean DMTA runs) | Phase 4 evals | 100.0% | `python -m chemistry_agents.evals.run --runs runs/ --out eval_results/` |
| Tool-argument fidelity & budget honesty | Phase 4 evals | 100.0% | `python -m chemistry_agents.evals.run --runs runs/ --out eval_results/` |
| Route integrity (route-backed proposals) | Phase 4 evals | 100.0% | `python -m chemistry_agents.evals.run --runs runs/ --out eval_results/` |
| Specialist routing accuracy (`routing_v1.jsonl`, n=120) | Phase 4 → 4B | 74.17% → 100.0%* | [docs/v2/FAILURE_TAXONOMY.md](docs/v2/FAILURE_TAXONOMY.md) |
| Packed-FP similarity top-100 (T0/T1/T2, C/AVX2 vs NumPy) | Phase 5 chemstore | 0.14 / 12.25 / 131.91 ms (69–97×) | `python benchmarks/chemstore/run_benchmarks.py` ([docs/v2/SEARCH_ARCHITECTURE.md](docs/v2/SEARCH_ARCHITECTURE.md)) |
| Retrospective replay vs. baselines | Phase 6 replay | TBD | Phase 6 |

*\*Post-remediation `100.0%` is regression accuracy on `data/evals/routing_v1.jsonl` (inspected during Phase 4B), not blind OOD generalization — see [docs/v2/FAILURE_TAXONOMY.md](docs/v2/FAILURE_TAXONOMY.md).*

## Quickstart

Requires Python 3.10+. CPU-only installation (no CUDA required):

```bash
git clone https://github.com/niket-sharma/chemistry-agents.git
cd chemistry-agents
python -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-core.txt
pip install --no-deps -e .
```

Verify installation:

```bash
python -c "from chemistry_agents.agents import *; from chemistry_agents.tools import *"
pytest -m "not slow and not network and not legacy and not llm and not gpu and not bigdata" -q
```

Minimal API example (using `UnitOperationsAgent`, which runs offline with no downloaded weights):

```python
from chemistry_agents.agents import UnitOperationsAgent, UnitOperationConfig

agent = UnitOperationsAgent()
agent.load_model()
result = agent.predict_single(
    UnitOperationConfig(
        operation_type="distillation",
        operation_params={"alpha": 2.37, "xd": 0.89, "xw": 0.02, "xf": 0.40},
    )
)
print(result.prediction, result.additional_info)
```

## Repository Layout

```text
src/chemistry_agents/
  agents/    # BaseChemistryAgent, PropertyPredictionAgent, SolubilityAgent, ToxicityAgent,
             # DrugDiscoveryAgent, UnitOperationsAgent, ChemBERTa*, ChemistryLLMAgent, DomainSpecific*
  models/    # MolecularPropertyPredictor, MolecularTransformer, GraphNeuralNetwork (optional)
  tools/     # PubChemTool, LAMMPSTool, SimulationAICoupler
  utils/     # evaluation, caching, profiling, data_processing, model_hub, api_integration
configs/     # Runtime configuration files
docs/        # Guides, legacy reports, and v2 engineering logs (docs/v2/)
examples/    # Usage examples
scripts/     # Training, benchmarking, packaging, and demo scripts (scripts/demos/)
tests/       # Pytest suite (legacy standalone scripts live under tests/legacy/)
```

## Known Limitations (Current Baseline)

- **No trained regression heads shipped by default:** `PropertyPredictionAgent._predict_transformer()` currently applies `tanh(mean(embedding))` to raw pretrained ChemBERTa hidden states unless a fine-tuned model is explicitly trained and loaded. Reproducible QSAR surrogates and versioned model cards are scheduled for Phases 2.5 and 7.
- **`ChemistryLLMAgent` is currently rule/template-based:** It does not call an external LLM API; a dedicated, testable LLM client adapter with deterministic offline mocking is planned in Phase 2.
- **Advisory lead optimization only:** `DrugDiscoveryAgent.optimize_lead_compound()` emits text recommendations and does not yet execute closed-loop analog generation/scoring (Phases 2–3).
- **`LAMMPSTool` is a toy MD wrapper:** It writes a generic single-parameter Lennard-Jones/harmonic input with zero partial charges and is not suitable for quantitative free-energy or ADMET validation.
- **In-memory compound handling:** Library screening operates over Python lists; indexed similarity/substructure/embedding search is planned for Phase 5.

## Documentation & Contributing

- Documentation index: [docs/README.md](docs/README.md)
- v2 changelog & ADRs: [docs/v2/CHANGELOG-v2.md](docs/v2/CHANGELOG-v2.md), [docs/v2/DECISIONS.md](docs/v2/DECISIONS.md)
- Installation & contributing: [INSTALLATION.md](INSTALLATION.md), [CONTRIBUTING.md](CONTRIBUTING.md)

## License

MIT — see [LICENSE](LICENSE).
