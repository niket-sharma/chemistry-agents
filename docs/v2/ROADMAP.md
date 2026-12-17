# Strategic Roadmap — Where Predictive Tooling Accelerates DMTA

*A one-page engineering & scientific prioritization view for `chemistry-agents` post-`v2.0.0`.*

---

## 1. Where Predictive Tools Actually Move the Needle in DMTA

In real small-molecule discovery programs, cycle time is dominated by **Make** (synthetic route planning, building-block procurement, purification) and **Test** (assay turnaround, DMPK/ADME cascades)—not by how fast an LLM writes SMILES. Predictive and agentic tooling earns its keep only at three leverage points:

1. **Pre-synthesis triage with calibrated uncertainty & applicability domain (Design → Make gate):** Eliminating doomed compounds (poor solubility, hERG/CYP/structural liabilities, synthetically dead-end scaffolds) *before* committing chemistry FTEs. A fast QSAR surrogate with honest per-call Tanimoto AD (`mlops/monitoring.py`) and route-backed enumeration (`design/synthesizable.py`) beats unconstrained generative models every time.
2. **Active-learning batch selection across discontinuous SAR (Test → Analyze → Design):** As our Phase 6 AKT1 replay demonstrated, on closely congeneric follow-on series, static greedy QSAR (`92.6%`) and prior nearest neighbors (`92.0%`) already saturate top-100 recall. Predictive agents provide genuine lift primarily during **scaffold hops, multi-parameter trade-offs (potency vs. LogD/TPSA/clearance), and low-data early hit-to-lead** where uncertainty-aware acquisition avoids redundant synthesis.
3. **Institutional SAR memory & reproducible governance (Cross-campaign Analyze):** Extracting context-aware MMP transforms (`knowledge/mmp_mine.py`), tracking data/model provenance, and enforcing CI regression gates (`evals/gate.py`) prevent silent degradation when assays, datasets, or model checkpoints drift.

---

## 2. Build Next vs. Buy / Integrate

| Capability | Recommendation | Rationale |
|---|---|---|
| **Trajectory telemetry, evaluation harness, and CI release gates** | **Build & own** (core in `v2.0.0`) | Domain- and assay-specific failure modes cannot be outsourced; the eval harness is the primary risk control for any agentic workflow. |
| **Internal assay QSAR surrogates, drift monitoring, and scaffold-split pipelines** | **Build & own** (core in `v2.0.0`, extend to real ADME/potency endpoints) | Proprietary assay data is the moat; keep lightweight, auditable, human-gated MLOps pipelines close to the data. |
| **Retrosynthesis & commercial building-block catalogs** | **Buy / integrate** (e.g., Enamine REAL Space, eMolecules, AiZynthFinder / ASKCOS / Manifold) | Maintaining reaction templates and live vendor stock in-house is a commodity sink; `SynthesizableDesigner` should consume vendor reaction catalogs via adapter rather than curating templates by hand. |
| **Physics-based potency & free-energy refinement (FEP, docking, QM)** | **Buy / integrate** (e.g., OpenFE, Schrödinger FEP+, AutoDock Vina / Boltz-2 / Chai-1) | Replace the legacy toy `LAMMPSTool` wrapper with validated open or commercial physics engines as a selective top-k validation stage inside `DMTALoop`. |
| **Foundation LLMs & molecular foundation encoders** | **Buy / wrap via thin adapter** (`llm/client.py`) | Never fine-tune general LLMs for chemistry syntax; keep providers swappable behind deterministic, hashed adapters governed by the Phase 8 Change Protocol. |

---

## 3. Deferred Post-`v2.0.0` Milestones (In Priority Order)

These items were intentionally scoped out of the `v2.0.0` core release so the foundation shipped cleanly, and are ready to execute as standalone modules:

1. **Scaffold-conditional MMP & multi-target replay (`v2.1`):** Extend Phase 6 replay to a scaffold-hopping benchmark (e.g., DRD2 or kinase selectivity panels) and condition mined MMPs on local pharmacophore/environment hashes to test whether context-aware rules overcome the `v2.0.0` single-cut null result.
2. **Real public ADMET endpoint training (`v2.1`):** Wire versioned TDC / MoleculeNet datasets (ESOL, Lipophilicity, ClinTox, hERG) with checksummed fetchers into `configs/pipelines/` alongside the deterministic offline CI datasets.
3. **Static Evaluation & Registry Dashboard (Deferred Phase 9):** Zero-backend TypeScript + React (Vite) SPA reading `eval_results/`, `benchmarks/`, and registry JSON artifacts, published via GitHub Pages for 30-second campaign/drift inspection.
4. **External Agent Build-vs-Buy Benchmark & Workshop Paper (Deferred Phase 10.3 / 10.5):** Run one external open agentic chemistry system (e.g., ChemCrow / CACTUS) through the Phase 4 harness on identical budgets and publish the evaluation harness + failure taxonomy + retrospective replay methodology.
5. **DNA-Encoded Library (DEL) Analysis Module (Deferred Appendix D):** Independent `src/chemistry_agents/del/` package for lazy 3-cycle synthon enumeration (`>= 10^8` virtual space), count-dispersion enrichment modeling, and off-DNA resynthesis triage via `chemstore`.
