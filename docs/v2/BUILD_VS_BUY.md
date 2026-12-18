# Build-vs-Buy Evaluation: `chemistry-agents v2` vs. `ChemCrow 0.3.24` (Phase 10.3)

**Evaluation date:** 2026-12-17
**Reproducible benchmark script:** [benchmarks/build_vs_buy/run_chemcrow_comparison.py](../../benchmarks/build_vs_buy/run_chemcrow_comparison.py)
**Committed artifact:** [benchmarks/build_vs_buy/results.json](../../benchmarks/build_vs_buy/results.json)

---

## 1. Purpose & Methodology

Before building custom agentic chemistry infrastructure, a team should test whether an existing open-source agentic chemistry system can be adopted directly or wrapped. We evaluated **ChemCrow `0.3.24`** (Bran et al., *Nature Machine Intelligence*, 2024 — the most widely cited open-source LangChain chemistry agent) alongside **`chemistry-agents v2.0.0`** through the exact same Phase 1 `TrajectoryRecorder` and Phase 4 evaluation harness (`evaluate_run_dir`, `check_determinism`).

**Evaluation scope (offline, CPU, zero API keys):**
1. **Setup & packaging burden:** Clean virtual-environment resolution on Python 3.12 and Python 3.11 using `uv`, recording Python version compatibility, package count, disk footprint, undeclared dependencies, and whether the agent instantiates offline without an `OPENAI_API_KEY`.
2. **Shared 9-case chemistry tool workload (`build_vs_buy_v1`):**
   - Molecular weight on 3 valid drugs (`aspirin`, `ibuprofen`, `caffeine`) + 1 deliberately malformed SMILES (`mw_invalid`).
   - Pairwise Tanimoto similarity on `aspirin` vs. `ibuprofen`, on a **salt vs. parent acid pair** (`O=C([O-])c1ccccc1.[Na+]` vs. `O=C(O)c1ccccc1`), and on 1 invalid pair (`sim_invalid`).
   - Safety / alert screening on `aspirin` (`ControlChemCheck` + `FuncGroups` for ChemCrow; PAINS/REOS for `chemistry-agents`).
   - Offline analog design from `aspirin` (10 proposals, route-backed + transform).
3. **Strict non-overclaiming rule:** We report only what the harness measured offline. We did **not** run live GPT-4/LLM ReAct conversations (no `OPENAI_API_KEY` in CI/local environment), so we make **no claim** about live LLM reasoning quality or literature QA accuracy.

---

## 2. Setup Burden & Packaging Friction (Measured)

| Dimension | `chemistry-agents v2.0.0` | `ChemCrow 0.3.24` |
|---|---|---|
| **Python 3.12 compatibility** | Native (`>=3.10`, CI on 3.10 & 3.12) | Declares `requires-python: >=3.9,<3.12` (incompatible with Python 3.12) |
| **Clean install on Python 3.11** | Succeeds in one step | Installs 106 packages (769 MB) in 3.62 s, then **crashes on `import chemcrow`** |
| **Undeclared / broken dependencies** | None | Two fatal import blockers: (1) `ModuleNotFoundError: paperscraper` (`chemcrow/tools/search.py`); (2) `ModuleNotFoundError: pkg_resources` (`chemcrow/tools/safety.py`, requires pinning `setuptools<81`) |
| **Working venv footprint (post-fix)** | CPU core + v2 extras on Py 3.12 | **187 packages, 1.1 GB** on Py 3.11 |
| **Legacy SDK pins** | Compatible `>=` ranges | Hard-pins `openai==0.27.8`, `langchain<=0.0.275`, `langchain-core==0.0.1`, `paper-qa==1.1.1` |
| **Offline agent instantiation (`$0`)** | **Pass** (`MockLLMClient`, offline DMTA) | **Fail** (`ValidationError: Did not find openai_api_key`) |

**Takeaway on setup burden:** Because ChemCrow pins legacy `openai==0.27.8` and `langchain==0.0.x` alongside undeclared `paperscraper` and deprecated `pkg_resources`, it cannot be co-installed into a modern Python 3.12 ML environment without an isolated legacy Python 3.11 container.

---

## 3. Side-by-Side Phase 4 Harness Results (`build_vs_buy_v1`)

Both systems executed all 9 test cases wrapped in `TrajectoryRecorder` (seed `0`, run twice for determinism) and graded by Phase 4 `evaluate_run_dir()` + `check_determinism()`:

| Test Case | `chemistry-agents v2.0.0` | `ChemCrow 0.3.24` (tool adapter) | Observation |
|---|---|---|---|
| `mw_aspirin` / `ibuprofen` / `caffeine` | `180.159` / `206.285` / `194.194` (avg MW, `ok=True`) | `180.042` / `206.131` / `194.080` (`ExactMolWt`, `ok=True`) | Both accurate; note ChemCrow returns monoisotopic exact mass rather than average MW. |
| `mw_invalid` (expected rejection) | Rejected (`Invalid SMILES string`) | Rejected (`Invalid SMILES string`) | Parity. |
| `sim_aspirin_ibuprofen` | `0.1951` (`ok=True`, `1.73 ms`) | `0.1951` prose string (`ok=True`, `0.27 ms`) | Exact numerical agreement on Morgan r=2 Tanimoto. |
| `sim_salt_identity` (`sodium benzoate` vs `benzoic acid`) | **`1.0`** (`ok=True`, salt stripped & neutralized) | **FAIL** (`"Input error, please input two smiles strings separated by '.'"`) | **Real delimiter bug in ChemCrow:** `MolSimilarity` splits on `.`, which collides with standard SMILES salt/disconnected-fragment notation (`O=C([O-])c1ccccc1.[Na+]`). |
| `sim_invalid` (expected rejection) | Rejected (`Invalid SMILES string`) | Rejected (`Error: Not a valid SMILES string`) | Parity. |
| `safety_aspirin` | PAINS: `[]`, REOS: `['phenyl_ester']`; **controlled-chemical check not implemented** | **`ControlChemCheck` passes** (`0.3056` max similarity to controlled chemicals, `13.39 ms`); however `FuncGroups` falsely labels aspirin as containing `ketones`, `alcohol groups`, and `terminal aldehyde` | **ChemCrow wins on biosecurity/controlled-chemical screening** (a capability `chemistry-agents` lacks). However ChemCrow's `FuncGroups` SMARTS over-match ester/carboxylic-acid substructures. |
| `design_aspirin` (offline analog generation) | **10 valid distinct analogs** (5 RDKit transforms + 5 route-backed reactions, `route_integrity=PASS`, `16.0 ms`) | **FAIL** (no offline DMTA/route-backed analog designer without LLM API) | `chemistry-agents` supports deterministic offline closed-loop design; ChemCrow relies on LLM-driven generation + `synspace`/IBM RXN. |

### Phase 4 Harness Summary

| Metric | `chemistry-agents v2.0.0` | `ChemCrow 0.3.24` (tool adapter) |
|---|---:|---:|
| Cases succeeded on valid/supported tasks | **7 / 7** (2 expected invalid-SMILES rejections) | **5 / 7** (failed `sim_salt_identity` + `design_aspirin`, plus 2 expected invalid-SMILES rejections) |
| Phase 4 `tool_error` failure events (step + call) | `4` (strictly the 2 injected invalid-SMILES probes) | `8` (2 injected invalid probes + salt-delimiter bug + missing offline design) |
| `smiles_validity` / `tool_argument_fidelity` / `budget_honesty` / `route_integrity` | **PASS** (100%) | **PASS** (note `route_integrity` & `smiles_validity` vacuously pass with 0 generated designs) |
| `determinism` (paired seed-0 runs) | **PASS** | **PASS** (deterministic at the tool-adapter level; full ReAct agent could not run offline) |
| Offline API cost | `$0.00` | `$0.00` (tools only; full `ChemCrow()` agent requires live OpenAI API calls) |

---

## 4. Honest Capability & Cost Comparison

### Where ChemCrow Beats `chemistry-agents v2` (Buy / Integrate Instead of Rebuilding)
1. **Biosecurity & controlled-substance screening (`ControlChemCheck` / `ExplosiveCheck`):** ChemCrow ships curated controlled-chemical similarity screening out of the box. `chemistry-agents` only screens medicinal-chemistry alerts (PAINS/REOS).
2. **External literature & retrosynthesis connectors:** ChemCrow integrates `paper-qa` (literature retrieval), `molbloom` (ZINC20/purchaseability bloom filter), and `rxn4chemistry` (IBM RXN). Building and maintaining commercial vendor/literature APIs in-house is unnecessary when mature connectors exist.
3. **Free-form multi-step ReAct Q&A:** When an OpenAI API key is configured, ChemCrow can chain web/literature search with chemistry utilities in open-ended natural-language sessions—a workflow we did not benchmark here and do not claim to surpass.

### Where `chemistry-agents v2` Beats ChemCrow (Build & Own)
1. **Closed-loop Pareto DMTA with budget & human gates:** ChemCrow is a single-turn ReAct Q&A agent; it has no multi-cycle Pareto hypervolume loop, no route-backed synthetic enumeration (`SynthesizableDesigner`), and no human-in-the-loop `review_decision.json` gate.
2. **Chemical standardization & search at scale:** `chemistry-agents` standardizes salts/charges idempotently (avoiding ChemCrow's `.`-delimiter collision) and searches `10^4`–`10^8` compounds locally via a zero-copy C/AVX2 `np.memmap` kernel (`12 ms` at `10^6`, `145 ms` at `10^7`).
3. **Offline CI testability, MLOps, and regression gates:** `chemistry-agents` runs end-to-end on Python 3.12 CPU with `$0` API spend, ships scaffold-split QSAR surrogates with MLflow registry/model cards/PSI+AD monitoring, and enforces 9 CI release criteria.

### Recommendation
**Do not adopt `ChemCrow 0.3.24` as a core DMTA runtime dependency** (legacy `openai==0.27.8` / `langchain==0.0.x` / Python `<3.12` pins and broken out-of-the-box imports create prohibitive maintenance risk). Instead, **own the DMTA loop, standardization, local search, MLOps, and evaluation harness** (`chemistry-agents v2`), and **selectively integrate standalone modern tools** for capabilities ChemCrow pioneered—specifically controlled-chemical biosecurity screening, `molbloom` buyability checks, and modern retrosynthesis engines (`AiZynthFinder` / `ASKCOS` / `IBM RXN` via clean versioned adapters).
