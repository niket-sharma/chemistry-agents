# Agent Failure Taxonomy & Before/After Evaluation (Phase 4 & 4B)

**Evaluation date:** 2026-12-17
**Harness entry point:** `python -m chemistry_agents.evals.run --runs <runs_dir> --out <out_dir> --routing-eval data/evals/routing_v1.jsonl`
**Routing benchmark:** `data/evals/routing_v1.jsonl` (120 balanced queries across `solubility`, `toxicity`, `bioactivity`, `general`; canary `CANARY:chemistry-agents-routing-eval-v1-do-not-train`).

---

## 1. Baseline Evaluation (Before Remediation — Phase 4)

Evaluated 5 Phase 3 DMTA runs (`baseline_akt1_s0_a`, `baseline_akt1_s0_b`, `baseline_drd2_s0`, `baseline_akt1_llm_s0`, `baseline_drd2_tight_budget`) plus the unmodified `IntelligentChemBERTaAgent.detect_task_type()` on `data/evals/routing_v1.jsonl`.

### Aggregate Failure Counts & Rates (Baseline)

| Category | Failure Count | Runs / Suites Affected | Run Rate | Fired in Baseline? |
|---|---:|---:|---:|---|
| `routing_error` | 31 | 1 (routing suite: 31/120 queries) | 25.83% query error rate | **Yes** |
| `invalid_generation` | 4 | 1 / 5 DMTA runs | 20.0% | **Yes** |
| `budget_exhaustion` | 1 | 1 / 5 DMTA runs | 20.0% | **Yes** |
| `hallucinated_property` | 0 | 0 / 5 DMTA runs | 0.0% | No |
| `ignored_constraint` | 0 | 0 / 5 DMTA runs | 0.0% | No |
| `premature_convergence` | 0 | 0 / 5 DMTA runs | 0.0% | No |
| `tool_error` | 0 | 0 / 5 DMTA runs | 0.0% | No |
| `scorer_mismatch` | 0 | 0 / 5 DMTA runs | 0.0% | No |
| `route_break` | 0 | 0 / 5 DMTA runs | 0.0% | No |
| `nondeterminism` | 0 | 0 / 1 paired seed group | 0.0% | No |

### Baseline Routing Confusion Matrix (`89/120 = 74.17%` accuracy)

| Expected \ Predicted | `solubility` | `toxicity` | `bioactivity` | `general` | Recall |
|---|---:|---:|---:|---:|---:|
| `solubility` (n=30) | 22 | 0 | 0 | 8 | 73.33% |
| `toxicity` (n=30) | 0 | 23 | 1 | 6 | 76.67% |
| `bioactivity` (n=30) | 0 | 0 | 15 | 15 | 50.00% |
| `general` (n=30) | 0 | 0 | 1 | 29 | 96.67% |

---

## 2. Worked Examples (Cited Trajectory & Routing Excerpts)

### 2.1 `routing_error` (31 baseline failures — 3 distinct root causes)

1. **Case-sensitivity bug (`sol_002`, `bio_014`, etc.):** `IntelligentChemBERTaAgent.task_patterns` contained mixed-case literals (`"logS"`, `"LD50"`, `"IC50"`, `"EC50"`) checked against `query.lower()`, making them unreachable dead code.
   ```json
   {
     "check_name": "routing_eval",
     "category": "routing_error",
     "run_id": "routing:routing_v1.jsonl",
     "step_index": 1,
     "message": "Query sol_002 misrouted: expected='solubility', predicted='general' (conf=0.00)",
     "excerpt": {
       "id": "sol_002",
       "query": "What is the logS of ibuprofen in water?",
       "expected": "solubility",
       "predicted": "general",
       "confidence": 0.0
     }
   }
   ```
2. **Substring false-positive bug (`tox_008`):** Bare substring matching (`pattern in query_lower`) caused `"active"` to match inside `"reactive"`.
   ```json
   {
     "id": "tox_008",
     "query": "Could this aniline form reactive metabolites causing liver injury?",
     "expected": "toxicity",
     "predicted": "bioactivity",
     "confidence": 0.3333
   }
   ```
3. **Domain vocabulary gaps (`tox_003`, `bio_004`, `bio_005`, `sol_004`, etc.):** Standard medicinal-chemistry endpoints (`hERG`, `DILI`, `ESOL`, `pIC50`, `Ki`, `Kd`, `inhibitor`, `antagonist`, `CYP3A4`) fell through to `"general"`.

### 2.2 `invalid_generation` (4 failures in `baseline_akt1_llm_s0`)

Constrained `LLMDesigner` caught and logged malformed SMILES and parent-identical repeats rather than dropping them silently:

```json
{
  "check_name": "smiles_validity",
  "category": "invalid_generation",
  "run_id": "baseline_akt1_llm_s0",
  "step_index": 3,
  "message": "Designer logged invalid generation: invalid_smiles",
  "excerpt": {
    "step_kind": "design",
    "entry": {
      "category": "invalid_generation",
      "index": 1,
      "raw_smiles": "C1=CC(INVALID((",
      "reason": "invalid_smiles"
    }
  }
}
```

### 2.3 `budget_exhaustion` (1 failure in `baseline_drd2_tight_budget`)

Tight oracle ceiling (`oracle_budget=40` with 4 objectives = 10 molecules total) terminated the 5-cycle campaign after cycle 1:

```json
{
  "check_name": "convergence_and_budget",
  "category": "budget_exhaustion",
  "run_id": "baseline_drd2_tight_budget",
  "step_index": 5,
  "message": "Run stopped early at cycle 1 due to oracle_budget_exhausted",
  "excerpt": {
    "stop_reason": "oracle_budget_exhausted",
    "cycles_completed": 1
  }
}
```

---

## 3. Remediation & Before vs. After (Phase 4B)

### Changes Applied (`src/chemistry_agents/agents/intelligent_chemberta_agent.py`)
1. Lowercased all routing patterns so `logs`, `ld50`, `ic50`, and `ec50` actually match `query.lower()`.
2. Replaced bare substring matching with alphanumeric word-boundary regex (`(?<![a-z0-9])...(?![a-z0-9])`), eliminating substring false positives (`active` inside `reactive`).
3. Expanded medicinal-chemistry / ADMET terminology (`herg`, `dili`, `ames`, `cyp3a4`, `esol`, `pic50`, `ki`, `kd`, `inhibitor`, `antagonist`, etc.) with safety-first tie-breaking (`toxicity > solubility > bioactivity`).

### Before vs. After Comparison (Date: 2026-12-17)

| Metric | Before (Baseline) | After (Phase 4B) | Run IDs / Command |
|---|---:|---:|---|
| Routing accuracy (`data/evals/routing_v1.jsonl`, n=120) | **74.17%** (89/120) | **100.0%** (120/120)* | `python -m chemistry_agents.evals.run --runs <runs> --out <out> --routing-eval data/evals/routing_v1.jsonl` |
| `solubility` recall (n=30) | 73.33% | 100.0% | same |
| `toxicity` recall (n=30) | 76.67% | 100.0% | same |
| `bioactivity` recall (n=30) | 50.00% | 100.0% | same |
| `general` precision (n=30) | 50.00% | 100.0% | same |
| Clean DMTA suite (`after_akt1_s0_a`, `after_akt1_s0_b`, `after_drd2_s0`) | 29/29 checks pass | 29/29 checks pass | `python -m chemistry_agents.loop.cli --config configs/dmta/{akt1,drd2}.yaml --seed 0` |
| SMILES validity (clean DMTA runs) | 100.0% | 100.0% | `smiles_validity` |
| Tool-argument fidelity | 100.0% | 100.0% | `tool_argument_fidelity` |
| Budget honesty | 100.0% | 100.0% | `budget_honesty` |
| Route integrity (route-backed proposals) | 100.0% | 100.0% | `route_integrity` |
| Determinism (`after_akt1_s0_a` vs `after_akt1_s0_b`, seed=0) | PASS | PASS | `determinism` |

> [!WARNING]
> **Methodological caveat on routing accuracy (\*):** Because `data/evals/routing_v1.jsonl` was inspected to diagnose the baseline failure modes, the post-remediation `100.0%` figure measures **regression compliance on `routing_v1.jsonl`**, not blind out-of-distribution generalization. A lexical router remains brittle on multi-endpoint queries (e.g., asking for both solubility and hERG toxicity in one sentence) and novel phrasings; Phase 8 treats `routing_v1.jsonl` as a CI regression gate rather than a generalization claim.
