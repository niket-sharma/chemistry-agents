# Retrospective Campaign Replay Results — AKT1 (`CHEMBL4282`) (Phase 6)

**Date:** 2026-12-17
**Dataset:** ChEMBL_37 (released `2026-05-01`, licence CC BY-SA 3.0), target `CHEMBL4282` (AKT1), 6,146 raw IC50/Ki records → **3,472 unique standardized compounds** (`2000–2025`), SHA-256 `d327ca619c7a284f9e336b0a5170fadfe1c1ae4dcbac67ac7c16bdfe92a256ee`.
**Temporal split:** `first_year <= 2015` (**Prior:** `n = 2,734`, `1,351` actives at `pChEMBL >= 7.0`, `49.41%`) vs. `first_year > 2015` (**Held-out future:** `n = 738`, `430` actives, `58.27%`, spanning `2016–2025`). Zero SMILES or InChIKey overlap.
**Seeds:** 5 seeds (`0, 1, 2, 3, 4`); all metrics reported as `mean ± std`.
**Committed artifact:** [benchmarks/replay/akt1_results.json](../../benchmarks/replay/akt1_results.json).

### Reproducibility (2 commands from a clean checkout)

```bash
python scripts/download_chembl.py --target CHEMBL4282 --out data/chembl/akt1
python scripts/run_phase6_replay.py --data data/chembl/akt1/bioactivity.parquet \
  --meta data/chembl/akt1/metadata.json --split-year 2015 --seeds 0 1 2 3 4 \
  --out benchmarks/replay/akt1_results.json
```

---

## 1. Pool-Based Active-Learning DMTA Replay (Hard Experimental Ground Truth)

Each method selects `100` compounds (`10 cycles × 10/cycle` for the active DMTA loop) from the `738` held-out `2016–2025` AKT1 compounds with real experimental `pChEMBL` outcomes (`active >= 7.0`, base rate `58.27%`).

| Method | Active Hit Rate (%) | Actives Found (/100) | Active Recall (/430) | Enrichment Factor | Mean pChEMBL |
|---|---:|---:|---:|---:|---:|
| `dmta_ucb_agent` (10-cycle online RF + UCB) | **92.0 ± 1.4%** | 92.0 ± 1.4 | 21.39 ± 0.33% | **1.581 ± 0.023×** | **8.010 ± 0.018** |
| `baseline_static_greedy` (prior-only RF) | **92.6 ± 1.1%** | 92.6 ± 1.1 | 21.54 ± 0.27% | **1.588 ± 0.020×** | **8.032 ± 0.024** |
| `baseline_prior_nn` (`chemstore` Tanimoto NN) | **92.0 ± 0.0%** | 92.0 ± 0.0 | 21.40 ± 0.00% | **1.578 ± 0.000×** | 7.905 ± 0.000 |
| `baseline_random` (uniform pool sampling) | 59.4 ± 6.0% | 59.4 ± 6.0 | 13.81 ± 1.39% | 1.023 ± 0.101× | 7.181 ± 0.086 |

**Finding:** All three prior-trained selection policies strongly beat random (`~92%` vs. `59.4%` active hit rate; `+0.83` pChEMBL ≈ 6.8× lower median IC50). On AKT1 specifically, online UCB ties static greedy within 0.5 standard deviations (`1.581×` vs. `1.588×` EF) because `2016–2025` AKT1 publications largely elaborate established `2000–2015` kinase chemotypes, so UCB's uncertainty exploration pays a tiny exploitation tax rather than discovering unseen scaffold islands.

---

## 2. De Novo Analog Replay & Mined-Transform Ablation

Seeded strictly with the top 5 prior (`<= 2015`) AKT1 compounds and guided by the prior-only RF surrogate (`3 cycles × 20 proposals = 60 unique proposals/seed`, 5 seeds). Part B mined **1,852** single-cut MMPs strictly from the `<= 2015` prior set and exported the top **30** positive-delta rules ([DESIGN_RULES.md](DESIGN_RULES.md)) back into `RDKitTransformDesigner`.

| Method | Exact Rediscovery | Scaffold Rediscovery | NN Active (`Tc ≥ 0.70`) | Mean Max-Tc to Future Active | Novel & Plausible Count* |
|---|---:|---:|---:|---:|---:|
| `dmta_without_mined_mmp` (curated + synth) | 0.00% | 0.00% | 0.00% | 0.3426 ± 0.0098 | 60.0 ± 0.0 |
| `dmta_with_mined_mmp` (+ 30 mined rules) | 0.00% | 0.00% | 0.00% | **0.3428 ± 0.0103** | 60.0 ± 0.0 |
| `baseline_greedy_hill_climb` | 0.00% | 0.00% | 0.00% | 0.3173 ± 0.0104 | 60.0 ± 0.0 |
| `baseline_random_enum` (1-step transforms) | 0.00% | 0.75% | 1.33 ± 1.39% | 0.4354 ± 0.0091 | 60.0 ± 0.0 |
| `baseline_prior_nn` (retrieved prior NNs) | 0.00% | 0.75% | 10.00 ± 0.00% | 0.3916 ± 0.0000 | 55.0 ± 0.0 |

*\*Novel-and-plausible reports count of proposals absent from the future set passing PAINS and property-window filters; **no biological efficacy claim is made**.*

### Ablation Interpretation (Honest Null Result)
- **Mined-transform ablation delta (`with` vs. `without`):** `+0.0002` mean max-Tc (`0.3428` vs. `0.3426`, completely within `±0.010` seed noise).
- **Why the delta is null here (and why `random_enum` had higher mean Tc):**
  1. **Rule-matching specificity:** The top 30 mined AKT1 MMPs are larger series-specific R-group swaps (e.g., `C1CCC([*:1])CC1 -> C1CC([*:1])CCN1`, `Nc1cc([*:1])ncn1 -> Nc1ncnc([*:1])c1Cl`) that only fire when a parent compound contains that exact LHS motif, and mined rules were appended behind the 39 general curated rules.
  2. **Multi-cycle drift & generic toy building blocks:** `DMTALoop` allocated 25% of proposals to `SynthesizableDesigner` over the generic 100-building-block toy catalogue (not kinase-focused fragments) and iterated 3 hops away from the starting 5 seeds, whereas 1-step `random_enum` stays within 1 edit of the starting prior actives.
  3. **Exact rediscovery is 0% across all de novo methods:** With 60 local edits over a 430-compound future set, verbatim SMILES collision is negligible — confirming that **pool-based retrospective replay** (Section 1) is the reliable ground-truth signal while de novo replay requires scaffold/nearest-neighbor metrics.

---

## 3. Threats to Validity

1. **Pretrained / LLM training-data leakage:** This Phase 6 replay intentionally ran **without any LLM designer** (using only the strictly time-split `<= 2015` RF surrogate, RDKit transforms, and time-split MMPs) specifically to eliminate pretrained-LLM temporal leakage. If an LLM designer is added to retrospective replay in future work, its training corpus almost certainly contains `2016–2025` ChEMBL AKT1 publications — any LLM replay result would require a pre-cutoff model or a memorization probe and must be flagged as potentially leaked.
2. **Assay and curation heterogeneity:** ChEMBL aggregates IC50 and Ki values across diverse biochemical and cellular assay formats; collapsing duplicate SMILES to median `pChEMBL` and earliest `document_year` reduces noise but does not normalize assay conditions.
3. **Publication and survivorship bias:** ChEMBL records predominantly reflect compounds medicinal chemists chose to synthesize and publish (`58.3%` active base rate in `2016–2025` AKT1), not a random chemical library.
4. **No biological validity claim for de novo proposals:** Similarity to historical actives (`Tc`) and passing PAINS/property filters measure structural plausibility relative to historical medchem, never in-vitro potency or clinical efficacy.
