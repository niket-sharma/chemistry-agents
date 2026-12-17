# Model Card — `toxicity` (`v1.0.0`)

- **Stage:** `production`
- **Git SHA:** `f819370`
- **Created (UTC):** `2026-12-17T13:38:17.700590+00:00`
- **Data version / checksum:** `curated_offline_toxicity_pfizer375_n360@sha256:a67d39a8e03e`
- **Split method:** `bemis_murcko_scaffold`
- **MLflow run ID:** `e65ffcb5180a4c978d48ab801839e0c9`

## Intended Use & Scope

- **Intended use:** Early-stage medicinal chemistry hazard triage combining structural alerts (PAINS/REOS) and lipophilicity/TPSA liability (Pfizer 3/75 rule proxy) to deprioritize high-risk analogs.
- **Out of scope:** Preclinical safety assessment, regulatory toxicology filings, organ-specific toxicity prediction, or replacement of in vitro/in vivo toxicology assays.

## Evaluation Metrics (Held-Out Scaffold Test Set)

| Metric | Value | 95% Bootstrap CI |
|---|---:|---|
| `accuracy` | 0.9444 | [0.8889, 0.9861] |
| `f1` | 0.9342 | [0.8604, 0.9854] |
| `precision` | 0.9477 | [0.8911, 0.9863] |
| `recall` | 0.9444 | [0.8889, 0.9861] |
| `roc_auc` | 0.9868 | [0.9443, 1.0000] |

## Training Configuration

- `ad_tanimoto_threshold`: `0.3`
- `estimator`: `random_forest`
- `n_estimators`: `60`
- `n_test`: `72`
- `n_train`: `252`
- `n_val`: `36`
- `seed`: `0`
- `task_type`: `classification`

## Applicability Domain

- Computed per prediction via Morgan (r=2, 2048-bit) max Tanimoto similarity to the training set (`chemstore`).
- Predictions with `max_train_tanimoto < 0.3` are flagged `in_applicability_domain=False` and receive a low-confidence warning in gated mode.

## Known Failure Modes

- Out-of-applicability-domain molecules (`max_train_tanimoto < 0.30`) show higher prediction error and trigger a low-confidence warning.
- Single-point QSAR predictions do not model assay heterogeneity, stereoisomer-specific binding cliffs, or formulation effects.
- See `docs/v2/FAILURE_TAXONOMY.md` for system-level agent failure modes.

## Human Oversight & Promotion Policy

- **Oversight requirement:** Mandatory toxicologist / medicinal chemist review for any flagged compound; negative predictions do NOT establish safety.
- **Promotion policy:** Automatic promotion to `production` is prohibited. Candidate versions trained by scheduled retraining open a pull request with updated metrics and model cards and require explicit human review and merge.
