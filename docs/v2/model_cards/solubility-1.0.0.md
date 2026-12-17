# Model Card — `solubility` (`v1.0.0`)

- **Stage:** `production`
- **Git SHA:** `f819370`
- **Created (UTC):** `2026-12-17T13:38:13.800064+00:00`
- **Data version / checksum:** `curated_offline_esol_n360@sha256:2f4c8cd0becf`
- **Split method:** `bemis_murcko_scaffold`
- **MLflow run ID:** `39c110d2c09541e3a865ab95780829b7`

## Intended Use & Scope

- **Intended use:** Early-stage aqueous solubility (logS proxy) triage and prioritization inside offline DMTA loops for small drug-like organic molecules within the Bemis-Murcko scaffold training domain.
- **Out of scope:** Formulation development, polymorph/salt solubility estimation, or wet-lab assay replacement.

## Evaluation Metrics (Held-Out Scaffold Test Set)

| Metric | Value | 95% Bootstrap CI |
|---|---:|---|
| `mae` | 0.2119 | [0.1784, 0.2620] |
| `mape` | 24.5960 | [13.9224, 42.0826] |
| `mean_residual` | 0.0228 | [-0.0476, 0.0951] |
| `mse` | 0.0767 | [0.0556, 0.1086] |
| `pearson_p_value` | 0.0000 | [0.0000, 0.0000] |
| `pearson_r` | 0.9304 | [0.9019, 0.9516] |
| `r2` | 0.8398 | [0.7853, 0.8719] |
| `rmse` | 0.2770 | [0.2357, 0.3296] |
| `spearman_p_value` | 0.0000 | [0.0000, 0.0000] |
| `spearman_r` | 0.9541 | [0.9180, 0.9684] |
| `std_residual` | 0.2760 | [0.2342, 0.3284] |

## Training Configuration

- `ad_tanimoto_threshold`: `0.3`
- `estimator`: `random_forest`
- `n_estimators`: `60`
- `n_test`: `72`
- `n_train`: `252`
- `n_val`: `36`
- `seed`: `0`
- `task_type`: `regression`

## Applicability Domain

- Computed per prediction via Morgan (r=2, 2048-bit) max Tanimoto similarity to the training set (`chemstore`).
- Predictions with `max_train_tanimoto < 0.3` are flagged `in_applicability_domain=False` and receive a low-confidence warning in gated mode.

## Known Failure Modes

- Out-of-applicability-domain molecules (`max_train_tanimoto < 0.30`) show higher prediction error and trigger a low-confidence warning.
- Single-point QSAR predictions do not model assay heterogeneity, stereoisomer-specific binding cliffs, or formulation effects.
- See `docs/v2/FAILURE_TAXONOMY.md` for system-level agent failure modes.

## Human Oversight & Promotion Policy

- **Oversight requirement:** Medicinal chemist review required before synthesis commitment; out-of-domain predictions (max_train_tanimoto < 0.30) must be verified experimentally.
- **Promotion policy:** Automatic promotion to `production` is prohibited. Candidate versions trained by scheduled retraining open a pull request with updated metrics and model cards and require explicit human review and merge.
