# MLOps & Model Lifecycle (`chemistry_agents.mlops`)

This document describes the reproducible training, versioned model registry, production drift and applicability-domain monitoring, human-gated retraining workflow, and containerized serving stack implemented in Phase 7.

---

## 1. Model Lifecycle Architecture

```mermaid
flowchart LR
    CFG["Pipeline YAML\n(configs/pipelines/*.yaml)"] --> PIPE["pipeline.py\nStandardize -> Bemis-Murcko Split\n-> Train -> ModelEvaluator + 95% CIs"]
    PIPE --> REG["ModelRegistry (registry.py)\nJSON Manifest + MLflow Mirror\nStage: dev"]
    PIPE --> CARD["Model Card\n(docs/v2/model_cards/<name>-<ver>.md)"]
    REG -->|"Explicit human promotion\n(requires model card)"| PROD["Stage: production\n(model_name@production)"]
    PROD --> SERVE["FastAPI Service (serve.py)\n/health & /predict\n(Dockerfile)"]
    PROD --> AGENT["QSARSurrogateAgent\nload_model('model@production')"]
    SERVE --> MON["ModelMonitor (monitoring.py)\nPrediction PSI | Descriptor PSI\nScaffold Shift | ChemStore AD"]
    MON -->|"Drift alert or weekly cron"| RET["retrain.py & retrain.yml\nTrains dev candidate + PR diff\n(NEVER auto-promotes)"]
    RET -->|"Human review & merge"| PROD
```

---

## 2. Registered Production Predictors

Both predictors are trained deterministically from `--seed 0` using Bemis–Murcko scaffold splits (`0` scaffold overlap across train/val/test, `n_train=252 / n_val=36 / n_test=72`), evaluated via `ModelEvaluator` with 200-sample bootstrap 95% CIs, and registered with generated model cards:

| Predictor | Version | Stage | Data Version (SHA-256) | Held-Out Scaffold Metrics | Model Card |
|---|---|---|---|---|---|
| `solubility` | `1.0.0` | `production` | `curated_offline_esol_n360@sha256:2f4c8cd0becf` | `RMSE = 0.2770` `[0.2357, 0.3296]`, `MAE = 0.2119` `[0.1784, 0.2620]`, `R² = 0.8398` `[0.7853, 0.8719]`, `Spearman r = 0.9541` | [solubility-1.0.0.md](model_cards/solubility-1.0.0.md) |
| `toxicity` | `1.0.0` | `production` | `curated_offline_toxicity_pfizer375_n360@sha256:a67d39a8e03e` | `ROC-AUC = 0.9868` `[0.9443, 1.0000]`, `F1 = 0.9342` `[0.8604, 0.9854]`, `Accuracy = 0.9444` `[0.8889, 0.9861]` | [toxicity-1.0.0.md](model_cards/toxicity-1.0.0.md) |

Reproduce either model bit-for-bit on CPU with no network access:

```bash
python -m chemistry_agents.mlops.pipeline --config configs/pipelines/solubility.yaml --seed 0 --promote production
python -m chemistry_agents.mlops.pipeline --config configs/pipelines/toxicity.yaml --seed 0 --promote production
```

Agents resolve `model_name@production` (or any explicit `model_name@version`) via `ModelRegistry` while preserving backward-compatible direct filesystem paths:

```python
from chemistry_agents.mlops import load_agent_from_spec
agent, record = load_agent_from_spec("solubility@production")
```

---

## 3. Promotion Policy (Human-Merge Only)

- **Automatic promotion to `production` is strictly prohibited.** Scientific predictors inform wet-lab synthesis and triage decisions; silently promoting a retrained checkpoint on an automated metric bump risks masking scaffold-specific regressions, assay shifts, or applicability-domain shrinkage.
- Every call to `pipeline.py` without `--promote` and every call to `retrain.py` registers the new version in stage `dev` only.
- `ModelRegistry.promote(..., "production")` refuses to promote any model version that lacks a generated model card (`model_card_path`).
- Promoting a candidate version requires a human reviewer to inspect the candidate model card, held-out scaffold metrics + 95% CIs, and metric diff PR, then explicitly merge/promote.
- Binary model artifacts (`*.joblib`, `*.pt`, `models/registry/`) are gitignored and never committed to git; only configs, code, and model cards live in version control.

---

## 4. Monitoring & Drift Thresholds

Thresholds are configured in `configs/monitoring.yaml` and enforced by `chemistry_agents.mlops.monitoring.ModelMonitor`:

| Signal | Config Key | Threshold | Justification |
|---|---|---:|---|
| Prediction drift (warning) | `prediction_psi_warn` | `0.15` | Standard PSI early-warning zone indicating moderate shift in predicted property distribution relative to training reference quantiles. |
| Prediction drift (alert) | `prediction_psi_alert` | `0.25` | Standard PSI actionable-shift cutoff (`>= 0.25`) warranting a retraining review. |
| Input descriptor drift | `descriptor_psi_alert` | `0.25` | Monitors MW, LogP, and TPSA distributions separately so chemical series drift is detected even if predictions stay near the mean. |
| Scaffold novelty shift | `novel_scaffold_rate_alert` | `0.70` | Alerts when ≥70% of incoming Bemis–Murcko scaffolds are unseen in training, signaling exploration outside trained chemotypes. |
| Per-call applicability domain | `ad_min_tanimoto` | `0.30` | Morgan (`r=2`, 2048-bit) max Tanimoto to the training set via `chemstore`. Below `0.30`, molecular similarity is near random background for drug-like libraries; in `gated` mode `annotate_prediction()` attaches `low_confidence_warning` and caps confidence at `0.30`. |

When any batch threshold is breached, `ModelMonitor.evaluate_batch_drift()` writes a structured JSON alert record (`alert_<model>.json`) to the configured alert directory.

---

## 5. Retraining Runbook

1. **Scheduled check (`.github/workflows/retrain.yml`):** Runs weekly (`0 6 * * 1` UTC) in **dry-run mode** by default, or manually via `workflow_dispatch`.
2. **Candidate build:** Runs `python -m chemistry_agents.mlops.retrain --config <yaml> --seed <seed>`, which trains a candidate version (`<ver>-candidate` when `<ver>` is already in production), leaves the live `production` version untouched, updates the candidate model card, and writes a Markdown metric-diff summary.
3. **Opening a review PR:** When triggered via `workflow_dispatch` with `dry_run=false`, `peter-evans/create-pull-request` opens a PR containing only the updated model card and metric diff (no binary weights).
   > [!NOTE]
   > GitHub Actions prevents PRs created with the default `GITHUB_TOKEN` from automatically triggering `on: pull_request` CI workflows (anti-recursion safeguard). Either trigger CI manually via `workflow_dispatch` / closing-and-reopening the PR, or configure a dedicated repository PAT if automatic PR checks on bot-opened retraining PRs are required.
4. **Human promotion:** After reviewing held-out scaffold CIs, applicability domain, and failure modes, the maintainer merges the PR and promotes the validated artifact via `--promote production` or `ModelRegistry.promote()`.

---

## 6. Containerized Serving Smoke Test

`Dockerfile` builds a CPU-only Python 3.12 image running `uvicorn chemistry_agents.mlops.serve:create_app --factory` on port `8000` with two endpoints:

- `GET /health` — returns `status`, `model_spec`, `model_name`, `version`, and `stage`.
- `POST /predict` — accepts `{"smiles": "..."}` and returns `prediction`, `confidence`, `in_applicability_domain`, `max_train_tanimoto`, `warning`, and `model_version` (returning HTTP `422` on invalid SMILES).

```bash
docker build -t chemistry-agents-serve .
docker run --rm -p 8000:8000 chemistry-agents-serve
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"smiles": "CC(=O)Oc1ccccc1C(=O)O"}'
```
