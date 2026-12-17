"""Reproducible scaffold-split training pipeline registering models and model cards (Phase 7).

Usage:
    python -m chemistry_agents.mlops.pipeline --config configs/pipelines/solubility.yaml --seed 0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
import yaml

from ..chemstore.standardize import standardize_smiles
from ..design import BuildingBlockCatalogue, RDKitTransformDesigner, SynthesizableDesigner
from ..design.filters import check_pains, check_reos
from ..loop.orchestrator import _rdkit_esol_proxy
from ..models.qsar_surrogate import QSARSurrogateAgent, QSARSurrogateConfig, scaffold_split
from ..utils.evaluation import ModelEvaluator
from .model_card import write_model_card
from .registry import DEFAULT_REGISTRY_DIR, ModelRegistry, ModelVersionRecord


def _generate_curated_offline_dataset(dataset_kind: str, n_molecules: int = 360) -> Tuple[List[str], List[float], str]:
    """Deterministic offline dataset builder for reproducible CI and clean-checkout training.

    Produces standardized drug-like molecules via Phase 2 reaction enumeration + transforms
    with transparent physics/alert-derived target labels (explicitly tagged in data_version).
    """
    cat = BuildingBlockCatalogue.make_toy_catalogue(size=100)
    synth = SynthesizableDesigner(cat)
    props = synth.enumerate_catalogue(max_products=n_molecules)
    smiles = sorted({p.smiles for p in props})
    if len(smiles) < n_molecules:
        td = RDKitTransformDesigner(apply_filters=False)
        for s in list(smiles)[:40]:
            for p in td.propose([s], n=15, seed=0):
                smiles.append(p.smiles)
        smiles = sorted(set(smiles))[:n_molecules]

    if dataset_kind == "curated_offline_esol":
        targets = [float(_rdkit_esol_proxy(s)) for s in smiles]
        tag = f"curated_offline_esol_n{len(smiles)}"
    elif dataset_kind == "curated_offline_toxicity":
        # Binary structural-alert + high-lipophilicity/low-TPSA Pfizer 3/75 toxicity risk proxy
        targets = []
        for s in smiles:
            mol = Chem.MolFromSmiles(s)
            assert mol is not None
            logp = float(Descriptors.MolLogP(mol))
            tpsa = float(Descriptors.TPSA(mol))
            has_alert = bool(check_pains(s) or check_reos(s))
            pfizer_3_75 = (logp > 3.0) and (tpsa < 75.0)
            targets.append(1.0 if (has_alert or pfizer_3_75) else 0.0)
        tag = f"curated_offline_toxicity_pfizer375_n{len(smiles)}"
    else:
        raise ValueError(f"Unknown curated offline dataset_kind: {dataset_kind!r}")

    return smiles, targets, tag


def _load_pipeline_dataset(data_cfg: Dict[str, Any]) -> Tuple[List[str], List[float], str]:
    source = str(data_cfg.get("source", "curated_offline_esol"))
    if source == "file":
        fpath = Path(data_cfg["path"])
        df = pd.read_parquet(fpath) if fpath.suffix == ".parquet" else pd.read_csv(fpath)
        smi_col = str(data_cfg.get("smiles_column", "smiles"))
        tgt_col = str(data_cfg.get("target_column", "target"))
        raw_smiles = df[smi_col].astype(str).tolist()
        raw_targets = df[tgt_col].astype(float).tolist()
        source_tag = f"{fpath.name}"
    else:
        raw_smiles, raw_targets, source_tag = _generate_curated_offline_dataset(
            source, n_molecules=int(data_cfg.get("n_molecules", 360))
        )

    # Standardize and deduplicate deterministically
    dedup: Dict[str, float] = {}
    for smi, val in zip(raw_smiles, raw_targets):
        rec = standardize_smiles(smi)
        if rec is not None and not np.isnan(val):
            dedup[rec.smiles] = float(val)

    smiles = sorted(dedup.keys())
    targets = [dedup[s] for s in smiles]
    hasher = hashlib.sha256()
    for s, y in zip(smiles, targets):
        hasher.update(f"{s}\t{y:.6f}\n".encode("utf-8"))
    data_version = f"{source_tag}@sha256:{hasher.hexdigest()[:12]}"
    return smiles, targets, data_version


def _bootstrap_metric_cis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    task_type: str,
    *,
    n_boot: int = 200,
    seed: int = 0,
) -> Dict[str, List[float]]:
    """Compute deterministic 95% bootstrap confidence intervals for key metrics."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n < 5:
        return {}
    evaluator = ModelEvaluator(task_type=task_type)
    samples: Dict[str, List[float]] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if task_type == "classification" and len(np.unique(y_true[idx])) < 2:
            continue
        m = evaluator.evaluate_predictions(
            y_true[idx],
            y_pred[idx],
            y_prob[idx] if y_prob is not None else None,
        )
        for k, v in m.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                samples.setdefault(k, []).append(float(v))

    cis: Dict[str, List[float]] = {}
    for k, vals in samples.items():
        if len(vals) >= 10:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            cis[k] = [round(float(lo), 4), round(float(hi), 4)]
    return cis


@dataclass
class PipelineResult:
    """Outputs of one reproducible training pipeline execution."""

    record: ModelVersionRecord
    metrics: Dict[str, float]
    metric_cis: Dict[str, List[float]]
    model_card_path: Path
    n_train: int
    n_val: int
    n_test: int


def run_training_pipeline(
    config_path: Path | str,
    *,
    seed: Optional[int] = None,
    version_override: Optional[str] = None,
    registry_dir: Optional[Path | str] = None,
    model_cards_dir: Optional[Path | str] = None,
    promote_to: Optional[str] = None,
) -> PipelineResult:
    """Execute end-to-end deterministic scaffold-split training, evaluation, and registration."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    run_seed = int(seed if seed is not None else cfg.get("seed", 0))

    model_name = str(cfg["model_name"])
    version = str(version_override or cfg.get("version", "1.0.0"))
    task_type = str(cfg.get("task_type", "regression"))
    estimator = str(cfg.get("estimator", "random_forest"))
    n_estimators = int(cfg.get("n_estimators", 60))
    ad_threshold = float(cfg.get("ad_tanimoto_threshold", 0.30))

    smiles, targets, data_version = _load_pipeline_dataset(cfg.get("data", {}))
    train_idx, val_idx, test_idx = scaffold_split(
        smiles,
        val_frac=float(cfg.get("val_frac", 0.10)),
        test_frac=float(cfg.get("test_frac", 0.20)),
        seed=run_seed,
    )

    train_smiles = [smiles[i] for i in train_idx]
    train_y = [targets[i] for i in train_idx]
    test_smiles = [smiles[i] for i in test_idx]
    test_y = np.asarray([targets[i] for i in test_idx], dtype=np.float64)

    surrogate_cfg = QSARSurrogateConfig(
        property_name=model_name,
        task_type=task_type,
        estimator=estimator,
        n_estimators=n_estimators,
        ad_tanimoto_threshold=ad_threshold,
        seed=run_seed,
    )
    agent = QSARSurrogateAgent(surrogate_config=surrogate_cfg)
    agent.fit(train_smiles, train_y)

    preds_res = agent.predict_batch(test_smiles)
    raw_pred = np.asarray([r.prediction for r in preds_res], dtype=np.float64)

    evaluator = ModelEvaluator(task_type=task_type)
    if task_type == "classification":
        y_true_eval = test_y.astype(np.int64)
        y_pred_eval = (raw_pred >= 0.5).astype(np.int64)
        y_prob_eval: Optional[np.ndarray] = raw_pred
    else:
        y_true_eval = test_y
        y_pred_eval = raw_pred
        y_prob_eval = None

    raw_metrics = evaluator.evaluate_predictions(y_true_eval, y_pred_eval, y_prob_eval)
    metrics = {k: round(float(v), 4) for k, v in raw_metrics.items() if isinstance(v, (int, float)) and np.isfinite(v)}
    metric_cis = _bootstrap_metric_cis(y_true_eval, y_pred_eval, y_prob_eval, task_type, seed=run_seed)

    reg_dir = Path(registry_dir or cfg.get("registry_dir", DEFAULT_REGISTRY_DIR))
    artifact_path = reg_dir / "artifacts" / f"{model_name}-{version}.joblib"
    agent.save_model(artifact_path)

    # Also save reference distribution for drift monitoring
    ref_preds = [r.prediction for r in agent.predict_batch(train_smiles)]
    ref_path = reg_dir / "artifacts" / f"{model_name}-{version}_reference.json"
    ref_path.write_text(
        json.dumps({"smiles": train_smiles, "predictions": ref_preds}, sort_keys=True),
        encoding="utf-8",
    )

    training_config = {
        "estimator": estimator,
        "task_type": task_type,
        "n_estimators": n_estimators,
        "ad_tanimoto_threshold": ad_threshold,
        "seed": run_seed,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
    }

    reg = ModelRegistry(reg_dir)
    record = reg.register(
        model_name=model_name,
        version=version,
        artifact_path=artifact_path,
        data_version=data_version,
        split_method="bemis_murcko_scaffold",
        training_config=training_config,
        metrics=metrics,
        metric_cis=metric_cis,
        stage="dev",
        extra={"reference_path": str(ref_path)},
    )

    cards_dir = Path(model_cards_dir or cfg.get("model_cards_dir", "docs/v2/model_cards"))
    default_oos = "Clinical safety or regulatory decision-making without wet-lab assay."
    card_path = write_model_card(
        record,
        out_dir=cards_dir,
        intended_use=str(cfg.get("intended_use", f"Offline screening surrogate for {model_name}.")),
        out_of_scope=str(cfg.get("out_of_scope", default_oos)),
        oversight_requirement=str(
            cfg.get("oversight_requirement", "Medicinal chemist review required before synthesis commitment.")
        ),
    )
    # Persist model_card_path back into registry record
    record = reg.register(
        model_name=model_name,
        version=version,
        artifact_path=artifact_path,
        data_version=data_version,
        split_method="bemis_murcko_scaffold",
        training_config=training_config,
        metrics=metrics,
        metric_cis=metric_cis,
        stage=record.stage,
        model_card_path=str(card_path),
        extra={"reference_path": str(ref_path)},
    )

    if promote_to is not None:
        record = reg.promote(model_name, version, promote_to)
        # Re-render card with updated stage
        write_model_card(
            record,
            out_dir=cards_dir,
            intended_use=str(cfg.get("intended_use", f"Offline screening surrogate for {model_name}.")),
            out_of_scope=str(cfg.get("out_of_scope", default_oos)),
            oversight_requirement=str(
                cfg.get("oversight_requirement", "Medicinal chemist review required before synthesis commitment.")
            ),
        )

    return PipelineResult(
        record=record,
        metrics=metrics,
        metric_cis=metric_cis,
        model_card_path=card_path,
        n_train=len(train_idx),
        n_val=len(val_idx),
        n_test=len(test_idx),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible scaffold-split QSAR training pipeline.")
    parser.add_argument("--config", required=True, help="Pipeline YAML config path")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic seed override")
    parser.add_argument("--registry-dir", default=None, help="Registry directory override")
    parser.add_argument("--model-cards-dir", default=None, help="Model cards output directory override")
    parser.add_argument(
        "--promote",
        choices=["dev", "staging", "production"],
        default=None,
        help="Optional explicit human stage promotion after registration",
    )
    args = parser.parse_args(argv)

    res = run_training_pipeline(
        args.config,
        seed=args.seed,
        registry_dir=args.registry_dir,
        model_cards_dir=args.model_cards_dir,
        promote_to=args.promote,
    )
    print(
        json.dumps(
            {
                "model_name": res.record.model_name,
                "version": res.record.version,
                "stage": res.record.stage,
                "data_version": res.record.data_version,
                "n_train": res.n_train,
                "n_val": res.n_val,
                "n_test": res.n_test,
                "metrics": res.metrics,
                "metric_cis": res.metric_cis,
                "model_card_path": str(res.model_card_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
