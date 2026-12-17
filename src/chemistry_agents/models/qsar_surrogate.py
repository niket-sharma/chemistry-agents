"""Reproducible Morgan-FP + RDKit descriptor QSAR surrogate predictors (Phase 2.5).

Provides fast, deterministic, CPU-friendly ``BaseChemistryAgent`` predictors with:
- Bemis-Murcko scaffold splits and strict temporal splits (``year <= N``)
- Calibrated ensemble uncertainty (tree std) and Tanimoto applicability domain
- Joblib checkpoint persistence for Phase 3 DMTA loops, Phase 6 replay, and Phase 7 MLOps
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..agents.base_agent import AgentConfig, BaseChemistryAgent, PredictionResult
from ..telemetry.chem import canonical


@dataclass
class QSARSurrogateConfig:
    """Configuration for a reproducible QSAR surrogate model."""

    property_name: str = "activity"
    task_type: str = "regression"  # "regression" | "classification"
    estimator: str = "random_forest"  # "random_forest" | "ridge" | "hist_gbm"
    fp_radius: int = 2
    fp_bits: int = 2048
    include_descriptors: bool = True
    n_estimators: int = 100
    ad_tanimoto_threshold: float = 0.3
    seed: int = 0


def _morgan_generator(radius: int, fp_bits: int) -> Any:
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_bits)


def _compute_descriptors(mol: Chem.Mol) -> np.ndarray:
    return np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            float(Descriptors.NumHDonors(mol)),
            float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(rdMolDescriptors.CalcFractionCSP3(mol)),
        ],
        dtype=np.float32,
    )


def featurize_smiles(
    smiles: str,
    *,
    radius: int = 2,
    fp_bits: int = 2048,
    include_descriptors: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[Any]]:
    """Return ``(feature_vector, morgan_bitvect)`` for ``smiles``, or ``(None, None)``."""
    canon = canonical(smiles)
    if canon is None:
        return None, None
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None, None

    gen = _morgan_generator(radius, fp_bits)
    bitvect = gen.GetFingerprint(mol)
    fp_arr = np.zeros((fp_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bitvect, fp_arr)
    if include_descriptors:
        desc = _compute_descriptors(mol)
        return np.concatenate([fp_arr, desc]), bitvect
    return fp_arr, bitvect


def scaffold_split(
    smiles_list: Sequence[str],
    *,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 0,
) -> Tuple[List[int], List[int], List[int]]:
    """Deterministic Bemis-Murcko scaffold split (zero scaffold overlap across splits)."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            scaf = f"__invalid_{idx}"
        else:
            try:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            except Exception:
                scaf = ""
            if not scaf:
                scaf = canonical(smi) or f"__acyclic_{idx}"
        groups[scaf].append(idx)

    # Sort deterministically by scaffold string, then break ties / shuffle with seed
    scaffold_sets = [groups[k] for k in sorted(groups.keys())]
    rng = random.Random(seed)
    rng.shuffle(scaffold_sets)
    # Place largest scaffolds first (standard MoleculeNet convention) for balanced sizes
    scaffold_sets.sort(key=len, reverse=True)

    n_total = len(smiles_list)
    n_test_target = int(round(n_total * test_frac))
    n_val_target = int(round(n_total * val_frac))
    n_train_target = max(1, n_total - n_test_target - n_val_target)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for group in scaffold_sets:
        if len(train_idx) + len(group) <= n_train_target or not train_idx:
            train_idx.extend(group)
        elif len(val_idx) + len(group) <= n_val_target:
            val_idx.extend(group)
        else:
            test_idx.extend(group)

    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def temporal_split(
    years: Sequence[int],
    split_year: int,
) -> Tuple[List[int], List[int]]:
    """Strict temporal split returning ``(prior_indices [year <= split_year], future_indices [year > split_year])``."""
    prior = [i for i, yr in enumerate(years) if int(yr) <= int(split_year)]
    future = [i for i, yr in enumerate(years) if int(yr) > int(split_year)]
    return prior, future


class QSARSurrogateAgent(BaseChemistryAgent):
    """Fast, deterministic QSAR surrogate implementing ``BaseChemistryAgent``."""

    def __init__(
        self,
        surrogate_config: Optional[QSARSurrogateConfig] = None,
        agent_config: Optional[AgentConfig] = None,
    ) -> None:
        super().__init__(agent_config or AgentConfig(device="cpu", log_level="WARNING"))
        self.surrogate_config = surrogate_config or QSARSurrogateConfig()
        self._train_bitvects: List[Any] = []
        self._train_smiles: List[str] = []
        self._fit_metadata: Dict[str, Any] = {}

    def _build_estimator(self) -> Any:
        cfg = self.surrogate_config
        if cfg.task_type == "regression":
            if cfg.estimator == "random_forest":
                return RandomForestRegressor(
                    n_estimators=cfg.n_estimators,
                    max_features="sqrt",
                    random_state=cfg.seed,
                    n_jobs=1,
                )
            if cfg.estimator == "ridge":
                return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
            if cfg.estimator == "hist_gbm":
                return HistGradientBoostingRegressor(random_state=cfg.seed)
        elif cfg.task_type == "classification":
            if cfg.estimator == "random_forest":
                return RandomForestClassifier(
                    n_estimators=cfg.n_estimators,
                    random_state=cfg.seed,
                    n_jobs=1,
                )
            if cfg.estimator == "ridge":
                return Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("model", LogisticRegression(max_iter=500, random_state=cfg.seed)),
                    ]
                )
            if cfg.estimator == "hist_gbm":
                return HistGradientBoostingClassifier(random_state=cfg.seed)
        raise ValueError(f"Unsupported task_type/estimator: {cfg.task_type!r} / {cfg.estimator!r}")

    def fit(self, smiles_list: Sequence[str], y: Sequence[float]) -> Dict[str, Any]:
        """Fit surrogate predictor on SMILES + targets deterministically."""
        cfg = self.surrogate_config
        features: List[np.ndarray] = []
        targets: List[float] = []
        bitvects: List[Any] = []
        valid_smiles: List[str] = []

        for smi, target in zip(smiles_list, y):
            feat, bv = featurize_smiles(
                smi,
                radius=cfg.fp_radius,
                fp_bits=cfg.fp_bits,
                include_descriptors=cfg.include_descriptors,
            )
            if feat is not None and bv is not None and not np.isnan(target):
                features.append(feat)
                targets.append(float(target))
                bitvects.append(bv)
                valid_smiles.append(canonical(smi) or smi)

        if len(features) < 2:
            raise ValueError("QSARSurrogateAgent.fit requires at least 2 valid molecules.")

        X = np.vstack(features)
        y_arr = np.asarray(targets, dtype=np.float64)
        if cfg.task_type == "classification":
            y_arr = y_arr.astype(np.int64)

        self.model = self._build_estimator()
        self.model.fit(X, y_arr)
        self._train_bitvects = bitvects
        self._train_smiles = valid_smiles
        self.is_loaded = True
        self.clear_cache()

        self._fit_metadata = {
            "property_name": cfg.property_name,
            "task_type": cfg.task_type,
            "estimator": cfg.estimator,
            "n_train": len(features),
            "feature_dim": int(X.shape[1]),
            "seed": cfg.seed,
        }
        return dict(self._fit_metadata)

    def _max_train_tanimoto(self, bitvect: Any) -> float:
        if not self._train_bitvects or bitvect is None:
            return 0.0
        sims = DataStructs.BulkTanimotoSimilarity(bitvect, self._train_bitvects)
        return float(max(sims)) if sims else 0.0

    def _predict_from_features(
        self, X: np.ndarray, bitvects: List[Any]
    ) -> Tuple[np.ndarray, np.ndarray, List[Optional[float]]]:
        cfg = self.surrogate_config
        assert self.model is not None

        stds: List[Optional[float]] = [None] * len(X)
        if cfg.task_type == "classification":
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(X)
                preds = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
                confs = np.maximum(preds, 1.0 - preds)
            else:
                preds = self.model.predict(X).astype(np.float64)
                confs = np.array([self._max_train_tanimoto(bv) for bv in bitvects], dtype=np.float64)
            return preds, confs, stds

        preds = self.model.predict(X).astype(np.float64)
        if isinstance(self.model, RandomForestRegressor):
            tree_preds = np.vstack([tree.predict(X) for tree in self.model.estimators_])
            tree_stds = np.std(tree_preds, axis=0)
            confs = 1.0 / (1.0 + tree_stds)
            stds = [float(s) for s in tree_stds]
        else:
            confs = np.array([max(0.1, self._max_train_tanimoto(bv)) for bv in bitvects], dtype=np.float64)
        return preds, confs, stds

    def predict_single(self, smiles: str) -> PredictionResult:
        """Predict property and calibrated confidence + applicability domain for one molecule."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("QSARSurrogateAgent model not fitted or loaded.")

        cfg = self.surrogate_config
        feat, bv = featurize_smiles(
            smiles,
            radius=cfg.fp_radius,
            fp_bits=cfg.fp_bits,
            include_descriptors=cfg.include_descriptors,
        )
        if feat is None or bv is None:
            return PredictionResult(
                smiles=smiles,
                prediction=0.0,
                confidence=0.0,
                additional_info={"error": "Invalid SMILES", "property_name": cfg.property_name},
            )

        X = feat.reshape(1, -1)
        preds, confs, stds = self._predict_from_features(X, [bv])
        max_tc = self._max_train_tanimoto(bv)

        return PredictionResult(
            smiles=smiles,
            prediction=float(preds[0]),
            confidence=float(confs[0]),
            additional_info={
                "property_name": cfg.property_name,
                "task_type": cfg.task_type,
                "estimator": cfg.estimator,
                "uncertainty_std": stds[0],
                "max_train_tanimoto": max_tc,
                "in_applicability_domain": max_tc >= cfg.ad_tanimoto_threshold,
            },
        )

    def _predict_batch_impl(self, smiles_list: List[str]) -> List[PredictionResult]:
        if not self.is_loaded or self.model is None:
            raise RuntimeError("QSARSurrogateAgent model not fitted or loaded.")

        cfg = self.surrogate_config
        valid_feats: List[np.ndarray] = []
        valid_bvs: List[Any] = []
        valid_indices: List[int] = []

        results: List[Optional[PredictionResult]] = [None] * len(smiles_list)
        for idx, smi in enumerate(smiles_list):
            feat, bv = featurize_smiles(
                smi,
                radius=cfg.fp_radius,
                fp_bits=cfg.fp_bits,
                include_descriptors=cfg.include_descriptors,
            )
            if feat is None or bv is None:
                results[idx] = PredictionResult(
                    smiles=smi,
                    prediction=0.0,
                    confidence=0.0,
                    additional_info={"error": "Invalid SMILES", "property_name": cfg.property_name},
                )
            else:
                valid_feats.append(feat)
                valid_bvs.append(bv)
                valid_indices.append(idx)

        if valid_feats:
            X = np.vstack(valid_feats)
            preds, confs, stds = self._predict_from_features(X, valid_bvs)
            for pos, orig_idx in enumerate(valid_indices):
                max_tc = self._max_train_tanimoto(valid_bvs[pos])
                results[orig_idx] = PredictionResult(
                    smiles=smiles_list[orig_idx],
                    prediction=float(preds[pos]),
                    confidence=float(confs[pos]),
                    additional_info={
                        "property_name": cfg.property_name,
                        "task_type": cfg.task_type,
                        "estimator": cfg.estimator,
                        "uncertainty_std": stds[pos],
                        "max_train_tanimoto": max_tc,
                        "in_applicability_domain": max_tc >= cfg.ad_tanimoto_threshold,
                    },
                )

        return [r for r in results if r is not None]

    def save_model(self, model_path: Path | str) -> Path:
        """Persist fitted surrogate, config, and training SMILES (for AD recomputation)."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Cannot save an unfitted QSARSurrogateAgent.")
        out_path = Path(model_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "surrogate_config": asdict(self.surrogate_config),
            "model": self.model,
            "train_smiles": self._train_smiles,
            "fit_metadata": self._fit_metadata,
        }
        joblib.dump(payload, out_path)
        return out_path

    def load_model(self, model_path: Optional[str] = None, *, registry_dir: Optional[Path | str] = None) -> None:
        """Load a persisted QSAR surrogate checkpoint from a filesystem path or ``model@stage`` registry spec."""
        resolved = model_path or self.config.model_path
        if not resolved:
            raise ValueError("QSARSurrogateAgent.load_model requires a model_path.")
        resolved_str = str(resolved)
        if "@" in resolved_str and not Path(resolved_str).exists():
            import os

            from ..mlops.registry import DEFAULT_REGISTRY_DIR, ModelRegistry

            reg_dir = registry_dir or os.getenv("CHEMISTRY_AGENTS_REGISTRY_DIR", str(DEFAULT_REGISTRY_DIR))
            artifact_path, _ = ModelRegistry(reg_dir, enable_mlflow=False).resolve(resolved_str)
            resolved_str = str(artifact_path)
        payload = joblib.load(resolved_str)
        self.surrogate_config = QSARSurrogateConfig(**payload["surrogate_config"])
        self.model = payload["model"]
        self._train_smiles = list(payload.get("train_smiles", []))
        self._fit_metadata = dict(payload.get("fit_metadata", {}))

        gen = _morgan_generator(self.surrogate_config.fp_radius, self.surrogate_config.fp_bits)
        self._train_bitvects = []
        for smi in self._train_smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                self._train_bitvects.append(gen.GetFingerprint(mol))

        self.is_loaded = True
        self.clear_cache()
