"""Production model monitoring: prediction drift (PSI), input/scaffold drift, and applicability domain."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
import yaml

from ..agents.base_agent import PredictionResult
from ..chemstore.fpstore import batch_smiles_to_packed_fps, smiles_to_packed_fp
from ..chemstore.tanimoto import batch_tanimoto

DEFAULT_MONITORING_CONFIG = Path("configs/monitoring.yaml")


@dataclass
class MonitoringThresholds:
    """Alert thresholds loaded from ``configs/monitoring.yaml``."""

    prediction_psi_warn: float = 0.15
    prediction_psi_alert: float = 0.25
    descriptor_psi_alert: float = 0.25
    novel_scaffold_rate_alert: float = 0.70
    ad_min_tanimoto: float = 0.30

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_MONITORING_CONFIG) -> "MonitoringThresholds":
        p = Path(path)
        if not p.exists():
            return cls()
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        th = raw.get("thresholds", raw)
        return cls(
            prediction_psi_warn=float(th.get("prediction_psi_warn", 0.15)),
            prediction_psi_alert=float(th.get("prediction_psi_alert", 0.25)),
            descriptor_psi_alert=float(th.get("descriptor_psi_alert", 0.25)),
            novel_scaffold_rate_alert=float(th.get("novel_scaffold_rate_alert", 0.70)),
            ad_min_tanimoto=float(th.get("ad_min_tanimoto", 0.30)),
        )


def population_stability_index(
    reference: Sequence[float],
    incoming: Sequence[float],
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and incoming distributions."""
    ref = np.asarray(reference, dtype=np.float64)
    inc = np.asarray(incoming, dtype=np.float64)
    if len(ref) < 2 or len(inc) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    inc_counts, _ = np.histogram(inc, bins=edges)
    ref_pct = np.clip(ref_counts / max(1, len(ref)), eps, 1.0)
    inc_pct = np.clip(inc_counts / max(1, len(inc)), eps, 1.0)
    psi = float(np.sum((inc_pct - ref_pct) * np.log(inc_pct / ref_pct)))
    return round(max(0.0, psi), 6)


def _extract_descriptors_and_scaffolds(smiles_list: Sequence[str]) -> Dict[str, Any]:
    mws: List[float] = []
    logps: List[float] = []
    tpsas: List[float] = []
    scaffolds: List[str] = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            continue
        mws.append(float(Descriptors.MolWt(mol)))
        logps.append(float(Descriptors.MolLogP(mol)))
        tpsas.append(float(Descriptors.TPSA(mol)))
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "acyclic"
        except Exception:
            scaf = "acyclic"
        scaffolds.append(scaf)
    return {"mw": mws, "logp": logps, "tpsa": tpsas, "scaffolds": scaffolds}


@dataclass
class DriftReport:
    """Structured monitoring report capturing prediction drift, input drift, and alerts."""

    model_name: str
    evaluated_at: str
    prediction_psi: float
    descriptor_psi: Dict[str, float]
    novel_scaffold_rate: float
    out_of_domain_rate: float
    alert_triggered: bool
    alerts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelMonitor:
    """Monitors predictor drift and per-call applicability domain using chemstore fingerprints."""

    def __init__(
        self,
        model_name: str,
        reference_smiles: Sequence[str],
        reference_predictions: Sequence[float],
        *,
        thresholds: Optional[MonitoringThresholds] = None,
        alert_dir: Optional[Path | str] = None,
    ) -> None:
        self.model_name = model_name
        self.thresholds = thresholds or MonitoringThresholds.from_yaml()
        self.alert_dir = Path(alert_dir) if alert_dir is not None else None
        self._ref_preds = np.asarray(reference_predictions, dtype=np.float64)
        self._ref_desc = _extract_descriptors_and_scaffolds(reference_smiles)
        self._ref_scaffolds = set(self._ref_desc["scaffolds"])
        self._ref_fps, _ = batch_smiles_to_packed_fps(reference_smiles)

    def check_applicability_domain(self, smiles: str) -> Dict[str, Any]:
        """Compute per-call nearest-neighbor Tanimoto to training reference via chemstore."""
        q_fp = smiles_to_packed_fp(smiles)
        if q_fp is None or len(self._ref_fps) == 0:
            return {
                "max_train_tanimoto": 0.0,
                "in_applicability_domain": False,
                "threshold": self.thresholds.ad_min_tanimoto,
            }
        sims = batch_tanimoto(q_fp, self._ref_fps, backend="auto")
        max_tc = float(np.max(sims)) if len(sims) else 0.0
        return {
            "max_train_tanimoto": round(max_tc, 4),
            "in_applicability_domain": max_tc >= self.thresholds.ad_min_tanimoto,
            "threshold": self.thresholds.ad_min_tanimoto,
        }

    def annotate_prediction(self, result: PredictionResult, *, gated: bool = True) -> PredictionResult:
        """Attach per-call AD metrics and low-confidence warning when out-of-domain."""
        ad = self.check_applicability_domain(result.smiles)
        info = dict(result.additional_info or {})
        info["applicability_domain"] = ad
        if gated and not ad["in_applicability_domain"]:
            info["low_confidence_warning"] = (
                f"Molecule is outside applicability domain "
                f"(max_train_tanimoto={ad['max_train_tanimoto']:.3f} < {ad['threshold']:.2f})."
            )
            if result.confidence is not None:
                result.confidence = min(result.confidence, 0.3)
        result.additional_info = info
        return result

    def evaluate_batch_drift(
        self,
        incoming_smiles: Sequence[str],
        incoming_predictions: Sequence[float],
    ) -> DriftReport:
        """Compute prediction PSI, descriptor PSI, novel scaffold rate, and OOD rate."""
        pred_psi = population_stability_index(self._ref_preds, incoming_predictions)
        inc_desc = _extract_descriptors_and_scaffolds(incoming_smiles)

        desc_psi = {
            k: population_stability_index(self._ref_desc[k], inc_desc[k])
            for k in ("mw", "logp", "tpsa")
        }
        inc_scaffolds = inc_desc["scaffolds"]
        novel_scaf_rate = (
            sum(1 for s in inc_scaffolds if s not in self._ref_scaffolds) / max(1, len(inc_scaffolds))
            if inc_scaffolds
            else 0.0
        )

        ood_flags = [not self.check_applicability_domain(s)["in_applicability_domain"] for s in incoming_smiles]
        ood_rate = sum(ood_flags) / max(1, len(ood_flags)) if ood_flags else 0.0

        alerts: List[str] = []
        if pred_psi >= self.thresholds.prediction_psi_alert:
            alerts.append(
                f"prediction_drift: PSI={pred_psi:.3f} >= {self.thresholds.prediction_psi_alert:.2f}"
            )
        for d_name, d_psi in desc_psi.items():
            if d_psi >= self.thresholds.descriptor_psi_alert:
                alerts.append(
                    f"input_drift({d_name}): PSI={d_psi:.3f} >= {self.thresholds.descriptor_psi_alert:.2f}"
                )
        if novel_scaf_rate >= self.thresholds.novel_scaffold_rate_alert:
            alerts.append(
                f"scaffold_shift: novel_scaffold_rate={novel_scaf_rate:.3f} >= "
                f"{self.thresholds.novel_scaffold_rate_alert:.2f}"
            )

        report = DriftReport(
            model_name=self.model_name,
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            prediction_psi=pred_psi,
            descriptor_psi=desc_psi,
            novel_scaffold_rate=round(novel_scaf_rate, 4),
            out_of_domain_rate=round(ood_rate, 4),
            alert_triggered=len(alerts) > 0,
            alerts=alerts,
        )

        if report.alert_triggered and self.alert_dir is not None:
            self.alert_dir.mkdir(parents=True, exist_ok=True)
            alert_file = self.alert_dir / f"alert_{self.model_name}.json"
            alert_file.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

        return report
