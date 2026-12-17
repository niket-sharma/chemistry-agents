"""Versioned model registry wrapping MLflow (local file backend by default) + JSON manifest."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from ..agents.base_agent import AgentConfig
from ..models.qsar_surrogate import QSARSurrogateAgent

try:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None  # type: ignore[assignment]
    MLFLOW_AVAILABLE = False

VALID_STAGES = frozenset({"dev", "staging", "production"})
DEFAULT_REGISTRY_DIR = Path("models/registry")


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


@dataclass
class ModelVersionRecord:
    """Metadata record for a single registered model version."""

    model_name: str
    version: str
    stage: str
    artifact_path: str
    data_version: str
    split_method: str
    training_config: Dict[str, Any]
    metrics: Dict[str, float]
    metric_cis: Dict[str, List[float]]
    git_sha: str
    created_at: str
    model_card_path: Optional[str] = None
    mlflow_run_id: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage {self.stage!r}; expected one of {sorted(VALID_STAGES)}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelVersionRecord":
        return cls(**data)


class ModelRegistry:
    """Local-first model registry with MLflow tracking mirror and explicit human promotion."""

    def __init__(self, registry_dir: Path | str = DEFAULT_REGISTRY_DIR, *, enable_mlflow: bool = True) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_dir / "registry.json"
        self.enable_mlflow = bool(enable_mlflow and MLFLOW_AVAILABLE)

    def _load_state(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {"models": {}}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _save_state(self, state: Dict[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def _log_to_mlflow(self, record: ModelVersionRecord) -> Optional[str]:
        if not self.enable_mlflow or mlflow is None:
            return None
        try:
            tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
            if not tracking_uri:
                # Prefer local SQLite when sqlalchemy is available; fall back to local file store.
                try:
                    import sqlalchemy  # noqa: F401

                    tracking_uri = f"sqlite:///{(self.registry_dir / 'mlflow.db').resolve()}"
                except ImportError:
                    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
                    tracking_uri = (self.registry_dir / "mlruns").resolve().as_uri()
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(f"chemistry_agents_{record.model_name}")
            with mlflow.start_run(run_name=f"{record.model_name}-{record.version}") as run:
                mlflow.set_tags(
                    {
                        "model_name": record.model_name,
                        "version": record.version,
                        "stage": record.stage,
                        "data_version": record.data_version,
                        "split_method": record.split_method,
                        "git_sha": record.git_sha,
                    }
                )
                for k, v in record.training_config.items():
                    if isinstance(v, (str, int, float, bool)):
                        mlflow.log_param(str(k), v)
                for mk, mv in record.metrics.items():
                    if isinstance(mv, (int, float)):
                        mlflow.log_metric(str(mk), float(mv))
                return str(run.info.run_id)
        except Exception:
            return None

    def register(
        self,
        *,
        model_name: str,
        version: str,
        artifact_path: Path | str,
        data_version: str,
        split_method: str,
        training_config: Dict[str, Any],
        metrics: Dict[str, float],
        metric_cis: Optional[Dict[str, List[float]]] = None,
        stage: str = "dev",
        model_card_path: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> ModelVersionRecord:
        """Register a new model version (defaults to stage='dev'; never auto-promotes)."""
        record = ModelVersionRecord(
            model_name=model_name,
            version=version,
            stage=stage,
            artifact_path=str(artifact_path),
            data_version=data_version,
            split_method=split_method,
            training_config=dict(training_config),
            metrics={k: float(v) for k, v in metrics.items()},
            metric_cis=dict(metric_cis or {}),
            git_sha=_git_sha(),
            created_at=datetime.now(timezone.utc).isoformat(),
            model_card_path=model_card_path,
            extra=dict(extra or {}),
        )
        record.mlflow_run_id = self._log_to_mlflow(record)

        state = self._load_state()
        versions: List[Dict[str, Any]] = state["models"].setdefault(model_name, [])
        # Replace if exact (model_name, version) re-registered deterministically
        versions = [v for v in versions if v["version"] != version]
        versions.append(record.to_dict())
        state["models"][model_name] = versions
        self._save_state(state)
        return record

    def promote(self, model_name: str, version: str, stage: str) -> ModelVersionRecord:
        """Explicitly promote ``(model_name, version)`` to ``stage`` (human-approved action)."""
        if stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage {stage!r}")
        state = self._load_state()
        versions = state["models"].get(model_name, [])
        target: Optional[Dict[str, Any]] = None
        for v in versions:
            if v["version"] == version:
                if stage == "production" and not v.get("model_card_path"):
                    raise ValueError(
                        f"Cannot promote {model_name}@{version} to production without a generated model card."
                    )
                target = v
        if target is None:
            raise KeyError(f"Model version {model_name}@{version} not found in registry.")

        if stage == "production":
            # Demote any previously active production version to staging
            for v in versions:
                if v["stage"] == "production" and v["version"] != version:
                    v["stage"] = "staging"
        target["stage"] = stage
        self._save_state(state)
        return ModelVersionRecord.from_dict(target)

    def list_versions(self, model_name: Optional[str] = None) -> List[ModelVersionRecord]:
        state = self._load_state()
        out: List[ModelVersionRecord] = []
        models_map = state.get("models", {})
        names = [model_name] if model_name else sorted(models_map.keys())
        for name in names:
            for item in models_map.get(name, []):
                out.append(ModelVersionRecord.from_dict(item))
        return out

    def resolve(self, spec: str) -> Tuple[Path, Optional[ModelVersionRecord]]:
        """Resolve ``model_name@stage`` / ``model_name@version`` OR a filesystem path."""
        if "@" not in spec:
            return Path(spec), None

        model_name, ref = spec.split("@", 1)
        state = self._load_state()
        versions = state.get("models", {}).get(model_name, [])
        if not versions:
            raise KeyError(f"Model {model_name!r} not found in registry {self.registry_dir}")

        if ref in VALID_STAGES:
            matches = [v for v in versions if v["stage"] == ref]
            if not matches:
                raise KeyError(f"No version of {model_name!r} at stage {ref!r}")
            chosen = ModelVersionRecord.from_dict(matches[-1])
        else:
            matches = [v for v in versions if v["version"] == ref]
            if not matches:
                raise KeyError(f"Version {ref!r} of {model_name!r} not found in registry")
            chosen = ModelVersionRecord.from_dict(matches[-1])

        return Path(chosen.artifact_path), chosen


def load_agent_from_spec(
    spec_or_path: str,
    *,
    registry_dir: Path | str = DEFAULT_REGISTRY_DIR,
    agent_config: Optional[AgentConfig] = None,
) -> Tuple[QSARSurrogateAgent, Optional[ModelVersionRecord]]:
    """Construct and load a ``QSARSurrogateAgent`` from ``model_name@production`` or a file path."""
    reg = ModelRegistry(registry_dir, enable_mlflow=False)
    artifact_path, record = reg.resolve(spec_or_path)
    cfg = agent_config or AgentConfig(model_path=str(artifact_path), device="cpu", log_level="WARNING")
    cfg.model_path = str(artifact_path)
    agent = QSARSurrogateAgent(agent_config=cfg)
    agent.load_model(str(artifact_path))
    return agent, record
