"""Minimal FastAPI serving app (/predict and /health) for registered predictors (Phase 7)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from .registry import DEFAULT_REGISTRY_DIR, load_agent_from_spec

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    FASTAPI_AVAILABLE = True
except ImportError:
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    BaseModel = object  # type: ignore[assignment,misc]
    FASTAPI_AVAILABLE = False


class PredictRequest(BaseModel):  # type: ignore[valid-type,misc]
    """Request body for ``POST /predict``."""

    smiles: str


def create_app(
    model_spec: Optional[str] = None,
    *,
    registry_dir: Optional[Path | str] = None,
) -> Any:
    """Build a minimal FastAPI application serving a registered predictor."""
    if not FASTAPI_AVAILABLE:
        raise ImportError(
            "fastapi and uvicorn are required for chemistry_agents.mlops.serve. "
            "Install with: pip install 'chemistry-agents[mlops]'"
        )

    spec = model_spec or os.getenv("CHEMISTRY_AGENTS_MODEL_SPEC", "solubility@production")
    reg_dir = Path(registry_dir or os.getenv("CHEMISTRY_AGENTS_REGISTRY_DIR", str(DEFAULT_REGISTRY_DIR)))

    agent, record = load_agent_from_spec(spec, registry_dir=reg_dir)

    app = FastAPI(
        title="chemistry-agents Predictor Service",
        version=record.version if record else "0.0.0",
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_spec": spec,
            "model_name": record.model_name if record else agent.surrogate_config.property_name,
            "version": record.version if record else "local",
            "stage": record.stage if record else "local",
        }

    @app.post("/predict")
    def predict(req: PredictRequest) -> Dict[str, Any]:
        res = agent.predict_single(req.smiles)
        info = dict(res.additional_info or {})
        if "error" in info:
            raise HTTPException(status_code=422, detail=info["error"])
        in_ad = bool(info.get("in_applicability_domain", True))
        return {
            "smiles": res.smiles,
            "prediction": res.prediction,
            "confidence": res.confidence,
            "in_applicability_domain": in_ad,
            "max_train_tanimoto": info.get("max_train_tanimoto"),
            "warning": None if in_ad else "Outside applicability domain; treat prediction as low confidence.",
            "model_version": record.version if record else "local",
        }

    return app
