"""Versioned dataclasses and JSON serialization for agent trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SCHEMA_VERSION = "1.0"

VALID_STEP_KINDS = frozenset(
    {
        "plan",
        "design",
        "predict",
        "simulate",
        "analyze",
        "decide",
        "review",
        "search",
    }
)


def summarize_value(value: Any, *, max_str_len: int = 1000, max_items: int = 50, _depth: int = 0) -> Any:
    """Convert arbitrary Python/NumPy/dataclass values into bounded JSON-safe data."""
    if _depth > 6:
        return repr(value)[:max_str_len]

    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.size <= max_items:
            return value.tolist()
        return {
            "__ndarray__": True,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "preview": value.flat[: min(10, value.size)].tolist(),
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        if len(value) <= max_str_len:
            return value
        return value[:max_str_len] + f"... [truncated {len(value) - max_str_len} chars]"
    if is_dataclass(value) and not isinstance(value, type):
        return summarize_value(asdict(value), max_str_len=max_str_len, max_items=max_items, _depth=_depth + 1)
    if isinstance(value, dict):
        items = list(value.items())
        out: Dict[str, Any] = {}
        for k, v in items[:max_items]:
            out[str(k)] = summarize_value(v, max_str_len=max_str_len, max_items=max_items, _depth=_depth + 1)
        if len(items) > max_items:
            out["__truncated_keys__"] = len(items) - max_items
        return out
    if isinstance(value, (list, tuple)):
        seq = [
            summarize_value(v, max_str_len=max_str_len, max_items=max_items, _depth=_depth + 1)
            for v in value[:max_items]
        ]
        if len(value) > max_items:
            seq.append(f"... [truncated {len(value) - max_items} items]")
        return seq
    return summarize_value(repr(value), max_str_len=max_str_len, max_items=max_items, _depth=_depth + 1)


@dataclass
class ToolCall:
    """A single recorded invocation of an agent predictor, tool, or LLM."""

    call_id: str
    tool_name: str
    arguments: Dict[str, Any]
    returned: Any
    ok: bool
    error: Optional[str]
    duration_ms: float
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "arguments": summarize_value(self.arguments),
            "returned": summarize_value(self.returned),
            "ok": bool(self.ok),
            "error": self.error,
            "duration_ms": float(self.duration_ms),
            "cost_usd": float(self.cost_usd),
            "tokens_in": int(self.tokens_in),
            "tokens_out": int(self.tokens_out),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ToolCall:
        return cls(
            call_id=str(data["call_id"]),
            tool_name=str(data["tool_name"]),
            arguments=dict(data.get("arguments", {})),
            returned=data.get("returned"),
            ok=bool(data["ok"]),
            error=data.get("error"),
            duration_ms=float(data.get("duration_ms", 0.0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            tokens_in=int(data.get("tokens_in", 0)),
            tokens_out=int(data.get("tokens_out", 0)),
        )


@dataclass
class Step:
    """A single logical step in an agent run."""

    step_index: int
    kind: str
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    tool_calls: List[ToolCall]
    reasoning: Optional[str]
    timestamp: str

    def __post_init__(self) -> None:
        if self.kind not in VALID_STEP_KINDS:
            raise ValueError(f"Invalid step kind {self.kind!r}; expected one of {sorted(VALID_STEP_KINDS)}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "kind": self.kind,
            "inputs": summarize_value(self.inputs),
            "outputs": summarize_value(self.outputs),
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "reasoning": self.reasoning,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Step:
        return cls(
            step_index=int(data["step_index"]),
            kind=str(data["kind"]),
            inputs=dict(data.get("inputs", {})),
            outputs=dict(data.get("outputs", {})),
            tool_calls=[ToolCall.from_dict(tc) for tc in data.get("tool_calls", [])],
            reasoning=data.get("reasoning"),
            timestamp=str(data["timestamp"]),
        )


@dataclass
class RunManifest:
    """Top-level metadata and totals for a trajectory run."""

    run_id: str
    schema_version: str
    git_sha: str
    seed: int
    config: Dict[str, Any]
    model_identifiers: Dict[str, str]
    data_versions: Dict[str, str]
    started_at: str
    finished_at: Optional[str]
    totals: Dict[str, float] = field(
        default_factory=lambda: {
            "cost_usd": 0.0,
            "tokens": 0.0,
            "wall_s": 0.0,
            "n_tool_calls": 0.0,
            "n_oracle_calls": 0.0,
        }
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "git_sha": self.git_sha,
            "seed": int(self.seed),
            "config": summarize_value(self.config),
            "model_identifiers": dict(self.model_identifiers),
            "data_versions": dict(self.data_versions),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "totals": {k: float(v) for k, v in self.totals.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RunManifest:
        return cls(
            run_id=str(data["run_id"]),
            schema_version=str(data["schema_version"]),
            git_sha=str(data.get("git_sha", "unknown")),
            seed=int(data.get("seed", 0)),
            config=dict(data.get("config", {})),
            model_identifiers=dict(data.get("model_identifiers", {})),
            data_versions=dict(data.get("data_versions", {})),
            started_at=str(data["started_at"]),
            finished_at=data.get("finished_at"),
            totals={k: float(v) for k, v in data.get("totals", {}).items()},
        )
