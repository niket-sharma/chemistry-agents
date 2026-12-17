"""Append-only trajectory recorder with incremental crash-safe flushing."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
import uuid

from .schema import RunManifest, SCHEMA_VERSION, Step, ToolCall, VALID_STEP_KINDS

_ACTIVE_RECORDER: ContextVar[Optional["TrajectoryRecorder"]] = ContextVar(
    "chemistry_agents_active_recorder", default=None
)


def get_active_recorder() -> Optional["TrajectoryRecorder"]:
    """Return the currently active ``TrajectoryRecorder`` in this context, if any."""
    return _ACTIVE_RECORDER.get()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class StepHandle:
    """Mutable handle yielded by ``TrajectoryRecorder.step(...)``."""

    def __init__(self, step: Step) -> None:
        self._step = step

    @property
    def step_index(self) -> int:
        return self._step.step_index

    @property
    def outputs(self) -> Dict[str, Any]:
        return self._step.outputs

    def set_outputs(self, outputs: Dict[str, Any]) -> None:
        self._step.outputs.update(outputs)

    def set_reasoning(self, reasoning: Optional[str]) -> None:
        self._step.reasoning = reasoning


class TrajectoryRecorder:
    """Append-only recorder producing ``trajectory.jsonl`` and ``manifest.json``.

    Every completed step is immediately appended and flushed to disk, and
    ``manifest.json`` is updated incrementally so that a crashed or interrupted
    run still produces a valid, readable partial trajectory.
    """

    def __init__(self, runs_dir: Path | str = "runs") -> None:
        self.runs_dir = Path(runs_dir)
        self.run_dir: Optional[Path] = None
        self.trajectory_path: Optional[Path] = None
        self.manifest_path: Optional[Path] = None
        self.manifest: Optional[RunManifest] = None
        self._start_monotonic: Optional[float] = None
        self._step_counter: int = 0
        self._call_counter: int = 0
        self._active_steps: List[Step] = []
        self._ctx_token: Any = None

    @property
    def is_running(self) -> bool:
        return self.manifest is not None and self.manifest.finished_at is None

    def start_run(
        self,
        run_id: Optional[str] = None,
        *,
        seed: int = 0,
        config: Optional[Dict[str, Any]] = None,
        model_identifiers: Optional[Dict[str, str]] = None,
        data_versions: Optional[Dict[str, str]] = None,
    ) -> RunManifest:
        """Initialize a new run directory, manifest, and empty trajectory file."""
        if run_id is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"{stamp}_{uuid.uuid4().hex[:8]}"

        self.run_dir = self.runs_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trajectory_path = self.run_dir / "trajectory.jsonl"
        self.manifest_path = self.run_dir / "manifest.json"
        self.trajectory_path.touch(exist_ok=True)

        self._step_counter = 0
        self._call_counter = 0
        self._active_steps = []
        self._start_monotonic = time.perf_counter()

        self.manifest = RunManifest(
            run_id=run_id,
            schema_version=SCHEMA_VERSION,
            git_sha=_get_git_sha(),
            seed=seed,
            config=dict(config or {}),
            model_identifiers=dict(model_identifiers or {}),
            data_versions=dict(data_versions or {}),
            started_at=_utc_now_iso(),
            finished_at=None,
            totals={
                "cost_usd": 0.0,
                "tokens": 0.0,
                "wall_s": 0.0,
                "n_tool_calls": 0.0,
                "n_oracle_calls": 0.0,
            },
        )
        self._write_manifest()
        self._ctx_token = _ACTIVE_RECORDER.set(self)
        return self.manifest

    @contextmanager
    def step(
        self,
        kind: str,
        inputs: Optional[Dict[str, Any]] = None,
        reasoning: Optional[str] = None,
    ) -> Iterator[StepHandle]:
        """Context manager recording a single ``Step`` and flushing it on exit."""
        self._ensure_started()
        if kind not in VALID_STEP_KINDS:
            raise ValueError(f"Invalid step kind {kind!r}; expected one of {sorted(VALID_STEP_KINDS)}")

        step = Step(
            step_index=self._step_counter,
            kind=kind,
            inputs=dict(inputs or {}),
            outputs={},
            tool_calls=[],
            reasoning=reasoning,
            timestamp=_utc_now_iso(),
        )
        self._step_counter += 1
        self._active_steps.append(step)
        handle = StepHandle(step)

        try:
            yield handle
        except BaseException as exc:
            step.outputs.setdefault("error", f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self._active_steps.pop()
            self._append_step(step)
            self._update_wall_time()
            self._write_manifest()

    def record_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        returned: Any,
        *,
        ok: bool,
        error: Optional[str] = None,
        duration_ms: float = 0.0,
        cost_usd: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        is_oracle_call: bool = False,
        implicit_step_kind: str = "predict",
    ) -> ToolCall:
        """Record a ``ToolCall`` inside the current step (or an implicit step)."""
        self._ensure_started()
        assert self.manifest is not None

        self._call_counter += 1
        call = ToolCall(
            call_id=f"call_{self._call_counter:06d}",
            tool_name=tool_name,
            arguments=dict(arguments),
            returned=returned,
            ok=ok,
            error=error,
            duration_ms=float(duration_ms),
            cost_usd=float(cost_usd),
            tokens_in=int(tokens_in),
            tokens_out=int(tokens_out),
        )

        self.manifest.totals["n_tool_calls"] += 1.0
        self.manifest.totals["cost_usd"] += float(cost_usd)
        self.manifest.totals["tokens"] += float(tokens_in + tokens_out)
        if is_oracle_call:
            self.manifest.totals["n_oracle_calls"] += 1.0

        if self._active_steps:
            self._active_steps[-1].tool_calls.append(call)
        else:
            step = Step(
                step_index=self._step_counter,
                kind=implicit_step_kind if implicit_step_kind in VALID_STEP_KINDS else "predict",
                inputs={"tool_name": tool_name, **arguments},
                outputs={"ok": ok, **({"error": error} if error else {})},
                tool_calls=[call],
                reasoning=None,
                timestamp=_utc_now_iso(),
            )
            self._step_counter += 1
            self._append_step(step)

        self._update_wall_time()
        self._write_manifest()
        return call

    def finish_run(self) -> RunManifest:
        """Finalize timestamps and totals and flush ``manifest.json``."""
        self._ensure_started()
        assert self.manifest is not None

        self._update_wall_time()
        self.manifest.finished_at = _utc_now_iso()
        self._write_manifest()

        if self._ctx_token is not None:
            try:
                _ACTIVE_RECORDER.reset(self._ctx_token)
            except ValueError:
                pass
            self._ctx_token = None

        return self.manifest

    def _ensure_started(self) -> None:
        if self.manifest is None or self.trajectory_path is None or self.manifest_path is None:
            raise RuntimeError("TrajectoryRecorder.start_run() must be called before recording.")

    def _update_wall_time(self) -> None:
        if self.manifest is not None and self._start_monotonic is not None:
            self.manifest.totals["wall_s"] = max(0.0, time.perf_counter() - self._start_monotonic)

    def _append_step(self, step: Step) -> None:
        assert self.trajectory_path is not None
        line = json.dumps(step.to_dict(), sort_keys=True)
        with open(self.trajectory_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def _write_manifest(self) -> None:
        assert self.manifest_path is not None and self.manifest is not None
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(self.manifest.to_dict(), fh, indent=2, sort_keys=True)
            fh.flush()
        tmp_path.replace(self.manifest_path)


def load_trajectory(run_dir: Path | str) -> Tuple[RunManifest, List[Step]]:
    """Read ``manifest.json`` and ``trajectory.jsonl`` from ``run_dir``."""
    run_path = Path(run_dir)
    with open(run_path / "manifest.json", "r", encoding="utf-8") as fh:
        manifest = RunManifest.from_dict(json.load(fh))

    steps: List[Step] = []
    traj_file = run_path / "trajectory.jsonl"
    if traj_file.exists():
        with open(traj_file, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    steps.append(Step.from_dict(json.loads(stripped)))

    return manifest, steps
