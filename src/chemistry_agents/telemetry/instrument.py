"""Non-invasive trajectory instrumentation for agents and tools.

Wraps ``BaseChemistryAgent`` instances, ``PubChemTool``, ``LAMMPSTool``, and
``SimulationAICoupler`` without modifying any class in ``agents/`` or ``tools/``.
"""

from __future__ import annotations

from functools import wraps
import inspect
import time
from typing import Any, Callable, Dict, Iterable, Optional, Set, Tuple, TypeVar

from .chem import canonical
from .recorder import TrajectoryRecorder, get_active_recorder

F = TypeVar("F", bound=Callable[..., Any])

# (class_name, method_name, implicit_step_kind, is_oracle_call)
_TOOL_METHOD_SPECS: Dict[str, Tuple[Tuple[str, str, bool], ...]] = {
    "PubChemTool": (
        ("search_compound", "search", False),
        ("search_similar_compounds", "search", False),
    ),
    "LAMMPSTool": (
        ("simulate_molecule", "simulate", False),
    ),
    "SimulationAICoupler": (
        ("predict_with_validation", "simulate", True),
        ("batch_screen_and_simulate", "simulate", True),
        ("compare_ai_vs_simulation", "simulate", False),
    ),
    "DomainSpecificChemistryAgent": (
        ("execute_tool", "plan", False),
        ("analyze_compound_comprehensive", "analyze", False),
        ("drug_discovery_workflow", "design", False),
    ),
}

_CHILD_ATTRS = (
    "solubility_agent",
    "toxicity_agent",
    "bioactivity_agent",
    "pubchem_tool",
    "lammps_tool",
    "coupler",
    "chemberta_agent",
)


def _bind_arguments(fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Capture actual passed arguments with canonicalized SMILES annotations."""
    try:
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)
        arg_dict = dict(bound.arguments)
    except Exception:
        arg_dict = {"args": list(args), **kwargs}

    # Add canonical SMILES annotations without mutating raw arguments
    if "smiles" in arg_dict and isinstance(arg_dict["smiles"], str):
        arg_dict["canonical_smiles"] = canonical(arg_dict["smiles"])
    if "smiles_list" in arg_dict and isinstance(arg_dict["smiles_list"], list):
        arg_dict["canonical_smiles_list"] = [
            canonical(s) if isinstance(s, str) else None for s in arg_dict["smiles_list"]
        ]
    return arg_dict


def traced_tool(
    func: Optional[F] = None,
    *,
    recorder: Optional[TrajectoryRecorder] = None,
    tool_name: Optional[str] = None,
    is_oracle_call: bool = False,
    implicit_step_kind: str = "predict",
) -> Any:
    """Decorator recording calls to a tool or predictor into a ``TrajectoryRecorder``.

    If ``recorder`` is omitted, uses the active context recorder (if any). If no
    recorder is active, executes ``func`` directly with zero overhead.
    """

    def decorator(fn: F) -> F:
        resolved_name = tool_name or getattr(fn, "__qualname__", fn.__name__)

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            active = recorder or get_active_recorder()
            if active is None or not active.is_running:
                return fn(*args, **kwargs)

            recorded_args = _bind_arguments(fn, args, kwargs)
            t0 = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                duration_ms = (time.perf_counter() - t0) * 1000.0
                active.record_tool_call(
                    tool_name=resolved_name,
                    arguments=recorded_args,
                    returned=None,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                    duration_ms=duration_ms,
                    is_oracle_call=is_oracle_call,
                    implicit_step_kind=implicit_step_kind,
                )
                raise

            duration_ms = (time.perf_counter() - t0) * 1000.0
            active.record_tool_call(
                tool_name=resolved_name,
                arguments=recorded_args,
                returned=result,
                ok=True,
                error=None,
                duration_ms=duration_ms,
                is_oracle_call=is_oracle_call,
                implicit_step_kind=implicit_step_kind,
            )
            return result

        setattr(wrapper, "_chemistry_agents_traced", True)
        return wrapper  # type: ignore[return-value]

    if func is not None:
        return decorator(func)
    return decorator


def _wrap_method_on_instance(
    obj: Any,
    method_name: str,
    recorder: TrajectoryRecorder,
    *,
    implicit_step_kind: str,
    is_oracle_call: bool,
) -> None:
    """Replace a single bound method on ``obj`` with a traced wrapper (idempotent)."""
    original = getattr(obj, method_name, None)
    if original is None or not callable(original):
        return
    if getattr(original, "_chemistry_agents_traced", False) is True:
        return

    qualified_name = f"{type(obj).__name__}.{method_name}"
    wrapped = traced_tool(
        original,
        recorder=recorder,
        tool_name=qualified_name,
        is_oracle_call=is_oracle_call,
        implicit_step_kind=implicit_step_kind,
    )
    setattr(obj, method_name, wrapped)


def _is_base_chemistry_agent(obj: Any) -> bool:
    for cls in type(obj).__mro__:
        if cls.__name__ == "BaseChemistryAgent":
            return True
    return False


def _iter_child_objects(obj: Any) -> Iterable[Any]:
    for attr in _CHILD_ATTRS:
        child = getattr(obj, attr, None)
        if child is not None:
            yield child
    tools_dict = getattr(obj, "tools", None)
    if isinstance(tools_dict, dict):
        for child in tools_dict.values():
            if child is not None and not inspect.ismethod(child) and not inspect.isfunction(child):
                yield child


def wrap_agent(
    obj: Any,
    recorder: TrajectoryRecorder,
    *,
    recursive: bool = True,
    _visited: Optional[Set[int]] = None,
) -> Any:
    """Instrument an agent or tool instance in place without modifying its class.

    Supports:
    - Any ``BaseChemistryAgent`` subclass (``predict_single``, ``predict_batch``)
    - ``PubChemTool`` (``search_compound``, ``search_similar_compounds``)
    - ``LAMMPSTool`` (``simulate_molecule``)
    - ``SimulationAICoupler`` (``predict_with_validation``, ``batch_screen_and_simulate``,
      ``compare_ai_vs_simulation``)
    - ``DomainSpecificChemistryAgent`` and composed sub-agents/tools (recursively)

    Returns ``obj`` for convenient chaining.
    """
    visited = _visited if _visited is not None else set()
    obj_id = id(obj)
    if obj_id in visited:
        return obj
    visited.add(obj_id)

    if _is_base_chemistry_agent(obj):
        _wrap_method_on_instance(
            obj,
            "predict_single",
            recorder,
            implicit_step_kind="predict",
            is_oracle_call=True,
        )
        _wrap_method_on_instance(
            obj,
            "predict_batch",
            recorder,
            implicit_step_kind="predict",
            is_oracle_call=True,
        )

    cls_name = type(obj).__name__
    for method_name, step_kind, is_oracle in _TOOL_METHOD_SPECS.get(cls_name, ()):
        _wrap_method_on_instance(
            obj,
            method_name,
            recorder,
            implicit_step_kind=step_kind,
            is_oracle_call=is_oracle,
        )

    if recursive:
        for child in _iter_child_objects(obj):
            wrap_agent(child, recorder, recursive=True, _visited=visited)

    return obj
