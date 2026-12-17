"""Trajectory instrumentation and canonical SMILES utilities (v2 Phase 1)."""

from .chem import canonical, inchikey, is_valid_smiles
from .instrument import traced_tool, wrap_agent
from .recorder import StepHandle, TrajectoryRecorder, get_active_recorder, load_trajectory
from .schema import RunManifest, SCHEMA_VERSION, Step, ToolCall, VALID_STEP_KINDS

__all__ = [
    "SCHEMA_VERSION",
    "VALID_STEP_KINDS",
    "ToolCall",
    "Step",
    "RunManifest",
    "StepHandle",
    "TrajectoryRecorder",
    "get_active_recorder",
    "load_trajectory",
    "traced_tool",
    "wrap_agent",
    "canonical",
    "is_valid_smiles",
    "inchikey",
]
