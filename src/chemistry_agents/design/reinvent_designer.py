"""Optional REINVENT 4 designer shim behind a guarded import.

CI must pass with REINVENT absent.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..telemetry.recorder import TrajectoryRecorder
from .base import DesignBatchStats, DesignConstraints, Designer, Proposal

try:
    import reinvent  # type: ignore[import-not-found]  # noqa: F401

    REINVENT_AVAILABLE = True
except ImportError:
    REINVENT_AVAILABLE = False


class ReinventDesigner(Designer):
    """Optional wrapper around REINVENT 4 generative sampling."""

    name = "reinvent"

    def __init__(self, prior_path: Optional[str] = None) -> None:
        if not REINVENT_AVAILABLE:
            raise ImportError(
                "REINVENT 4 is an optional external dependency and is not installed. "
                "Use RDKitTransformDesigner, SynthesizableDesigner, or LLMDesigner instead."
            )
        self.prior_path = prior_path

    def _propose_impl(
        self,
        parents: List[str],
        n: int,
        constraints: Optional[DesignConstraints],
        *,
        seed: int = 0,
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> Tuple[List[Proposal], DesignBatchStats]:
        raise NotImplementedError("REINVENT 4 sampling bridge requires a configured REINVENT prior.")
