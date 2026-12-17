"""Multi-objective desirability scoring, Pareto front tracking, and exact hypervolume."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from typing import Dict, List, Sequence, Tuple

from .config import ObjectiveSpec


def scorer_hash(objectives: Sequence[ObjectiveSpec]) -> str:
    """Deterministic SHA-256 fingerprint of the objective specification."""
    payload = [asdict(o) for o in objectives]
    blob = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def desirability_for_objective(value: float, spec: ObjectiveSpec) -> float:
    """Map a raw property value onto [0.0, 1.0] according to ``spec``."""
    if spec.direction == "maximize":
        if value <= spec.low:
            return 0.0
        if value >= spec.high:
            return 1.0
        return float((value - spec.low) / (spec.high - spec.low))

    if spec.direction == "minimize":
        if value <= spec.low:
            return 1.0
        if value >= spec.high:
            return 0.0
        return float((spec.high - value) / (spec.high - spec.low))

    # direction == "range": 1.0 inside [low, high], linear decay over width/2 outside
    if spec.low <= value <= spec.high:
        return 1.0
    margin = max(1e-6, (spec.high - spec.low) * 0.5)
    if value < spec.low:
        return float(max(0.0, 1.0 - (spec.low - value) / margin))
    return float(max(0.0, 1.0 - (value - spec.high) / margin))


def check_hard_constraints(
    properties: Dict[str, float],
    objectives: Sequence[ObjectiveSpec],
) -> List[str]:
    """Return list of hard objective constraint violations (empty if compliant)."""
    violations: List[str] = []
    for spec in objectives:
        if spec.property_name not in properties:
            violations.append(f"missing_property:{spec.property_name}")
            continue
        val = properties[spec.property_name]
        if spec.hard_min is not None and val < spec.hard_min:
            violations.append(f"{spec.property_name}={val:.3f} < hard_min({spec.hard_min})")
        if spec.hard_max is not None and val > spec.hard_max:
            violations.append(f"{spec.property_name}={val:.3f} > hard_max({spec.hard_max})")
    return violations


def score_properties(
    properties: Dict[str, float],
    objectives: Sequence[ObjectiveSpec],
) -> Tuple[Dict[str, float], float]:
    """Compute per-objective desirabilities and weighted geometric-mean aggregate."""
    desirabilities: Dict[str, float] = {}
    total_weight = sum(spec.weight for spec in objectives)

    log_sum = 0.0
    any_zero = False
    for spec in objectives:
        val = properties.get(spec.property_name)
        d = 0.0 if val is None else desirability_for_objective(float(val), spec)
        desirabilities[spec.property_name] = d
        if d <= 0.0:
            any_zero = True
        else:
            log_sum += (spec.weight / total_weight) * math.log(d)

    aggregate = 0.0 if any_zero else float(math.exp(log_sum))
    return desirabilities, aggregate


def _dominates(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
    """Return True iff vector ``a`` weakly dominates ``b`` and strictly beats it in >=1 dim."""
    strictly_better = False
    for x, y in zip(a, b):
        if x < y:
            return False
        if x > y:
            strictly_better = True
    return strictly_better


def pareto_front_indices(vectors: Sequence[Tuple[float, ...]]) -> List[int]:
    """Return indices of non-dominated points (deduplicating identical objective vectors)."""
    n = len(vectors)
    if n == 0:
        return []

    front: List[int] = []
    for i in range(n):
        vi = vectors[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if _dominates(vectors[j], vi):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front


def _prune_dominated(points: List[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
    """Keep unique non-dominated points with strictly positive coordinates."""
    unique = list(dict.fromkeys(p for p in points if all(v > 0.0 for v in p)))
    if len(unique) <= 1:
        return unique
    keep_idx = pareto_front_indices(unique)
    return [unique[i] for i in keep_idx]


def dominated_hypervolume(points: Sequence[Tuple[float, ...]]) -> float:
    """Compute exact dominated hypervolume in [0, 1]^m with reference point (0, ..., 0).

    Uses recursive dimension slicing; guaranteed exact and monotonically
    non-decreasing whenever non-dominated points are added.
    """
    filtered = _prune_dominated([tuple(float(x) for x in p) for p in points])
    if not filtered:
        return 0.0

    dim = len(filtered[0])
    if dim == 1:
        return max(p[0] for p in filtered)

    if dim == 2:
        # Sort by x descending; sweep area cleanly
        pts = sorted(filtered, key=lambda p: p[0], reverse=True)
        hv = 0.0
        max_y = 0.0
        for x, y in pts:
            if y > max_y:
                hv += x * (y - max_y)
                max_y = y
        return float(hv)

    # Exact recursive slicing along last dimension (descending)
    pts = sorted(filtered, key=lambda p: p[-1], reverse=True)
    hv = 0.0
    active_proj: List[Tuple[float, ...]] = []
    for i, pt in enumerate(pts):
        active_proj.append(pt[:-1])
        next_z = pts[i + 1][-1] if i + 1 < len(pts) else 0.0
        dz = pt[-1] - next_z
        if dz > 0.0:
            hv += dz * dominated_hypervolume(active_proj)
    return float(hv)
