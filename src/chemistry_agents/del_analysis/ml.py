"""Synthon-aware additive + interaction DEL/ML models and lazy >=10^8 virtual-space scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .counts import EnrichmentResult
from .synthon import DELLibrary


@dataclass(frozen=True)
class ScoredBarcode:
    """Predicted enrichment score for one virtual DEL barcode."""

    barcode: Tuple[int, ...]
    predicted_score: float
    additive_component: float
    interaction_component: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VirtualSpaceScoreReport:
    """Summary of lazy top-k virtual product space scoring without materializing the full space."""

    library_name: str
    virtual_space_size: int
    n_candidates_evaluated: int
    top_k: int
    wall_ms: float
    top_barcodes: List[ScoredBarcode]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "library_name": self.library_name,
            "virtual_space_size": self.virtual_space_size,
            "n_candidates_evaluated": self.n_candidates_evaluated,
            "top_k": self.top_k,
            "wall_ms": self.wall_ms,
            "top_barcodes": [b.to_dict() for b in self.top_barcodes],
        }


class AdditiveSynthonModel:
    """L2-regularized additive synthon-contribution baseline: y_hat(i,j,k) = mu + b0[i] + b1[j] + b2[k]."""

    def __init__(self, cycle_sizes: Tuple[int, ...], *, ridge_lambda: float = 5.0) -> None:
        self.cycle_sizes = tuple(cycle_sizes)
        self.n_cycles = len(self.cycle_sizes)
        self.ridge_lambda = float(ridge_lambda)
        self.intercept: float = 0.0
        self.main_effects: List[np.ndarray] = [np.zeros(sz, dtype=np.float64) for sz in self.cycle_sizes]

    def fit(self, enrichments: Sequence[EnrichmentResult], *, n_iters: int = 12) -> "AdditiveSynthonModel":
        """Fit additive synthon contributions via exact coordinate ridge updates (fast, sparse-safe)."""
        if not enrichments:
            return self
        y = np.asarray([e.log2_enrichment for e in enrichments], dtype=np.float64)
        barcodes = np.asarray([e.barcode for e in enrichments], dtype=np.int64)
        self.intercept = float(np.mean(y))
        self.main_effects = [np.zeros(sz, dtype=np.float64) for sz in self.cycle_sizes]

        for _ in range(n_iters):
            for c_idx in range(self.n_cycles):
                # Residual excluding cycle c_idx
                pred_other = np.full(len(y), self.intercept, dtype=np.float64)
                for other_c in range(self.n_cycles):
                    if other_c != c_idx:
                        pred_other += self.main_effects[other_c][barcodes[:, other_c]]
                resid = y - pred_other

                idx_col = barcodes[:, c_idx]
                sums = np.bincount(idx_col, weights=resid, minlength=self.cycle_sizes[c_idx])
                counts = np.bincount(idx_col, minlength=self.cycle_sizes[c_idx]).astype(np.float64)
                eff = sums / (counts + self.ridge_lambda)
                # Center observed effects to keep identifiability clean
                obs_mask = counts > 0
                if np.any(obs_mask):
                    eff[obs_mask] -= float(np.mean(eff[obs_mask]))
                self.main_effects[c_idx] = eff
        return self

    def predict_one(self, barcode: Tuple[int, ...]) -> float:
        val = self.intercept
        for c_idx, s_idx in enumerate(barcode):
            val += float(self.main_effects[c_idx][s_idx])
        return val

    def top_main_synthons(self, cycle: int, top_k: int = 5) -> List[Tuple[int, float]]:
        eff = self.main_effects[cycle]
        order = np.argsort(eff)[::-1][:top_k]
        return [(int(i), round(float(eff[i]), 4)) for i in order]


class InteractionSynthonModel(AdditiveSynthonModel):
    """Synthon model combining additive main effects with regularized pairwise synthon interactions."""

    def __init__(
        self,
        cycle_sizes: Tuple[int, ...],
        *,
        ridge_lambda: float = 5.0,
        pair_ridge_lambda: float = 8.0,
        min_pair_support: int = 3,
    ) -> None:
        super().__init__(cycle_sizes, ridge_lambda=ridge_lambda)
        self.pair_ridge_lambda = float(pair_ridge_lambda)
        self.min_pair_support = int(min_pair_support)
        # (c1, i1, c2, i2) -> learned interaction residual weight
        self.pair_effects: Dict[Tuple[int, int, int, int], float] = {}

    def fit(self, enrichments: Sequence[EnrichmentResult], *, n_iters: int = 12) -> "InteractionSynthonModel":
        super().fit(enrichments, n_iters=n_iters)
        if not enrichments:
            return self

        # Fit pairwise interaction residuals across all cycle pairs (c1 < c2)
        pair_sums: Dict[Tuple[int, int, int, int], float] = {}
        pair_counts: Dict[Tuple[int, int, int, int], int] = {}
        for e in enrichments:
            resid = float(e.log2_enrichment) - super().predict_one(e.barcode)
            for c1 in range(self.n_cycles):
                for c2 in range(c1 + 1, self.n_cycles):
                    key = (c1, e.barcode[c1], c2, e.barcode[c2])
                    pair_sums[key] = pair_sums.get(key, 0.0) + resid
                    pair_counts[key] = pair_counts.get(key, 0) + 1

        self.pair_effects = {}
        for key, cnt in pair_counts.items():
            if cnt >= self.min_pair_support:
                weight = pair_sums[key] / (cnt + self.pair_ridge_lambda)
                if abs(weight) >= 0.05:
                    self.pair_effects[key] = float(weight)
        return self

    def interaction_bonus(self, barcode: Tuple[int, ...]) -> float:
        bonus = 0.0
        for c1 in range(self.n_cycles):
            for c2 in range(c1 + 1, self.n_cycles):
                bonus += self.pair_effects.get((c1, barcode[c1], c2, barcode[c2]), 0.0)
        return bonus

    def predict_one(self, barcode: Tuple[int, ...]) -> float:
        return super().predict_one(barcode) + self.interaction_bonus(barcode)


def score_virtual_space_lazy(
    library: DELLibrary,
    model: AdditiveSynthonModel,
    *,
    top_k: int = 100,
    beam_multiplier: int = 4,
) -> VirtualSpaceScoreReport:
    """Score the full unenumerated DEL space (>=10^8 products) lazily without materializing it.

    Uses exact best-first factorized heap search over sorted cycle main effects, merged with
    exact best completions of any learned positive pairwise interactions. Complexity is
    O(k log k + sum(|C_i| log |C_i|) + |E_inter| * k), independent of prod(|C_i|).
    """
    t0 = time.perf_counter()
    n_cycles = library.n_cycles
    if library.cycle_sizes != model.cycle_sizes:
        raise ValueError(f"Library cycle sizes {library.cycle_sizes} != model sizes {model.cycle_sizes}")

    # Sort each cycle's synthon indices by descending main effect
    sorted_indices: List[np.ndarray] = [
        np.argsort(model.main_effects[c])[::-1] for c in range(n_cycles)
    ]
    sorted_scores: List[np.ndarray] = [
        model.main_effects[c][sorted_indices[c]] for c in range(n_cycles)
    ]

    # 1. Exact best-first priority queue over additive decomposition
    target_pool = max(top_k * beam_multiplier, top_k + 50)
    start_ranks = tuple(0 for _ in range(n_cycles))
    start_add = model.intercept + sum(float(sorted_scores[c][0]) for c in range(n_cycles))
    heap: List[Tuple[float, Tuple[int, ...]]] = [(-start_add, start_ranks)]
    visited_ranks: Set[Tuple[int, ...]] = {start_ranks}

    candidate_barcodes: Set[Tuple[int, ...]] = set()
    while heap and len(candidate_barcodes) < target_pool:
        _, ranks = heapq.heappop(heap)
        bc = tuple(int(sorted_indices[c][ranks[c]]) for c in range(n_cycles))
        candidate_barcodes.add(bc)

        for c in range(n_cycles):
            if ranks[c] + 1 < library.cycle_sizes[c]:
                nxt = list(ranks)
                nxt[c] += 1
                nxt_t = tuple(nxt)
                if nxt_t not in visited_ranks:
                    visited_ranks.add(nxt_t)
                    add_s = model.intercept + sum(float(sorted_scores[k][nxt_t[k]]) for k in range(n_cycles))
                    heapq.heappush(heap, (-add_s, nxt_t))

    # 2. If InteractionSynthonModel, also include optimal completions of top positive learned pairs
    if isinstance(model, InteractionSynthonModel) and model.pair_effects:
        pos_pairs = sorted(
            ((w, k) for k, w in model.pair_effects.items() if w > 0.0),
            reverse=True,
        )[: max(50, top_k)]
        top_per_free = min(10, max(3, top_k // 5))
        for _, (c1, i1, c2, i2) in pos_pairs:
            free_cycles = [c for c in range(n_cycles) if c not in (c1, c2)]
            if len(free_cycles) == 1:
                fc = free_cycles[0]
                for rank in range(min(top_per_free, library.cycle_sizes[fc])):
                    bc_list = [0] * n_cycles
                    bc_list[c1] = i1
                    bc_list[c2] = i2
                    bc_list[fc] = int(sorted_indices[fc][rank])
                    candidate_barcodes.add(tuple(bc_list))

    # 3. Score only the compact candidate frontier (never the full Cartesian product)
    scored: List[ScoredBarcode] = []
    for bc in candidate_barcodes:
        add_val = AdditiveSynthonModel.predict_one(model, bc)
        inter_val = model.interaction_bonus(bc) if isinstance(model, InteractionSynthonModel) else 0.0
        scored.append(
            ScoredBarcode(
                barcode=bc,
                predicted_score=round(add_val + inter_val, 4),
                additive_component=round(add_val, 4),
                interaction_component=round(inter_val, 4),
            )
        )

    scored.sort(key=lambda x: (-x.predicted_score, x.barcode))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return VirtualSpaceScoreReport(
        library_name=library.name,
        virtual_space_size=library.virtual_size,
        n_candidates_evaluated=len(candidate_barcodes),
        top_k=min(top_k, len(scored)),
        wall_ms=wall_ms,
        top_barcodes=scored[:top_k],
    )


def evaluate_planted_recovery(
    model: AdditiveSynthonModel,
    planted_main_effects: Dict[Tuple[int, int], float],
    *,
    top_k_per_cycle: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate recovery rate of planted ground-truth synthon main effects."""
    by_cycle: Dict[int, Set[int]] = {}
    for c_idx, s_idx in planted_main_effects:
        by_cycle.setdefault(c_idx, set()).add(s_idx)

    total_planted = 0
    total_recovered = 0
    per_cycle: Dict[int, Dict[str, Any]] = {}
    for c_idx, planted_set in sorted(by_cycle.items()):
        k = top_k_per_cycle if top_k_per_cycle is not None else max(len(planted_set), 1)
        top_pred = {idx for idx, _ in model.top_main_synthons(c_idx, top_k=k)}
        hits = planted_set & top_pred
        total_planted += len(planted_set)
        total_recovered += len(hits)
        per_cycle[c_idx] = {
            "n_planted": len(planted_set),
            "n_recovered": len(hits),
            "recovery_rate": round(len(hits) / max(1, len(planted_set)), 4),
        }

    return {
        "total_planted": total_planted,
        "total_recovered": total_recovered,
        "recovery_rate": round(total_recovered / max(1, total_planted), 4),
        "per_cycle": per_cycle,
    }
