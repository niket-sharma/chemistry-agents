"""DEL selection count normalization, Negative Binomial dispersion enrichment, and simulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class SelectionRecord:
    """Sequence-derived read counts for one DEL barcode across target and no-target control."""

    barcode: Tuple[int, ...]
    target_count: int
    control_count: int
    load_weight: float = 1.0  # Relative pre-selection library abundance (1.0 = uniform)


@dataclass(frozen=True)
class EnrichmentResult:
    """Normalized enrichment statistics for one DEL barcode under an NB dispersion model."""

    barcode: Tuple[int, ...]
    target_count: int
    control_count: int
    target_cpm: float
    control_cpm: float
    enrichment_ratio: float
    log2_enrichment: float
    ci_low: float
    ci_high: float
    z_score: float
    dispersion_alpha: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_nb_dispersion(counts: Sequence[int]) -> float:
    """Method-of-moments Negative Binomial overdispersion alpha where Var(k) = mu + alpha * mu^2."""
    arr = np.asarray(counts, dtype=np.float64)
    if len(arr) < 2:
        return 0.05
    mu = float(np.mean(arr))
    var = float(np.var(arr, ddof=1))
    if mu <= 1e-9 or var <= mu:
        return 0.01
    alpha = (var - mu) / (mu * mu)
    return float(np.clip(alpha, 0.01, 2.0))


def compute_enrichment(
    records: Sequence[SelectionRecord],
    *,
    target_depth: Optional[int] = None,
    control_depth: Optional[int] = None,
    pseudocount: float = 0.5,
    dispersion_alpha: Optional[float] = None,
) -> List[EnrichmentResult]:
    """Normalize selection counts for load + sequencing depth and compute NB enrichment & 95% CIs."""
    if not records:
        return []

    t_depth = float(target_depth if target_depth is not None else max(1, sum(r.target_count for r in records)))
    c_depth = float(control_depth if control_depth is not None else max(1, sum(r.control_count for r in records)))
    alpha = (
        float(dispersion_alpha)
        if dispersion_alpha is not None
        else estimate_nb_dispersion([r.control_count for r in records])
    )

    ln2 = math.log(2.0)
    results: List[EnrichmentResult] = []
    for rec in records:
        w = max(1e-6, float(rec.load_weight))
        kt = float(rec.target_count)
        kc = float(rec.control_count)

        # Load- and depth-normalized CPM
        t_cpm = ((kt + pseudocount) / (t_depth * w)) * 1e6
        c_cpm = ((kc + pseudocount) / (c_depth * w)) * 1e6
        er = t_cpm / max(c_cpm, 1e-12)
        log2_er = math.log2(max(er, 1e-12))

        # Delta-method variance for log(NB(mu_t, alpha)) - log(NB(mu_c, alpha))
        var_log = (1.0 / (kt + pseudocount) + alpha) + (1.0 / (kc + pseudocount) + alpha)
        se_log2 = math.sqrt(var_log) / ln2
        z_score = log2_er / max(se_log2, 1e-9)

        results.append(
            EnrichmentResult(
                barcode=rec.barcode,
                target_count=rec.target_count,
                control_count=rec.control_count,
                target_cpm=round(t_cpm, 4),
                control_cpm=round(c_cpm, 4),
                enrichment_ratio=round(er, 4),
                log2_enrichment=round(log2_er, 4),
                ci_low=round(log2_er - 1.96 * se_log2, 4),
                ci_high=round(log2_er + 1.96 * se_log2, 4),
                z_score=round(z_score, 4),
                dispersion_alpha=round(alpha, 4),
            )
        )
    return results


@dataclass
class SimulatedDELSelection:
    """Simulated DEL screening dataset with known planted ground-truth synthon effects."""

    records: List[SelectionRecord]
    planted_main_effects: Dict[Tuple[int, int], float]  # (cycle, synthon_idx) -> true log2 boost
    planted_interactions: Dict[Tuple[int, int, int, int], float]  # (c1, i1, c2, i2) -> true log2 boost
    cycle_sizes: Tuple[int, ...]
    dispersion_alpha: float
    seed: int


def simulate_del_selection(
    cycle_sizes: Tuple[int, int, int] = (40, 40, 40),
    *,
    n_observed_barcodes: int = 4000,
    n_planted_main_per_cycle: int = 3,
    n_planted_interactions: int = 4,
    main_effect_log2: float = 2.4,
    interaction_effect_log2: float = 2.0,
    base_mean_count: float = 12.0,
    dispersion_alpha: float = 0.15,
    seed: int = 0,
) -> SimulatedDELSelection:
    """Simulate a 3-cycle DEL selection with planted synthon effects and NB count noise.

    Provides an honest ground-truth benchmark to measure synthon-effect recovery (>= 80%).
    """
    rng = np.random.default_rng(seed)

    planted_main: Dict[Tuple[int, int], float] = {}
    for c_idx, c_size in enumerate(cycle_sizes):
        chosen = rng.choice(c_size, size=min(n_planted_main_per_cycle, c_size), replace=False)
        for s_idx in chosen:
            planted_main[(c_idx, int(s_idx))] = float(main_effect_log2 * rng.uniform(0.85, 1.15))

    planted_inter: Dict[Tuple[int, int, int, int], float] = {}
    for _ in range(n_planted_interactions):
        i0 = int(rng.integers(0, cycle_sizes[0]))
        i1 = int(rng.integers(0, cycle_sizes[1]))
        planted_inter[(0, i0, 1, i1)] = float(interaction_effect_log2 * rng.uniform(0.85, 1.15))

    # Sample unique observed barcodes ensuring planted synthons & interactions are well-represented
    barcodes_set = set()
    # Ensure each planted main synthon appears across multiple partner combinations
    for (c_idx, s_idx) in planted_main:
        for _ in range(30):
            bc = [int(rng.integers(0, sz)) for sz in cycle_sizes]
            bc[c_idx] = s_idx
            barcodes_set.add(tuple(bc))
    # Ensure each planted pair appears across multiple cycle-2 partners
    for (c1, i1, c2, i2) in planted_inter:
        for _ in range(25):
            bc = [int(rng.integers(0, sz)) for sz in cycle_sizes]
            bc[c1] = i1
            bc[c2] = i2
            barcodes_set.add(tuple(bc))
    while len(barcodes_set) < n_observed_barcodes:
        bc = tuple(int(rng.integers(0, sz)) for sz in cycle_sizes)
        barcodes_set.add(bc)

    def _sample_nb(mean: float) -> int:
        # Gamma-Poisson parameterization of NB(mean, alpha)
        r = 1.0 / max(dispersion_alpha, 1e-6)
        p = r / (r + max(mean, 1e-6))
        return int(rng.negative_binomial(r, p))

    records: List[SelectionRecord] = []
    for bc in sorted(barcodes_set):
        load_w = float(np.exp(rng.normal(0.0, 0.25)))
        true_log2_boost = 0.0
        for c_idx, s_idx in enumerate(bc):
            true_log2_boost += planted_main.get((c_idx, s_idx), 0.0)
        true_log2_boost += planted_inter.get((0, bc[0], 1, bc[1]), 0.0)

        ctrl_mu = base_mean_count * load_w
        tgt_mu = base_mean_count * load_w * (2.0**true_log2_boost)
        records.append(
            SelectionRecord(
                barcode=bc,
                target_count=_sample_nb(tgt_mu),
                control_count=_sample_nb(ctrl_mu),
                load_weight=round(load_w, 4),
            )
        )

    return SimulatedDELSelection(
        records=records,
        planted_main_effects=planted_main,
        planted_interactions=planted_inter,
        cycle_sizes=cycle_sizes,
        dispersion_alpha=dispersion_alpha,
        seed=seed,
    )
