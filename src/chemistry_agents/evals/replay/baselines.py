"""Retrospective replay baselines (random, property-greedy, and prior nearest neighbors)."""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ...chemstore.fpstore import batch_smiles_to_packed_fps
from ...chemstore.tanimoto import batch_tanimoto
from ...design.base import DesignConstraints
from ...design.rdkit_transforms import RDKitTransformDesigner
from ...models.qsar_surrogate import QSARSurrogateAgent
from ...utils.evaluation import MetricsCalculator
from .timesplit import TemporalSplitData


def _evaluate_pool_selection(
    selected_indices: Sequence[int],
    future_y: np.ndarray,
    active_threshold: float,
) -> Dict[str, float]:
    """Compute hit rate, active recall, mean pChEMBL, and enrichment factor on a pool selection."""
    n_pool = len(future_y)
    n_sel = len(selected_indices)
    if n_pool == 0 or n_sel == 0:
        return {
            "n_selected": 0,
            "n_actives_found": 0,
            "hit_rate": 0.0,
            "active_recall": 0.0,
            "enrichment_factor": 0.0,
            "mean_pchembl": 0.0,
        }

    sel_vals = future_y[list(selected_indices)]
    n_actives_found = int(np.sum(sel_vals >= active_threshold))
    total_actives = int(np.sum(future_y >= active_threshold))
    base_rate = total_actives / n_pool if n_pool > 0 else 0.0
    hit_rate = n_actives_found / n_sel
    active_recall = n_actives_found / total_actives if total_actives > 0 else 0.0

    # Reuse existing MetricsCalculator.calculate_enrichment_factor
    score_vec = np.zeros(n_pool, dtype=np.float64)
    for rank, idx in enumerate(selected_indices):
        score_vec[idx] = float(n_sel - rank)
    calc = MetricsCalculator()
    ef = float(
        calc.calculate_enrichment_factor(
            future_y,
            score_vec,
            threshold=active_threshold,
            top_fraction=min(1.0, n_sel / n_pool),
        )
    )
    return {
        "n_selected": n_sel,
        "n_actives_found": n_actives_found,
        "hit_rate": round(hit_rate, 4),
        "base_rate": round(base_rate, 4),
        "active_recall": round(active_recall, 4),
        "enrichment_factor": round(ef, 4),
        "mean_pchembl": round(float(np.mean(sel_vals)), 4),
    }


def run_pool_random_baseline(
    split: TemporalSplitData,
    *,
    budget: int = 100,
    seed: int = 0,
) -> Dict[str, float]:
    """Baseline 1: uniform random sampling from the held-out future pool."""
    rng = random.Random(seed)
    n_pool = len(split.future)
    k = min(budget, n_pool)
    selected = rng.sample(range(n_pool), k)
    return _evaluate_pool_selection(selected, split.future["pchembl_value"].to_numpy(), split.active_threshold)


def run_pool_greedy_baseline(
    split: TemporalSplitData,
    prior_oracle: QSARSurrogateAgent,
    *,
    budget: int = 100,
    seed: int = 0,
) -> Dict[str, float]:
    """Baseline 2: static property-greedy ranking using prior-only surrogate (no active loop)."""
    future_smiles = split.future["smiles"].tolist()
    preds = prior_oracle.predict_batch(future_smiles)
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(0.0, 1e-6, size=len(preds))
    scores = np.array([p.prediction for p in preds], dtype=np.float64) + jitter
    k = min(budget, len(scores))
    selected = np.argsort(scores)[::-1][:k].tolist()
    return _evaluate_pool_selection(selected, split.future["pchembl_value"].to_numpy(), split.active_threshold)


def run_pool_prior_nn_baseline(
    split: TemporalSplitData,
    *,
    budget: int = 100,
    seed: int = 0,
) -> Dict[str, float]:
    """Baseline 3: rank future pool by max Morgan Tanimoto to prior actives via chemstore."""
    prior_act_smiles = split.prior_actives["smiles"].tolist()
    if not prior_act_smiles:
        prior_act_smiles = split.prior["smiles"].tolist()
    future_smiles = split.future["smiles"].tolist()

    prior_fps, _ = batch_smiles_to_packed_fps(prior_act_smiles)
    future_fps, valid_idx = batch_smiles_to_packed_fps(future_smiles)

    max_sims = np.zeros(len(future_smiles), dtype=np.float64)
    if len(prior_fps) > 0 and len(future_fps) > 0:
        for pos, f_idx in enumerate(valid_idx):
            sims = batch_tanimoto(future_fps[pos], prior_fps, backend="auto")
            max_sims[f_idx] = float(np.max(sims)) if len(sims) else 0.0

    rng = np.random.default_rng(seed)
    max_sims += rng.uniform(0.0, 1e-6, size=len(max_sims))
    k = min(budget, len(max_sims))
    selected = np.argsort(max_sims)[::-1][:k].tolist()
    return _evaluate_pool_selection(selected, split.future["pchembl_value"].to_numpy(), split.active_threshold)


def run_denovo_random_baseline(
    seed_smiles: Sequence[str],
    *,
    n_proposals: int = 60,
    seed: int = 0,
) -> List[str]:
    """De novo Baseline 1: unguided random analog enumeration from prior seeds."""
    designer = RDKitTransformDesigner(apply_filters=True)
    constraints = DesignConstraints(exclude_pains=True, mw_range=(100.0, 650.0))
    # Enumerate broadly then randomly sample without property guidance
    candidates = designer.propose(seed_smiles, n=n_proposals * 4, constraints=constraints, seed=seed + 13)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return [p.smiles for p in candidates[:n_proposals]]


def run_denovo_greedy_hill_climb_baseline(
    seed_smiles: Sequence[str],
    prior_oracle: QSARSurrogateAgent,
    *,
    n_proposals: int = 60,
    cycles: int = 3,
    seed: int = 0,
) -> List[str]:
    """De novo Baseline 2: single-objective greedy hill climbing with no Pareto/SAR/MMP loop."""
    designer = RDKitTransformDesigner(apply_filters=True)
    seen = set(seed_smiles)
    parents = list(seed_smiles)
    per_cycle = max(1, n_proposals // max(1, cycles))
    all_proposed: List[str] = []

    for cyc in range(cycles):
        constraints = DesignConstraints(exclude_pains=True, mw_range=(100.0, 650.0), seen_smiles=set(seen))
        props = designer.propose(parents, n=per_cycle * 3, constraints=constraints, seed=seed + cyc * 31)
        if not props:
            break
        smi_batch = [p.smiles for p in props]
        preds = prior_oracle.predict_batch(smi_batch)
        ranked: List[Tuple[float, str]] = sorted(
            [(r.prediction, s) for r, s in zip(preds, smi_batch)],
            key=lambda x: (-x[0], x[1]),
        )
        chosen = [s for _, s in ranked[:per_cycle]]
        all_proposed.extend(chosen)
        seen.update(chosen)
        parents = chosen[:5]
    return all_proposed[:n_proposals]


def run_denovo_prior_nn_baseline(
    split: TemporalSplitData,
    seed_smiles: Sequence[str],
    *,
    n_proposals: int = 60,
) -> List[str]:
    """De novo Baseline 3: prior set's own nearest neighbors (computed via chemstore)."""
    prior_smiles = split.prior["smiles"].tolist()
    seed_set = set(seed_smiles)
    prior_fps, valid_idx = batch_smiles_to_packed_fps(prior_smiles)
    seed_fps, _ = batch_smiles_to_packed_fps(list(seed_smiles))
    if len(prior_fps) == 0 or len(seed_fps) == 0:
        return []

    best_sim = np.zeros(len(valid_idx), dtype=np.float64)
    for q_fp in seed_fps:
        sims = batch_tanimoto(q_fp, prior_fps, backend="auto")
        best_sim = np.maximum(best_sim, sims)

    ranked = sorted(
        [
            (float(best_sim[pos]), prior_smiles[orig_i])
            for pos, orig_i in enumerate(valid_idx)
            if prior_smiles[orig_i] not in seed_set
        ],
        key=lambda x: (-x[0], x[1]),
    )
    return [s for _, s in ranked[:n_proposals]]
