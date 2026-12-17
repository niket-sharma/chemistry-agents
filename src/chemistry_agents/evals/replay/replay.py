"""Retrospective campaign replay (pool active-learning + de novo + MMP ablation) (Phase 6)."""

from __future__ import annotations

import tempfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from ...chemstore.fpstore import batch_smiles_to_packed_fps
from ...chemstore.tanimoto import batch_tanimoto
from ...design.base import DesignConstraints
from ...design.filters import check_pains, check_property_window
from ...design.rdkit_transforms import RDKitTransformDesigner, TransformRule
from ...design.synthesizable import BuildingBlockCatalogue, SynthesizableDesigner
from ...knowledge.export import rules_to_transform_rules
from ...knowledge.mmp_mine import mine_mmps
from ...knowledge.rules import DesignRule, extract_design_rules
from ...loop import DMTAConfig, DMTALoop, ObjectiveSpec
from ...models.qsar_surrogate import QSARSurrogateAgent, QSARSurrogateConfig
from ...telemetry.chem import canonical
from .baselines import (
    _evaluate_pool_selection,
    run_denovo_greedy_hill_climb_baseline,
    run_denovo_prior_nn_baseline,
    run_denovo_random_baseline,
    run_pool_greedy_baseline,
    run_pool_prior_nn_baseline,
    run_pool_random_baseline,
)
from .timesplit import TemporalSplitData


def _murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or ""
    except Exception:
        return ""


def score_denovo_proposals_against_future(
    proposed_smiles: Sequence[str],
    split: TemporalSplitData,
) -> Dict[str, float]:
    """Score de novo proposals against held-out future actives without claiming biological validity."""
    unique_props = list(dict.fromkeys(c for s in proposed_smiles if (c := canonical(s)) is not None))
    n_prop = len(unique_props)

    future_all_set = set(split.future["smiles"].tolist())
    future_act_smiles = split.future_actives["smiles"].tolist()
    future_act_set = set(future_act_smiles)
    future_act_scaffolds = {sc for s in future_act_smiles if (sc := _murcko_scaffold(s))}

    if n_prop == 0:
        return {
            "n_unique_proposals": 0,
            "exact_rediscovery_rate": 0.0,
            "scaffold_rediscovery_rate": 0.0,
            "nn_active_tc70_rate": 0.0,
            "nn_active_tc85_rate": 0.0,
            "mean_max_tc_to_future_active": 0.0,
            "novel_and_plausible_count": 0,
        }

    exact_hits = len(set(unique_props) & future_act_set)
    prop_scaffolds = {sc for s in unique_props if (sc := _murcko_scaffold(s))}
    scaffold_hits = len(prop_scaffolds & future_act_scaffolds)

    # Nearest-neighbor Tanimoto to held-out future actives via chemstore
    prop_fps, valid_p = batch_smiles_to_packed_fps(unique_props)
    act_fps, _ = batch_smiles_to_packed_fps(future_act_smiles)
    max_tcs: List[float] = []
    if len(prop_fps) > 0 and len(act_fps) > 0:
        for i in range(len(valid_p)):
            sims = batch_tanimoto(prop_fps[i], act_fps, backend="auto")
            max_tcs.append(float(np.max(sims)) if len(sims) else 0.0)
    else:
        max_tcs = [0.0] * n_prop

    tc70 = sum(1 for t in max_tcs if t >= 0.70)
    tc85 = sum(1 for t in max_tcs if t >= 0.85)

    # Novel-and-plausible count (explicitly count only, no biological validity claim)
    dc = DesignConstraints(mw_range=(100.0, 650.0), exclude_pains=True)
    novel_plausible = sum(
        1
        for s in unique_props
        if s not in future_all_set and not check_pains(s) and not check_property_window(s, dc)
    )

    return {
        "n_unique_proposals": n_prop,
        "exact_rediscovery_rate": round(exact_hits / max(1, len(future_act_set)), 5),
        "scaffold_rediscovery_rate": round(scaffold_hits / max(1, len(future_act_scaffolds)), 5),
        "nn_active_tc70_rate": round(tc70 / n_prop, 4),
        "nn_active_tc85_rate": round(tc85 / n_prop, 4),
        "mean_max_tc_to_future_active": round(float(np.mean(max_tcs)), 4),
        "novel_and_plausible_count": int(novel_plausible),
    }


def run_pool_dmta_active_learning(
    split: TemporalSplitData,
    *,
    cycles: int = 10,
    batch_size: int = 10,
    ucb_beta: float = 0.5,
    n_estimators: int = 50,
    seed: int = 0,
) -> Dict[str, float]:
    """Pool-based closed-loop DMTA active learning (online surrogate refit + UCB acquisition)."""
    from sklearn.ensemble import RandomForestRegressor
    from ...models.qsar_surrogate import featurize_smiles

    prior_smiles = split.prior["smiles"].tolist()
    prior_y = split.prior["pchembl_value"].to_numpy(dtype=np.float64)
    future_smiles = split.future["smiles"].tolist()
    future_y = split.future["pchembl_value"].to_numpy(dtype=np.float64)

    # Precompute feature matrices once (identical features to QSARSurrogateAgent, 20x faster)
    X_prior_rows: List[np.ndarray] = []
    y_prior_rows: List[float] = []
    for s, yv in zip(prior_smiles, prior_y):
        feat, _ = featurize_smiles(s)
        if feat is not None:
            X_prior_rows.append(feat)
            y_prior_rows.append(float(yv))
    X_train = np.vstack(X_prior_rows)
    y_train = np.asarray(y_prior_rows, dtype=np.float64)

    X_future = np.vstack([featurize_smiles(s)[0] for s in future_smiles])  # type: ignore[misc]
    remaining = list(range(len(future_smiles)))
    selected: List[int] = []

    for cyc in range(cycles):
        if not remaining:
            break
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_features="sqrt",
            random_state=seed + cyc,
            n_jobs=1,
        )
        rf.fit(X_train, y_train)

        X_rem = X_future[remaining]
        tree_preds = np.vstack([t.predict(X_rem) for t in rf.estimators_])
        mean_pred = np.mean(tree_preds, axis=0)
        std_pred = np.std(tree_preds, axis=0)
        acq = mean_pred + ucb_beta * std_pred

        k = min(batch_size, len(remaining))
        top_pos = np.argsort(acq)[::-1][:k]
        chosen_indices = [remaining[int(pos)] for pos in top_pos]
        chosen_set = set(chosen_indices)

        selected.extend(chosen_indices)
        # "Make & Test": reveal true historical experimental pChEMBL and add to training set
        X_train = np.vstack([X_train, X_future[chosen_indices]])
        y_train = np.concatenate([y_train, future_y[chosen_indices]])
        remaining = [i for i in remaining if i not in chosen_set]

    return _evaluate_pool_selection(selected, future_y, split.active_threshold)


def _run_denovo_dmta_agent(
    seed_smiles: Sequence[str],
    prior_oracle: QSARSurrogateAgent,
    *,
    extra_rules: Optional[Sequence[TransformRule]] = None,
    max_cycles: int = 3,
    n_proposals_per_cycle: int = 20,
    seed: int = 0,
) -> List[str]:
    """Run Phase 3 DMTALoop guided by the time-split prior oracle."""
    with tempfile.TemporaryDirectory(prefix="dmta_replay_") as tmpdir:
        cfg = DMTAConfig(
            target_id="replay_denovo",
            starting_series=list(seed_smiles),
            objectives=[
                ObjectiveSpec("pchembl", "maximize", 5.5, 9.0, weight=2.0),
                ObjectiveSpec("qed", "maximize", 0.30, 0.90, weight=1.0),
                ObjectiveSpec("sa_score", "minimize", 1.5, 5.5, weight=0.8),
            ],
            max_cycles=max_cycles,
            n_proposals_per_cycle=n_proposals_per_cycle,
            oracle_budget=1000,
            review_mode="auto",
            designer_mix={"rdkit_transforms": 0.75, "synthesizable": 0.25},
            patience_cycles=max_cycles + 1,
            seed=seed,
            runs_dir=tmpdir,
            constraints=DesignConstraints(mw_range=(100.0, 650.0), exclude_pains=True),
        )
        cat = BuildingBlockCatalogue.make_toy_catalogue(size=100)
        designers = {
            "rdkit_transforms": RDKitTransformDesigner(extra_rules=extra_rules),
            "synthesizable": SynthesizableDesigner(cat),
        }
        loop = DMTALoop(cfg, designers=designers, predictors={"pchembl": prior_oracle})
        res = loop.run(run_id=f"replay_s{seed}")
        seed_set = {canonical(s) for s in seed_smiles}
        return [s for s in res.all_compounds.keys() if s not in seed_set]


def _aggregate_seed_metrics(seed_runs: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate per-seed metric dicts into mean ± std."""
    if not seed_runs:
        return {}
    keys = list(seed_runs[0].keys())
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in seed_runs], dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4),
        }
    return out


def run_full_retrospective_experiment(
    split: TemporalSplitData,
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    pool_cycles: int = 10,
    pool_batch_size: int = 10,
    denovo_cycles: int = 3,
    denovo_proposals_per_cycle: int = 20,
    mmp_min_support: int = 3,
    n_estimators: int = 50,
) -> Dict[str, Any]:
    """Execute the full Phase 6 retrospective replay + time-split MMP mining ablation."""
    # 1. Strictly time-split MMP mining on PRIOR (year <= split_year) ONLY
    mined_mmps = mine_mmps(
        split.prior["smiles"].tolist(),
        split.prior["pchembl_value"].tolist(),
        property_name="pchembl_value",
        min_support=mmp_min_support,
    )
    design_rules: List[DesignRule] = extract_design_rules(
        mined_mmps,
        min_support=mmp_min_support,
        min_mean_delta=0.10,
        require_positive_ci=False,
        top_k=30,
    )
    mined_transform_rules = rules_to_transform_rules(design_rules)

    # Top prior actives used as starting series for de novo replay (strictly year <= split_year)
    top_prior_df = split.prior.sort_values(["pchembl_value", "smiles"], ascending=[False, True]).head(5)
    seed_smiles = top_prior_df["smiles"].tolist()

    # 2. Pool-based active-learning replay across all seeds
    pool_budget = pool_cycles * pool_batch_size
    pool_runs: Dict[str, List[Dict[str, float]]] = {
        "dmta_ucb_agent": [],
        "baseline_random": [],
        "baseline_static_greedy": [],
        "baseline_prior_nn": [],
    }
    denovo_runs: Dict[str, List[Dict[str, float]]] = {
        "dmta_without_mined_mmp": [],
        "dmta_with_mined_mmp": [],
        "baseline_random_enum": [],
        "baseline_greedy_hill_climb": [],
        "baseline_prior_nn": [],
    }

    for seed in seeds:
        # Train strictly prior-only QSAR surrogate for this seed
        prior_oracle = QSARSurrogateAgent(
            QSARSurrogateConfig(
                property_name="pchembl_value",
                task_type="regression",
                estimator="random_forest",
                n_estimators=n_estimators,
                seed=seed,
            )
        )
        prior_oracle.fit(split.prior["smiles"].tolist(), split.prior["pchembl_value"].tolist())

        # Pool mode
        pool_runs["dmta_ucb_agent"].append(
            run_pool_dmta_active_learning(
                split, cycles=pool_cycles, batch_size=pool_batch_size, n_estimators=n_estimators, seed=seed
            )
        )
        pool_runs["baseline_random"].append(run_pool_random_baseline(split, budget=pool_budget, seed=seed))
        pool_runs["baseline_static_greedy"].append(
            run_pool_greedy_baseline(split, prior_oracle, budget=pool_budget, seed=seed)
        )
        pool_runs["baseline_prior_nn"].append(run_pool_prior_nn_baseline(split, budget=pool_budget, seed=seed))

        # De novo mode (without vs with mined MMP transforms + 3 baselines)
        dn_budget = denovo_cycles * denovo_proposals_per_cycle
        props_no_mmp = _run_denovo_dmta_agent(
            seed_smiles,
            prior_oracle,
            extra_rules=None,
            max_cycles=denovo_cycles,
            n_proposals_per_cycle=denovo_proposals_per_cycle,
            seed=seed,
        )
        props_with_mmp = _run_denovo_dmta_agent(
            seed_smiles,
            prior_oracle,
            extra_rules=mined_transform_rules,
            max_cycles=denovo_cycles,
            n_proposals_per_cycle=denovo_proposals_per_cycle,
            seed=seed,
        )
        props_rand = run_denovo_random_baseline(seed_smiles, n_proposals=dn_budget, seed=seed)
        props_greedy = run_denovo_greedy_hill_climb_baseline(
            seed_smiles, prior_oracle, n_proposals=dn_budget, cycles=denovo_cycles, seed=seed
        )
        props_nn = run_denovo_prior_nn_baseline(split, seed_smiles, n_proposals=dn_budget)

        denovo_runs["dmta_without_mined_mmp"].append(score_denovo_proposals_against_future(props_no_mmp, split))
        denovo_runs["dmta_with_mined_mmp"].append(score_denovo_proposals_against_future(props_with_mmp, split))
        denovo_runs["baseline_random_enum"].append(score_denovo_proposals_against_future(props_rand, split))
        denovo_runs["baseline_greedy_hill_climb"].append(score_denovo_proposals_against_future(props_greedy, split))
        denovo_runs["baseline_prior_nn"].append(score_denovo_proposals_against_future(props_nn, split))

    return {
        "split_summary": split.summary(),
        "seeds": list(seeds),
        "n_mined_mmps_total": len(mined_mmps),
        "n_exported_design_rules": len(design_rules),
        "top_design_rules": [r.to_dict() for r in design_rules],
        "seed_smiles": seed_smiles,
        "pool_replay": {
            name: {"aggregate": _aggregate_seed_metrics(runs), "per_seed": runs}
            for name, runs in pool_runs.items()
        },
        "denovo_replay": {
            name: {"aggregate": _aggregate_seed_metrics(runs), "per_seed": runs}
            for name, runs in denovo_runs.items()
        },
    }
