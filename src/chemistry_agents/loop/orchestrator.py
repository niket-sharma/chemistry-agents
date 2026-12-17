"""Closed-loop Design-Make-Test-Analyze (DMTA) orchestrator (v2 Phase 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED

from ..agents.base_agent import BaseChemistryAgent, PredictionResult
from ..agents.drug_discovery_agent import DrugDiscoveryAgent
from ..design.base import DesignConstraints, Designer, Proposal, SynthesisRoute
from ..design.feasibility import compute_sa_score
from ..design.filters import check_pains, check_property_window, check_reos
from ..design.rdkit_transforms import RDKitTransformDesigner
from ..design.synthesizable import BuildingBlockCatalogue, SynthesizableDesigner
from ..telemetry.chem import canonical
from ..telemetry.recorder import TrajectoryRecorder
from ..telemetry.schema import RunManifest
from .config import DMTAConfig
from .objectives import (
    check_hard_constraints,
    dominated_hypervolume,
    pareto_front_indices,
    score_properties,
    scorer_hash,
)

PredictorFn = Union[BaseChemistryAgent, Callable[[str], Union[float, PredictionResult, Tuple[float, float]]]]


def _rdkit_esol_proxy(smiles: str) -> float:
    """Delaney ESOL linear approximation (J. Chem. Inf. Comput. Sci. 2004, 44, 1000-1005)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return -10.0
    logp = float(Descriptors.MolLogP(mol))
    mw = float(Descriptors.MolWt(mol))
    rb = float(Descriptors.NumRotatableBonds(mol))
    n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    n_heavy = max(1, mol.GetNumHeavyAtoms())
    ap = n_arom / n_heavy
    return float(0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap)


def builtin_property_predictors() -> Dict[str, Callable[[str], float]]:
    """Deterministic offline RDKit property calculators available by default."""

    def _mol_prop(fn: Callable[[Chem.Mol], float]) -> Callable[[str], float]:
        def _eval(smiles: str) -> float:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smiles!r}")
            return float(fn(mol))

        return _eval

    return {
        "qed": _mol_prop(QED.qed),
        "logp": _mol_prop(Descriptors.MolLogP),
        "tpsa": _mol_prop(Descriptors.TPSA),
        "mw": _mol_prop(Descriptors.MolWt),
        "sa_score": lambda s: float(compute_sa_score(s) or 10.0),
        "solubility": _rdkit_esol_proxy,
    }


def _mmff94_strain_energy(smiles: str, seed: int = 0) -> Optional[float]:
    """Optional fast RDKit ETKDGv3 + MMFF94 conformer energy check (kcal/mol)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed) if seed > 0 else 1
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        return None
    props = AllChem.MMFFGetMoleculeProperties(mol_h)
    if props is None:
        return None
    ff = AllChem.MMFFGetMoleculeForceField(mol_h, props)
    if ff is None:
        return None
    ff.Minimize(maxIts=200)
    return float(ff.CalcEnergy())


@dataclass
class CompoundRecord:
    """Full record for one evaluated molecule in a DMTA campaign."""

    smiles: str
    parent_smiles: Optional[str]
    cycle_introduced: int
    transform_name: str
    provenance: str
    route: Optional[SynthesisRoute]
    properties: Dict[str, float]
    confidences: Dict[str, float]
    desirabilities: Dict[str, float]
    aggregate_desirability: float
    constraint_violations: List[str]
    provenance_chain: List[Dict[str, Any]]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_compliant(self) -> bool:
        return len(self.constraint_violations) == 0

    def desirability_vector(self, prop_names: Sequence[str]) -> Tuple[float, ...]:
        return tuple(float(self.desirabilities.get(p, 0.0)) for p in prop_names)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "smiles": self.smiles,
            "parent_smiles": self.parent_smiles,
            "cycle_introduced": self.cycle_introduced,
            "transform_name": self.transform_name,
            "provenance": self.provenance,
            "synthesizability_kind": "route_backed" if self.route is not None else "score_estimated",
            "route": self.route.to_dict() if self.route is not None else None,
            "properties": dict(self.properties),
            "confidences": dict(self.confidences),
            "desirabilities": dict(self.desirabilities),
            "aggregate_desirability": float(self.aggregate_desirability),
            "constraint_violations": list(self.constraint_violations),
            "provenance_chain": list(self.provenance_chain),
            "metadata": dict(self.metadata),
        }


@dataclass
class CycleSummary:
    """Per-cycle summary statistics for reporting and decision making."""

    cycle: int
    n_proposed: int
    n_scored: int
    n_compliant_scored: int
    front_size: int
    hypervolume: float
    hypervolume_delta: float
    mean_front_desirability: float
    sar_summary: Dict[str, Dict[str, Any]]
    decision: str
    strategy_tags: List[str]
    oracle_calls_total: int
    cost_usd_total: float
    review_action: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle": self.cycle,
            "n_proposed": self.n_proposed,
            "n_scored": self.n_scored,
            "n_compliant_scored": self.n_compliant_scored,
            "front_size": self.front_size,
            "hypervolume": float(self.hypervolume),
            "hypervolume_delta": float(self.hypervolume_delta),
            "mean_front_desirability": float(self.mean_front_desirability),
            "sar_summary": self.sar_summary,
            "decision": self.decision,
            "strategy_tags": list(self.strategy_tags),
            "oracle_calls_total": self.oracle_calls_total,
            "cost_usd_total": float(self.cost_usd_total),
            "review_action": self.review_action,
        }


@dataclass
class LoopResult:
    """Complete result returned by ``DMTALoop.run()``."""

    run_id: str
    run_dir: Path
    target_id: str
    stop_reason: str
    cycles: List[CycleSummary]
    pareto_front: List[CompoundRecord]
    all_compounds: Dict[str, CompoundRecord]
    manifest: RunManifest
    report_md_path: Path
    report_json_path: Path


class DMTALoop:
    """Closed-loop Design-Make-Test-Analyze orchestrator."""

    def __init__(
        self,
        config: DMTAConfig,
        *,
        designers: Optional[Dict[str, Designer]] = None,
        predictors: Optional[Dict[str, PredictorFn]] = None,
        lead_advisor: Optional[DrugDiscoveryAgent] = None,
        chemstore: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.lead_advisor = lead_advisor
        self.chemstore = chemstore
        self.designers: Dict[str, Designer] = designers or self._default_designers()
        self.predictors: Dict[str, PredictorFn] = {
            **builtin_property_predictors(),
            **(predictors or {}),
        }
        missing = [o.property_name for o in config.objectives if o.property_name not in self.predictors]
        if missing:
            raise ValueError(
                f"No predictors configured for objective(s): {missing}. "
                f"Available: {sorted(self.predictors.keys())}"
            )

    @staticmethod
    def _default_designers() -> Dict[str, Designer]:
        catalogue = BuildingBlockCatalogue.make_toy_catalogue(size=100)
        return {
            "rdkit_transforms": RDKitTransformDesigner(),
            "synthesizable": SynthesizableDesigner(catalogue),
        }

    def _call_predictor(
        self,
        prop_name: str,
        smiles: str,
        recorder: TrajectoryRecorder,
    ) -> Tuple[float, float]:
        """Invoke a single property predictor and record it as a traced oracle call."""
        predictor = self.predictors[prop_name]
        t0 = time.perf_counter()
        tool_name = (
            f"{type(predictor).__name__}.predict_single[{prop_name}]"
            if isinstance(predictor, BaseChemistryAgent)
            else f"Predictor.{prop_name}"
        )
        try:
            if isinstance(predictor, BaseChemistryAgent):
                res = predictor.predict_single(smiles)
                if res.additional_info and "error" in res.additional_info:
                    raise ValueError(str(res.additional_info["error"]))
                val = float(res.prediction)
                conf = float(res.confidence) if res.confidence is not None else 1.0
            else:
                out = predictor(smiles)
                if isinstance(out, PredictionResult):
                    val = float(out.prediction)
                    conf = float(out.confidence) if out.confidence is not None else 1.0
                elif isinstance(out, tuple) and len(out) == 2:
                    val, conf = float(out[0]), float(out[1])
                else:
                    val, conf = float(out), 1.0
        except Exception as exc:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            recorder.record_tool_call(
                tool_name=tool_name,
                arguments={"smiles": smiles, "canonical_smiles": canonical(smiles), "property_name": prop_name},
                returned=None,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=duration_ms,
                is_oracle_call=True,
                implicit_step_kind="predict",
            )
            raise

        duration_ms = (time.perf_counter() - t0) * 1000.0
        recorder.record_tool_call(
            tool_name=tool_name,
            arguments={"smiles": smiles, "canonical_smiles": canonical(smiles), "property_name": prop_name},
            returned={"property_name": prop_name, "value": val, "confidence": conf},
            ok=True,
            error=None,
            duration_ms=duration_ms,
            is_oracle_call=True,
            implicit_step_kind="predict",
        )
        return val, conf

    def _score_compound(
        self,
        smiles: str,
        *,
        parent_smiles: Optional[str],
        cycle: int,
        transform_name: str,
        provenance: str,
        route: Optional[SynthesisRoute],
        provenance_chain: List[Dict[str, Any]],
        recorder: TrajectoryRecorder,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[CompoundRecord]:
        """Score one compound across all configured objectives respecting oracle budget."""
        assert recorder.manifest is not None
        n_props = len(self.config.objectives)
        oracle_used = int(recorder.manifest.totals["n_oracle_calls"])
        if oracle_used + n_props > self.config.oracle_budget:
            return None

        properties: Dict[str, float] = {}
        confidences: Dict[str, float] = {}
        for spec in self.config.objectives:
            val, conf = self._call_predictor(spec.property_name, smiles, recorder)
            properties[spec.property_name] = val
            confidences[spec.property_name] = conf

        violations = check_hard_constraints(properties, self.config.objectives)
        # Also verify design-level structural/property constraints so non-compliant hits never enter front
        if self.config.constraints.exclude_pains and check_pains(smiles):
            violations.append("pains_alert")
        if self.config.constraints.exclude_reos and check_reos(smiles):
            violations.append("reos_alert")
        if self.config.constraints.require_route and route is None and cycle > 0:
            violations.append("missing_route")
        violations.extend(check_property_window(smiles, self.config.constraints))

        desirabilities, agg = score_properties(properties, self.config.objectives)
        return CompoundRecord(
            smiles=smiles,
            parent_smiles=parent_smiles,
            cycle_introduced=cycle,
            transform_name=transform_name,
            provenance=provenance,
            route=route,
            properties=properties,
            confidences=confidences,
            desirabilities=desirabilities,
            aggregate_desirability=agg,
            constraint_violations=violations,
            provenance_chain=provenance_chain,
            metadata=dict(metadata or {}),
        )

    def _compute_front(self, compounds: Dict[str, CompoundRecord]) -> Tuple[List[CompoundRecord], float]:
        prop_names = [o.property_name for o in self.config.objectives]
        compliant = [rec for rec in compounds.values() if rec.is_compliant]
        if not compliant:
            return [], 0.0
        vectors = [rec.desirability_vector(prop_names) for rec in compliant]
        idx = pareto_front_indices(vectors)
        front = [compliant[i] for i in idx]
        front.sort(key=lambda r: (-r.aggregate_desirability, r.smiles))
        hv = dominated_hypervolume([r.desirability_vector(prop_names) for r in front])
        return front, hv

    def _extract_sar_summary(
        self,
        new_records: Sequence[CompoundRecord],
        all_compounds: Dict[str, CompoundRecord],
    ) -> Dict[str, Dict[str, Any]]:
        """Attribute mean property deltas back to each transform applied in this cycle."""
        by_transform: Dict[str, Dict[str, List[float]]] = {}
        for rec in new_records:
            if rec.parent_smiles is None or rec.parent_smiles not in all_compounds:
                continue
            parent = all_compounds[rec.parent_smiles]
            bucket = by_transform.setdefault(rec.transform_name, {})
            for spec in self.config.objectives:
                p = spec.property_name
                if p in rec.properties and p in parent.properties:
                    bucket.setdefault(p, []).append(rec.properties[p] - parent.properties[p])
            bucket.setdefault("aggregate_desirability", []).append(
                rec.aggregate_desirability - parent.aggregate_desirability
            )

        summary: Dict[str, Dict[str, Any]] = {}
        for tname in sorted(by_transform.keys()):
            props_map = by_transform[tname]
            n_obs = len(props_map.get("aggregate_desirability", []))
            summary[tname] = {
                "count": n_obs,
                "mean_deltas": {
                    k: round(sum(vals) / len(vals), 4) for k, vals in props_map.items() if vals
                },
            }
        return summary

    def _derive_strategy_prior(self, front: Sequence[CompoundRecord]) -> List[str]:
        """Reuse DrugDiscoveryAgent optimization strategy logic as a prior on transform tags."""
        if not front:
            return []
        top = front[0]

        # 1. If a loaded DrugDiscoveryAgent is attached, consult optimize_lead_compound directly
        if self.lead_advisor is not None and self.lead_advisor.is_loaded:
            try:
                advice = self.lead_advisor.optimize_lead_compound(top.smiles)
                areas = [s.get("area", "") for s in advice.get("recommended_strategies", []) if isinstance(s, dict)]
                mapped = [a for a in areas if a]
                if mapped:
                    return list(dict.fromkeys(mapped))
            except Exception:
                pass

        # 2. Reuse DrugDiscoveryAgent's strategy taxonomy from observed objective gaps
        needs: Dict[str, Any] = {}
        for spec in self.config.objectives:
            d = top.desirabilities.get(spec.property_name, 1.0)
            if d < 0.75:
                if spec.property_name in {"solubility", "logp"}:
                    needs["solubility"] = {"gap": 1.0 - d}
                elif spec.property_name in {"qed", "mw", "tpsa", "sa_score"}:
                    needs["drug_likeness"] = {"gap": 1.0 - d}
                else:
                    needs["potency"] = {"gap": 1.0 - d}

        tags: List[str] = []
        if needs:
            advisor = self.lead_advisor or object.__new__(DrugDiscoveryAgent)
            strategies = advisor._generate_optimization_strategies(
                PredictionResult(smiles=top.smiles, prediction=top.aggregate_desirability),
                needs,
            )
            for s in strategies:
                area = s.get("area")
                if area:
                    tags.append(str(area))
            if "potency" in needs:
                tags.append("potency")
        return list(dict.fromkeys(tags))

    def _allocate_proposals(self, designer_mix: Dict[str, float], total_n: int) -> List[Tuple[str, int]]:
        active_names = [name for name in designer_mix if name in self.designers and designer_mix[name] > 0]
        if not active_names:
            return []
        total_w = sum(designer_mix[name] for name in active_names)
        allocations: List[Tuple[str, int]] = []
        assigned = 0
        for idx, name in enumerate(active_names):
            if idx == len(active_names) - 1:
                quota = max(0, total_n - assigned)
            else:
                quota = int(round(total_n * (designer_mix[name] / total_w)))
                assigned += quota
            if quota > 0:
                allocations.append((name, quota))
        return allocations

    def _handle_gated_review(
        self,
        cycle: int,
        run_dir: Path,
        summary: CycleSummary,
        front: Sequence[CompoundRecord],
        recorder: TrajectoryRecorder,
    ) -> Dict[str, Any]:
        """Write review_request.json and block until review_decision.json appears."""
        cycle_dir = run_dir / f"cycle_{cycle}"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        req_path = cycle_dir / "review_request.json"
        dec_path = cycle_dir / "review_decision.json"

        request_payload = {
            "cycle": cycle,
            "target_id": self.config.target_id,
            "cycle_summary": summary.to_dict(),
            "top_front": [r.to_dict() for r in front[:5]],
            "expected_decision_schema": {
                "action": "approve | stop | adjust",
                "reviewer": "<name>",
                "notes": "<optional>",
                "strategy_tags": ["<optional override>"],
                "designer_mix": {"<optional override>": 1.0},
            },
        }
        with open(req_path, "w", encoding="utf-8") as fh:
            json.dump(request_payload, fh, indent=2, sort_keys=True)

        with recorder.step(
            "review",
            inputs={"cycle": cycle, "review_request_path": str(req_path), "decision_path": str(dec_path)},
        ) as handle:
            deadline = time.perf_counter() + self.config.review_timeout_s
            while not dec_path.exists():
                if time.perf_counter() > deadline:
                    raise TimeoutError(
                        f"Gated review timed out after {self.config.review_timeout_s}s waiting for {dec_path}"
                    )
                time.sleep(self.config.review_poll_s)

            with open(dec_path, "r", encoding="utf-8") as fh:
                decision = json.load(fh)
            handle.set_outputs({"decision": decision})
            return decision

    def run(self, run_id: Optional[str] = None) -> LoopResult:
        """Execute the full closed DMTA loop and emit trajectory + reports."""
        from .report import write_run_report

        recorder = TrajectoryRecorder(runs_dir=self.config.runs_dir)
        obj_hash = scorer_hash(self.config.objectives)
        cfg_hash = self.config.config_hash()

        obj_names = {o.property_name for o in self.config.objectives}
        manifest = recorder.start_run(
            run_id=run_id,
            seed=self.config.seed,
            config={**self.config.to_dict(), "config_hash": cfg_hash, "scorer_hash": obj_hash},
            model_identifiers={
                p: type(fn).__name__ for p, fn in self.predictors.items() if p in obj_names
            },
            data_versions={"target_id": self.config.target_id},
        )
        assert recorder.run_dir is not None
        run_dir = recorder.run_dir

        all_compounds: Dict[str, CompoundRecord] = {}
        seen_smiles: Set[str] = set()
        cycles: List[CycleSummary] = []
        active_mix = dict(self.config.designer_mix)
        active_strategy_tags: List[str] = list(self.config.constraints.strategy_tags or [])

        # --- Cycle 0: evaluate starting series ---
        with recorder.step("predict", inputs={"cycle": 0, "stage": "starting_series"}) as handle:
            seed_scored: List[str] = []
            for raw_smi in self.config.starting_series:
                smi = canonical(raw_smi)
                if smi is None or smi in seen_smiles:
                    continue
                seen_smiles.add(smi)
                rec = self._score_compound(
                    smi,
                    parent_smiles=None,
                    cycle=0,
                    transform_name="seed",
                    provenance="starting_series",
                    route=None,
                    provenance_chain=[
                        {"smiles": smi, "cycle": 0, "transform": "seed", "provenance": "starting_series"}
                    ],
                    recorder=recorder,
                )
                if rec is not None:
                    all_compounds[smi] = rec
                    seed_scored.append(smi)
            handle.set_outputs({"scored_smiles": seed_scored})

        front, prev_hv = self._compute_front(all_compounds)
        active_strategy_tags = active_strategy_tags or self._derive_strategy_prior(front)
        no_improve_streak = 0
        stop_reason = "max_cycles"

        # --- Main DMTA Cycles 1..max_cycles ---
        for cycle in range(1, self.config.max_cycles + 1):
            # Check budget before designing
            if int(manifest.totals["n_oracle_calls"]) + len(self.config.objectives) > self.config.oracle_budget:
                stop_reason = "oracle_budget_exhausted"
                break
            if manifest.totals["cost_usd"] >= self.config.cost_budget_usd:
                stop_reason = "cost_budget_exhausted"
                break

            parent_pool = [r.smiles for r in front] or list(all_compounds.keys())
            cycle_constraints = DesignConstraints(
                mw_range=self.config.constraints.mw_range,
                logp_range=self.config.constraints.logp_range,
                tpsa_range=self.config.constraints.tpsa_range,
                hbd_max=self.config.constraints.hbd_max,
                hba_max=self.config.constraints.hba_max,
                rotbonds_max=self.config.constraints.rotbonds_max,
                exclude_pains=self.config.constraints.exclude_pains,
                exclude_reos=self.config.constraints.exclude_reos,
                require_route=self.config.constraints.require_route,
                seen_smiles=set(seen_smiles),
                strategy_tags=active_strategy_tags or None,
            )

            # 1. DESIGN
            cycle_proposals: List[Proposal] = []
            cycle_seen: Set[str] = set(seen_smiles)
            for d_name, quota in self._allocate_proposals(active_mix, self.config.n_proposals_per_cycle):
                designer = self.designers[d_name]
                cycle_constraints.seen_smiles = set(cycle_seen)
                props = designer.propose(
                    parent_pool,
                    n=quota,
                    constraints=cycle_constraints,
                    seed=self.config.seed + cycle * 97,
                    recorder=recorder,
                )
                for p in props:
                    if p.smiles not in cycle_seen:
                        if self.chemstore is not None and self.chemstore.is_known(p.smiles):
                            continue
                        cycle_seen.add(p.smiles)
                        cycle_proposals.append(p)

            # 2. TEST
            new_records: List[CompoundRecord] = []
            with recorder.step(
                "predict",
                inputs={"cycle": cycle, "n_proposals": len(cycle_proposals)},
            ) as handle:
                for prop in cycle_proposals:
                    parent_rec = all_compounds.get(prop.parent_smiles)
                    base_chain = list(parent_rec.provenance_chain) if parent_rec is not None else []
                    chain = base_chain + [
                        {
                            "smiles": prop.smiles,
                            "cycle": cycle,
                            "transform": prop.transform_name,
                            "provenance": prop.provenance,
                        }
                    ]
                    rec = self._score_compound(
                        prop.smiles,
                        parent_smiles=prop.parent_smiles,
                        cycle=cycle,
                        transform_name=prop.transform_name,
                        provenance=prop.provenance,
                        route=prop.route,
                        provenance_chain=chain,
                        recorder=recorder,
                        metadata=prop.metadata,
                    )
                    if rec is None:
                        break
                    seen_smiles.add(prop.smiles)
                    all_compounds[prop.smiles] = rec
                    new_records.append(rec)

                # Optional top-k 3D conformer strain check
                if self.config.enable_3d_strain_check and new_records:
                    top_k = sorted(new_records, key=lambda r: -r.aggregate_desirability)[: self.config.top_k_validate]
                    for rec in top_k:
                        t0 = time.perf_counter()
                        energy = _mmff94_strain_energy(rec.smiles, seed=self.config.seed + cycle)
                        recorder.record_tool_call(
                            tool_name="RDKit.MMFF94Optimize",
                            arguments={"smiles": rec.smiles, "canonical_smiles": rec.smiles},
                            returned={"mmff94_energy_kcal_mol": energy},
                            ok=energy is not None,
                            error=None if energy is not None else "3D embedding or MMFF94 failed",
                            duration_ms=(time.perf_counter() - t0) * 1000.0,
                            is_oracle_call=False,
                            implicit_step_kind="simulate",
                        )
                        rec.metadata["mmff94_energy_kcal_mol"] = energy

                handle.set_outputs(
                    {
                        "n_scored": len(new_records),
                        "scored_smiles": [r.smiles for r in new_records],
                    }
                )

            # 3. ANALYZE
            with recorder.step(
                "analyze",
                inputs={"cycle": cycle, "config_hash": cfg_hash, "scorer_hash": obj_hash},
            ) as handle:
                front, hv = self._compute_front(all_compounds)
                hv_delta = hv - prev_hv
                mean_desirability = (
                    sum(r.aggregate_desirability for r in front) / len(front) if front else 0.0
                )
                sar_summary = self._extract_sar_summary(new_records, all_compounds)
                neighbor_context: Dict[str, Any] = {}
                if self.chemstore is not None and front:
                    top_smi = front[0].smiles
                    nns = self.chemstore.nearest_neighbors(top_smi, k=3, threshold=0.3)
                    neighbor_context = {
                        "query_smiles": top_smi,
                        "neighbors": [{"smiles": h.smiles, "score": round(h.score, 4)} for h in nns],
                    }
                handle.set_outputs(
                    {
                        "config_hash": cfg_hash,
                        "scorer_hash": obj_hash,
                        "front_size": len(front),
                        "front_smiles": [r.smiles for r in front],
                        "hypervolume": hv,
                        "hypervolume_delta": hv_delta,
                        "mean_front_desirability": mean_desirability,
                        "sar_summary": sar_summary,
                        **({"chemstore_neighbors": neighbor_context} if neighbor_context else {}),
                    }
                )

            if hv_delta <= 1e-9:
                no_improve_streak += 1
            else:
                no_improve_streak = 0
            prev_hv = hv

            # 4. DECIDE
            next_tags = self._derive_strategy_prior(front)
            decision_action = "continue"
            if int(manifest.totals["n_oracle_calls"]) + len(self.config.objectives) > self.config.oracle_budget:
                decision_action = "stop"
                stop_reason = "oracle_budget_exhausted"
            elif manifest.totals["cost_usd"] >= self.config.cost_budget_usd:
                decision_action = "stop"
                stop_reason = "cost_budget_exhausted"
            elif cycle >= self.config.max_cycles:
                decision_action = "stop"
                stop_reason = "max_cycles"
            elif no_improve_streak >= self.config.patience_cycles:
                decision_action = "stop"
                stop_reason = f"no_improvement_for_{no_improve_streak}_cycles"

            with recorder.step(
                "decide",
                inputs={"cycle": cycle, "hv_delta": hv_delta, "no_improve_streak": no_improve_streak},
            ) as handle:
                active_strategy_tags = next_tags
                handle.set_outputs(
                    {
                        "decision": decision_action,
                        "stop_reason": stop_reason if decision_action == "stop" else None,
                        "strategy_tags": active_strategy_tags,
                        "designer_mix": dict(active_mix),
                    }
                )

            summary = CycleSummary(
                cycle=cycle,
                n_proposed=len(cycle_proposals),
                n_scored=len(new_records),
                n_compliant_scored=sum(1 for r in new_records if r.is_compliant),
                front_size=len(front),
                hypervolume=hv,
                hypervolume_delta=hv_delta,
                mean_front_desirability=mean_desirability,
                sar_summary=sar_summary,
                decision=decision_action,
                strategy_tags=list(active_strategy_tags),
                oracle_calls_total=int(manifest.totals["n_oracle_calls"]),
                cost_usd_total=float(manifest.totals["cost_usd"]),
            )

            # 5. REVIEW (human-in-the-loop gate)
            if self.config.review_mode == "gated":
                review_dec = self._handle_gated_review(cycle, run_dir, summary, front, recorder)
                review_action = str(review_dec.get("action", "approve")).lower()
                summary.review_action = review_action
                if "strategy_tags" in review_dec and isinstance(review_dec["strategy_tags"], list):
                    active_strategy_tags = [str(t) for t in review_dec["strategy_tags"]]
                if "designer_mix" in review_dec and isinstance(review_dec["designer_mix"], dict):
                    active_mix = {str(k): float(v) for k, v in review_dec["designer_mix"].items()}
                if review_action == "stop":
                    decision_action = "stop"
                    stop_reason = "stopped_by_reviewer"
                    summary.decision = "stop"

            cycles.append(summary)
            if decision_action == "stop":
                break

        finished_manifest = recorder.finish_run()
        result = LoopResult(
            run_id=finished_manifest.run_id,
            run_dir=run_dir,
            target_id=self.config.target_id,
            stop_reason=stop_reason,
            cycles=cycles,
            pareto_front=front,
            all_compounds=all_compounds,
            manifest=finished_manifest,
            report_md_path=run_dir / "report.md",
            report_json_path=run_dir / "report.json",
        )
        write_run_report(result, self.config)
        return result
