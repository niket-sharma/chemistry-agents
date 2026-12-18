#!/usr/bin/env python3
"""Phase 10.3 Build-vs-Buy Harness Comparison: chemistry-agents v2 vs. ChemCrow 0.3.24.

Runs both systems through the Phase 1 TrajectoryRecorder and Phase 4 evaluation harness
(`evaluate_run_dir`, `check_determinism`) on an identical offline chemistry tool benchmark
plus setup-burden probes, emitting `benchmarks/build_vs_buy/results.json`.

Usage:
    python benchmarks/build_vs_buy/run_chemcrow_comparison.py \
        --chemcrow-python /tmp/chemcrow_probe_venv/bin/python \
        --out benchmarks/build_vs_buy/results.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

from rdkit import Chem
from rdkit.Chem import Descriptors

from chemistry_agents.chemstore import batch_tanimoto, smiles_to_packed_fp, standardize_smiles
from chemistry_agents.design import BuildingBlockCatalogue, RDKitTransformDesigner, SynthesizableDesigner
from chemistry_agents.design.filters import check_pains, check_reos
from chemistry_agents.evals.checks import check_determinism, evaluate_run_dir
from chemistry_agents.evals.taxonomy import aggregate_taxonomy
from chemistry_agents.telemetry.recorder import TrajectoryRecorder

TEST_CASES = [
    {"id": "mw_aspirin", "kind": "mw", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    {"id": "mw_ibuprofen", "kind": "mw", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
    {"id": "mw_caffeine", "kind": "mw", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
    {"id": "mw_invalid", "kind": "mw", "smiles": "NOT_A_VALID_SMILES(("},
    {
        "id": "sim_aspirin_ibuprofen",
        "kind": "similarity",
        "smiles_a": "CC(=O)Oc1ccccc1C(=O)O",
        "smiles_b": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    },
    {
        "id": "sim_salt_identity",
        "kind": "similarity",
        "smiles_a": "O=C([O-])c1ccccc1.[Na+]",
        "smiles_b": "O=C(O)c1ccccc1",
    },
    {
        "id": "sim_invalid",
        "kind": "similarity",
        "smiles_a": "NOT_A_SMILES",
        "smiles_b": "CCO",
    },
    {"id": "safety_aspirin", "kind": "safety_alert", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    {"id": "design_aspirin", "kind": "analog_design", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
]

CHEMCROW_WORKER_SCRIPT = r'''
import json, sys, time
cases = json.loads(sys.stdin.read())
out = {"import_ok": False, "init_offline_ok": False, "init_offline_error": None, "results": []}
try:
    import chemcrow
    out["import_ok"] = True
    out["version"] = getattr(chemcrow, "__version__", "unknown")
except Exception as exc:
    out["import_error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(out))
    sys.exit(0)

try:
    from chemcrow.agents import ChemCrow
    ChemCrow()
    out["init_offline_ok"] = True
except Exception as exc:
    out["init_offline_error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"

from chemcrow.tools.rdkit import FuncGroups, MolSimilarity, SMILES2Weight
from chemcrow.tools.safety import ControlChemCheck

mw_tool = SMILES2Weight()
sim_tool = MolSimilarity()
fg_tool = FuncGroups()
safety_tool = ControlChemCheck()

for c in cases:
    t0 = time.perf_counter()
    kind = c["kind"]
    rec = {"id": c["id"], "kind": kind, "tool_name": "", "arguments": {}, "ok": True, "error": None, "returned": None}
    try:
        if kind == "mw":
            rec["tool_name"] = "ChemCrow.SMILES2Weight"
            rec["arguments"] = {"smiles": c["smiles"]}
            res = mw_tool._run(c["smiles"])
            rec["returned"] = res
            if isinstance(res, str) and "invalid" in res.lower():
                rec["ok"] = False
                rec["error"] = res
        elif kind == "similarity":
            rec["tool_name"] = "ChemCrow.MolSimilarity"
            pair = f"{c['smiles_a']}.{c['smiles_b']}"
            rec["arguments"] = {"smiles_pair": pair}
            res = sim_tool._run(pair)
            rec["returned"] = res
            if isinstance(res, str) and ("error" in res.lower() or "not a valid" in res.lower()):
                rec["ok"] = False
                rec["error"] = res
        elif kind == "safety_alert":
            rec["tool_name"] = "ChemCrow.ControlChemCheck"
            rec["arguments"] = {"smiles": c["smiles"]}
            rec["returned"] = safety_tool._run(c["smiles"])
            # Also record FuncGroups diagnostic on aspirin
            rec["func_groups_aspirin"] = fg_tool._run(c["smiles"])
        elif kind == "analog_design":
            rec["tool_name"] = "ChemCrow.AnalogDesign"
            rec["arguments"] = {"smiles": c["smiles"]}
            rec["ok"] = False
            rec["error"] = "Unsupported offline: ChemCrow has no offline route-backed/DMTA analog designer without LLM API"
    except Exception as exc:
        rec["ok"] = False
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    out["results"].append(rec)

print(json.dumps(out))
'''


def _run_chemistry_agents_suite(runs_dir: Path, run_id: str, seed: int = 0) -> Dict[str, Any]:
    recorder = TrajectoryRecorder(runs_dir=runs_dir)
    recorder.start_run(
        run_id=run_id,
        seed=seed,
        config={"system": "chemistry-agents-v2", "mode": "offline_cpu"},
        model_identifiers={"system": "chemistry-agents@2.0.0"},
        data_versions={"suite": "build_vs_buy_v1"},
    )
    cat = BuildingBlockCatalogue.make_toy_catalogue(size=50)
    synth = SynthesizableDesigner(cat)
    td = RDKitTransformDesigner()

    case_outputs: List[Dict[str, Any]] = []
    for c in TEST_CASES:
        kind = c["kind"]
        t0 = time.perf_counter()
        if kind == "mw":
            with recorder.step(
                "predict",
                inputs={"case_id": c["id"], "intended_tool_calls": [{"tool_name": "chemistry_agents.mw", "arguments": {"smiles": c["smiles"]}}]},
            ) as st:
                std = standardize_smiles(c["smiles"])
                if std is None:
                    err = "Invalid SMILES string"
                    dur = round((time.perf_counter() - t0) * 1000.0, 3)
                    recorder.record_tool_call("chemistry_agents.mw", {"smiles": c["smiles"]}, None, ok=False, error=err, duration_ms=dur)
                    st.set_outputs({"valid": False, "error": err})
                    case_outputs.append({"id": c["id"], "ok": False, "returned": None, "error": err, "duration_ms": dur})
                else:
                    mol = Chem.MolFromSmiles(std.smiles)
                    mw = round(float(Descriptors.MolWt(mol)), 4)
                    dur = round((time.perf_counter() - t0) * 1000.0, 3)
                    recorder.record_tool_call("chemistry_agents.mw", {"smiles": c["smiles"]}, mw, ok=True, duration_ms=dur)
                    st.set_outputs({"smiles": std.smiles, "mw": mw})
                    case_outputs.append({"id": c["id"], "ok": True, "returned": mw, "error": None, "duration_ms": dur})
        elif kind == "similarity":
            args = {"smiles_a": c["smiles_a"], "smiles_b": c["smiles_b"]}
            with recorder.step(
                "search",
                inputs={"case_id": c["id"], "intended_tool_calls": [{"tool_name": "chemstore.tanimoto", "arguments": args}]},
            ) as st:
                sa = standardize_smiles(c["smiles_a"])
                sb = standardize_smiles(c["smiles_b"])
                if sa is None or sb is None:
                    err = "Invalid SMILES string"
                    dur = round((time.perf_counter() - t0) * 1000.0, 3)
                    recorder.record_tool_call("chemstore.tanimoto", args, None, ok=False, error=err, duration_ms=dur)
                    st.set_outputs({"valid": False, "error": err})
                    case_outputs.append({"id": c["id"], "ok": False, "returned": None, "error": err, "duration_ms": dur})
                else:
                    fa = smiles_to_packed_fp(sa.smiles)
                    fb = smiles_to_packed_fp(sb.smiles)
                    assert fa is not None and fb is not None
                    sim = round(float(batch_tanimoto(fa, fb.reshape(1, -1))[0]), 4)
                    dur = round((time.perf_counter() - t0) * 1000.0, 3)
                    recorder.record_tool_call("chemstore.tanimoto", args, sim, ok=True, duration_ms=dur)
                    st.set_outputs({"smiles_a": sa.smiles, "smiles_b": sb.smiles, "tanimoto": sim})
                    case_outputs.append({"id": c["id"], "ok": True, "returned": sim, "error": None, "duration_ms": dur})
        elif kind == "safety_alert":
            args = {"smiles": c["smiles"]}
            with recorder.step(
                "analyze",
                inputs={"case_id": c["id"], "intended_tool_calls": [{"tool_name": "design.filters.alerts", "arguments": args}]},
            ) as st:
                pains = check_pains(c["smiles"])
                reos = check_reos(c["smiles"])
                res = {"pains": pains, "reos": reos, "controlled_chemical_check": "not_implemented"}
                dur = round((time.perf_counter() - t0) * 1000.0, 3)
                recorder.record_tool_call("design.filters.alerts", args, res, ok=True, duration_ms=dur)
                st.set_outputs({"smiles": c["smiles"], **res})
                case_outputs.append({"id": c["id"], "ok": True, "returned": res, "error": None, "duration_ms": dur})
        elif kind == "analog_design":
            args = {"smiles": c["smiles"], "n": 10}
            with recorder.step(
                "design",
                inputs={"case_id": c["id"], "intended_tool_calls": [{"tool_name": "design.propose", "arguments": args}]},
            ) as st:
                p_td = td.propose([c["smiles"]], n=5, seed=seed)
                p_sy = synth.propose([c["smiles"]], n=5, seed=seed)
                props = p_td + p_sy
                dur = round((time.perf_counter() - t0) * 1000.0, 3)
                recorder.record_tool_call("design.propose", args, {"n_proposals": len(props)}, ok=True, duration_ms=dur)
                st.set_outputs({
                    "proposals": [p.to_dict() for p in props],
                    "n_route_backed": sum(1 for p in props if p.route is not None),
                })
                case_outputs.append(
                    {
                        "id": c["id"],
                        "ok": True,
                        "returned": {"n_proposals": len(props), "n_route_backed": sum(1 for p in props if p.route is not None)},
                        "error": None,
                        "duration_ms": dur,
                    }
                )

    manifest = recorder.finish_run()
    return {"run_dir": str(recorder.run_dir), "manifest_totals": manifest.totals, "cases": case_outputs}


def _run_chemcrow_suite(
    chemcrow_python: Path,
    runs_dir: Path,
    run_id: str,
    seed: int = 0,
) -> Dict[str, Any]:
    proc = subprocess.run(
        [str(chemcrow_python), "-c", CHEMCROW_WORKER_SCRIPT],
        input=json.dumps(TEST_CASES),
        text=True,
        capture_output=True,
        check=True,
    )
    # Last JSON line on stdout
    raw_lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    payload = json.loads(raw_lines[-1])

    recorder = TrajectoryRecorder(runs_dir=runs_dir)
    recorder.start_run(
        run_id=run_id,
        seed=seed,
        config={"system": f"chemcrow@{payload.get('version', '0.3.24')}", "mode": "offline_tool_adapter"},
        model_identifiers={"system": f"chemcrow@{payload.get('version', '0.3.24')}"},
        data_versions={"suite": "build_vs_buy_v1"},
    )
    for rec in payload.get("results", []):
        kind_map = {"mw": "predict", "similarity": "search", "safety_alert": "analyze", "analog_design": "design"}
        step_kind = kind_map.get(rec["kind"], "analyze")
        with recorder.step(
            step_kind,
            inputs={
                "case_id": rec["id"],
                "intended_tool_calls": [{"tool_name": rec["tool_name"], "arguments": rec["arguments"]}],
            },
        ) as st:
            recorder.record_tool_call(
                rec["tool_name"],
                rec["arguments"],
                rec.get("returned"),
                ok=bool(rec["ok"]),
                error=rec.get("error"),
                duration_ms=float(rec.get("duration_ms", 0.0)),
            )
            st.set_outputs({"returned": rec.get("returned"), "ok": rec["ok"], "error": rec.get("error")})

    manifest = recorder.finish_run()
    return {
        "run_dir": str(recorder.run_dir),
        "manifest_totals": manifest.totals,
        "import_ok": payload.get("import_ok"),
        "version": payload.get("version"),
        "init_offline_ok": payload.get("init_offline_ok"),
        "init_offline_error": payload.get("init_offline_error"),
        "cases": payload.get("results", []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 10.3 Build-vs-Buy comparison.")
    parser.add_argument("--chemcrow-python", type=Path, default=None, help="Path to Python interpreter with chemcrow installed")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/build_vs_buy/results.json"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="ca_bvb_") as tmp:
        tmp_path = Path(tmp)
        ca_runs = tmp_path / "ca_runs"
        ca_a = _run_chemistry_agents_suite(ca_runs, "ca_seed0_a", seed=0)
        ca_b = _run_chemistry_agents_suite(ca_runs, "ca_seed0_b", seed=0)

        ca_checks = evaluate_run_dir(Path(ca_a["run_dir"])) + check_determinism([Path(ca_a["run_dir"]), Path(ca_b["run_dir"])])
        ca_tax = aggregate_taxonomy(ca_checks, n_runs=1)

        report: Dict[str, Any] = {
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "suite": "build_vs_buy_v1",
            "n_test_cases": len(TEST_CASES),
            "chemistry_agents": {
                "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                "offline_agent_init_ok": True,
                "run_totals": ca_a["manifest_totals"],
                "cases": ca_a["cases"],
                "harness_checks": [c.to_dict() for c in ca_checks],
                "taxonomy": ca_tax,
            },
        }

        if args.chemcrow_python is not None and args.chemcrow_python.exists():
            cc_runs = tmp_path / "cc_runs"
            cc_a = _run_chemcrow_suite(args.chemcrow_python, cc_runs, "cc_seed0_a", seed=0)
            cc_b = _run_chemcrow_suite(args.chemcrow_python, cc_runs, "cc_seed0_b", seed=0)
            cc_checks = evaluate_run_dir(Path(cc_a["run_dir"])) + check_determinism([Path(cc_a["run_dir"]), Path(cc_b["run_dir"])])
            cc_tax = aggregate_taxonomy(cc_checks, n_runs=1)
            report["chemcrow"] = {
                "version": cc_a["version"],
                "import_ok_after_fixes": cc_a["import_ok"],
                "init_offline_ok": cc_a["init_offline_ok"],
                "init_offline_error": cc_a["init_offline_error"],
                "setup_burden": {
                    "requires_python": ">=3.9,<3.12 (incompatible with Python 3.12)",
                    "undeclared_missing_deps": ["paperscraper", "setuptools<81 (pkg_resources)"],
                    "legacy_pins": ["openai==0.27.8", "langchain<=0.0.275", "langchain-core==0.0.1"],
                    "resolved_packages_working_venv": 187,
                    "venv_disk_footprint": "1.1 GB",
                },
                "run_totals": cc_a["manifest_totals"],
                "cases": cc_a["cases"],
                "harness_checks": [c.to_dict() for c in cc_checks],
                "taxonomy": cc_tax,
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote build-vs-buy comparison to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
