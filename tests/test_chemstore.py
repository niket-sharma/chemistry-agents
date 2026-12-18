"""Tests for Phase 5 chemical search at scale (chemstore, C/NumPy Tanimoto, substructure, HNSW, ChemStoreTool)."""

from __future__ import annotations

import socket
import warnings
import numpy as np
import pytest

from chemistry_agents.chemstore import (
    C_EXTENSION_AVAILABLE,
    ChemStore,
    ChunkExecutor,
    FP_WORDS,
    HNSWVectorStore,
    PackedFPStore,
    SubstructureIndex,
    batch_tanimoto,
    embed_smiles_random_projection,
    ingest_to_shards,
    measure_recall_at_k,
    standardize_smiles,
    topk,
)
from chemistry_agents.design import BuildingBlockCatalogue, SynthesizableDesigner
from chemistry_agents.loop import DMTAConfig, DMTALoop, ObjectiveSpec
from chemistry_agents.telemetry import TrajectoryRecorder, load_trajectory
from chemistry_agents.tools import ChemStoreTool


class TestStandardization:
    """Standardization determinism, salt stripping, neutralization, and idempotence."""

    def test_salt_stripping_and_neutralization(self):
        # Sodium benzoate -> benzoic acid
        rec = standardize_smiles("O=C([O-])c1ccccc1.[Na+]")
        assert rec is not None
        assert rec.smiles == "O=C(O)c1ccccc1"
        assert len(rec.inchikey) == 27

        # Invalid SMILES returns None
        assert standardize_smiles("NOT_A_SMILES") is None
        assert standardize_smiles("") is None

    def test_standardization_idempotence_over_diverse_molecules(self):
        # Generate >1,000 unique diverse valid molecules via toy reaction catalogue
        cat = BuildingBlockCatalogue.make_toy_catalogue(size=100)
        synth = SynthesizableDesigner(cat)
        mols = [p.smiles for p in synth.enumerate_catalogue(max_products=1200)]
        assert len(mols) >= 1000

        # Also add salted/charged edge cases
        edge_cases = [
            "O=C([O-])c1ccccc1.[Na+]",
            "CC[NH3+].[Cl-]",
            "CC(=O)Oc1ccccc1C(=O)O",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "c1ccc(N2CCNCC2)cc1.Cl",
        ]
        for smi in edge_cases + mols:
            first = standardize_smiles(smi)
            assert first is not None
            second = standardize_smiles(first.smiles)
            assert second is not None
            assert second.smiles == first.smiles
            assert second.inchikey == first.inchikey

    @pytest.mark.slow
    def test_standardization_idempotence_10k_molecules(self):
        from chemistry_agents.design import RDKitTransformDesigner

        cat = BuildingBlockCatalogue.make_toy_catalogue(size=100)
        synth = SynthesizableDesigner(cat)
        mols_set = {p.smiles for p in synth.enumerate_catalogue(max_products=3000)}
        td = RDKitTransformDesigner(apply_filters=False)
        for smi in sorted(mols_set)[:400]:
            for p in td.propose([smi], n=35, seed=0):
                mols_set.add(p.smiles)
                if len(mols_set) >= 10_000:
                    break
            if len(mols_set) >= 10_000:
                break
        mols = sorted(mols_set)[:10_000]
        assert len(mols) == 10_000
        for smi in mols:
            first = standardize_smiles(smi)
            assert first is not None
            second = standardize_smiles(first.smiles)
            assert second is not None
            assert second.smiles == first.smiles
            assert second.inchikey == first.inchikey


class TestTanimotoKernelAndFallback:
    """C extension and NumPy fallback must agree identically over 10^4 random pairs."""

    def test_c_and_numpy_agree_on_10k_random_pairs(self):
        rng = np.random.default_rng(123)
        q = rng.integers(0, 2**64, size=(FP_WORDS,), dtype=np.uint64)
        store = rng.integers(0, 2**64, size=(10_000, FP_WORDS), dtype=np.uint64)

        np_scores = batch_tanimoto(q, store, backend="numpy")
        np_idx, np_topk = topk(q, store, k=50, threshold=0.0, backend="numpy")
        assert len(np_idx) == 50
        assert all(np_topk[i] >= np_topk[i + 1] for i in range(len(np_topk) - 1))

        if C_EXTENSION_AVAILABLE:
            c_scores = batch_tanimoto(q, store, backend="c")
            assert np.allclose(c_scores, np_scores, atol=1e-12, rtol=1e-12)
            c_idx, c_topk = topk(q, store, k=50, threshold=0.0, backend="c")
            assert c_idx == np_idx
            assert np.allclose(c_topk, np_topk, atol=1e-12)

    def test_numpy_fallback_works_when_c_ext_disabled(self, monkeypatch):
        import chemistry_agents.chemstore.tanimoto as tan_mod

        monkeypatch.setattr(tan_mod, "C_EXTENSION_AVAILABLE", False)
        monkeypatch.setattr(tan_mod, "_c_tanimoto", None)
        monkeypatch.setattr(tan_mod, "_FALLBACK_WARNED", False)

        rng = np.random.default_rng(7)
        q = rng.integers(0, 2**64, size=(FP_WORDS,), dtype=np.uint64)
        store = rng.integers(0, 2**64, size=(200, FP_WORDS), dtype=np.uint64)
        store[42] = q  # Exact match

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            idxs, scores = tan_mod.topk(q, store, k=5, backend="auto")

        assert idxs[0] == 42
        assert scores[0] == pytest.approx(1.0)
        assert any("NumPy fallback" in str(w.message) for w in caught)


class TestIngestSubstructureVectorAndUnifiedQuery:
    """End-to-end T0 ingestion, packed memmap store, substructure, HNSW recall, and offline tool."""

    def test_ingest_resumable_and_fpstore_memmap(self, tmp_path):
        smi_file = tmp_path / "mols.smi"
        smiles_in = [
            "CC(=O)Oc1ccccc1C(=O)O\tASPIRIN",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1\tIBUPROFEN",
            "O=C([O-])c1ccccc1.[Na+]\tBENZOATE_NA",
            "BAD_SMILES\tBAD_1",
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C\tCAFFEINE",
            "c1ccc(N2CCNCC2)cc1\tARYLPIP",
        ]
        smi_file.write_text("\n".join(smiles_in) + "\n", encoding="utf-8")

        shards_dir = tmp_path / "shards"
        rep1 = ingest_to_shards(smi_file, shards_dir, chunk_size=3, workers=1, resume=True)
        assert rep1.n_input == 6
        assert rep1.n_valid == 5
        assert rep1.n_invalid == 1

        # Resuming produces identical SHA-256 checksum
        rep2 = ingest_to_shards(smi_file, shards_dir, chunk_size=3, workers=1, resume=True)
        assert rep2.sha256 == rep1.sha256

        fp_dir = tmp_path / "fp_index"
        fp_store = PackedFPStore.build_from_shards(shards_dir, fp_dir)
        assert fp_store.n_rows == 5
        assert isinstance(fp_store.fps, np.memmap)
        fp_store.close()

        # Re-open memmapped store
        reopened = PackedFPStore.open(fp_dir, mmap=True)
        assert reopened.n_rows == 5
        assert reopened.get_metadata(0)["compound_id"] == "ASPIRIN"
        reopened.close()

    def test_substructure_returns_known_matches_and_selectivity(self, tmp_path):
        mols = [
            "CC(=O)Oc1ccccc1C(=O)O",       # carboxylic acid + ester
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # carboxylic acid
            "CS(=O)(=O)NCC",               # sulfonamide
            "c1ccncc1",                    # pyridine
            "c1ccccc1",                    # benzene
            "CCO",                         # ethanol
        ]
        idx = SubstructureIndex.build_from_smiles(mols)
        saved = idx.save(tmp_path / "sub.bin")
        reloaded = SubstructureIndex.load(saved)

        acid_res = reloaded.search("[CX3](=O)[OX2H1]", compute_selectivity=True)
        assert set(acid_res.matches) == {0, 1}
        assert 0.0 < acid_res.prescreen_selectivity <= 1.0

        sulf_res = reloaded.search("[SX4](=O)(=O)[NX3]", compute_selectivity=True)
        assert sulf_res.matches == [2]
        assert sulf_res.prescreen_selectivity <= 0.5

    def test_embedding_hnsw_recall_at_100_on_10k(self, tmp_path):
        # Build 10,000 clustered embeddings (simulating chemical series in 64-d)
        rng = np.random.default_rng(42)
        centers = rng.standard_normal((50, 64), dtype=np.float32)
        assign = rng.integers(0, 50, size=10_000)
        embs = centers[assign] + 0.25 * rng.standard_normal((10_000, 64), dtype=np.float32)

        vec_store = HNSWVectorStore.build(embs, M=32, ef_construction=200, ef_search=200, seed=0)
        saved_dir = vec_store.save(tmp_path / "vec")
        reloaded = HNSWVectorStore.load(saved_dir)

        query_indices = rng.choice(10_000, size=20, replace=False)
        recall = measure_recall_at_k(reloaded, embs, query_indices, k=100)
        assert recall >= 0.95, f"Expected HNSW recall@100 >= 0.95, got {recall:.4f}"

    def test_chemstore_tool_answers_similarity_query_completely_offline(self, tmp_path, monkeypatch):
        mols = [
            "CC(=O)Oc1ccccc1C(=O)O",
            "CC(=O)Oc1cc(F)ccc1C(=O)O",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "c1ccc(N2CCNCC2)cc1",
            "CS(=O)(=O)Nc1ccccc1",
        ]
        embs = embed_smiles_random_projection(mols, dim=32, seed=0)
        store = ChemStore.from_smiles(mols, tmp_path / "idx", embeddings=embs)
        tool = ChemStoreTool(store)

        # Block all network sockets to prove strictly offline execution
        def _forbid_network(*args, **kwargs):
            raise AssertionError("Network access attempted during offline ChemStoreTool query!")

        monkeypatch.setattr(socket, "create_connection", _forbid_network)

        recorder = TrajectoryRecorder(runs_dir=tmp_path / "runs")
        recorder.start_run(run_id="offline_search", seed=0)
        res = tool.search("CC(=O)Oc1ccccc1C(=O)O", mode="similarity", k=3)
        sub_res = tool.search("[SX4](=O)(=O)[NX3]", mode="substructure", k=3)
        known = tool.is_known("CC(=O)Oc1ccccc1C(=O)O")
        manifest = recorder.finish_run()

        assert len(res.hits) >= 2
        assert res.hits[0].score == pytest.approx(1.0)
        assert len(sub_res.hits) == 1
        assert known is True
        assert manifest.totals["n_tool_calls"] == 3.0
        _, steps = load_trajectory(tmp_path / "runs" / "offline_search")
        assert all(s.kind == "search" for s in steps)

    def test_dmta_loop_integrates_chemstore_novelty_and_neighbors(self, tmp_path):
        known_lib = [
            "CC(=O)Oc1cc(F)ccc1C(=O)O",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "O=C(O)c1ccccc1",
        ]
        store = ChemStore.from_smiles(known_lib, tmp_path / "cs_idx", build_substructure=False)
        cfg = DMTAConfig(
            target_id="cs_wired",
            starting_series=["CC(=O)Oc1ccccc1C(=O)O"],
            objectives=[
                ObjectiveSpec("qed", "maximize", 0.3, 0.95),
                ObjectiveSpec("sa_score", "minimize", 1.5, 5.0),
            ],
            max_cycles=1,
            n_proposals_per_cycle=12,
            oracle_budget=100,
            seed=0,
            runs_dir=str(tmp_path / "runs"),
        )
        res = DMTALoop(cfg, chemstore=store).run(run_id="dmta_cs")
        # Known fluorinated aspirin must be filtered out as non-novel
        assert "CC(=O)Oc1cc(F)ccc1C(=O)O" not in res.all_compounds
        _, steps = load_trajectory(res.run_dir)
        analyze_steps = [s for s in steps if s.kind == "analyze"]
        assert "chemstore_neighbors" in analyze_steps[0].outputs

    def test_chunk_executor_single_and_multi_process_consistency(self):
        chunks = [[1, 2, 3], [4, 5, 6]]
        single = ChunkExecutor(workers=1).map_chunks(sum, chunks)
        multi = ChunkExecutor(workers=2).map_chunks(sum, chunks)
        assert single == multi == [6, 15]
