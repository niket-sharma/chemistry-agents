"""Tests for Appendix D DNA-Encoded Library (DEL) analysis module."""

from __future__ import annotations

import numpy as np

from chemistry_agents.del_analysis import (
    AdditiveSynthonModel,
    DELLibrary,
    InteractionSynthonModel,
    SelectionRecord,
    compute_enrichment,
    evaluate_planted_recovery,
    score_virtual_space_lazy,
    select_off_dna_hits,
    simulate_del_selection,
)


class TestDELSynthonLazyEnumeration:
    """Lazy multi-cycle DEL representation spanning >= 10^9 virtual products."""

    def test_billion_virtual_space_never_materialized(self):
        lib = DELLibrary.make_synthetic_3cycle_library(cycle_sizes=(1000, 1000, 1000))
        assert lib.virtual_size == 1_000_000_000

        # On-demand enumeration of individual barcodes yields valid canonical SMILES & complete routes
        for bc in [(0, 0, 0), (13, 4, 7), (999, 999, 999)]:
            prod = lib.enumerate_one(bc)
            assert prod is not None
            assert "*" not in prod.smiles
            assert prod.barcode == bc
            assert prod.route.depth == 2
            assert len(prod.route.reactants) == 3
            assert len(prod.route.building_block_ids) == 3


class TestDELCountsAndDispersion:
    """Load/depth normalization and Negative Binomial dispersion enrichment."""

    def test_enrichment_normalizes_load_and_depth(self):
        records = [
            SelectionRecord(barcode=(0, 0, 0), target_count=200, control_count=10, load_weight=1.0),
            SelectionRecord(barcode=(0, 0, 1), target_count=10, control_count=10, load_weight=1.0),
            SelectionRecord(barcode=(0, 1, 0), target_count=20, control_count=20, load_weight=2.0),
        ]
        res = compute_enrichment(records, target_depth=10_000, control_depth=10_000)
        assert res[0].enrichment_ratio > 10.0
        assert res[0].log2_enrichment > 3.5
        assert res[0].ci_low < res[0].log2_enrichment < res[0].ci_high
        assert res[0].z_score > 3.0
        # Background barcode with equal counts has ~0 log2 enrichment
        assert abs(res[1].log2_enrichment) < 0.1
        # Load-normalized CPM of double-loaded background matches single-loaded background
        assert abs(res[2].control_cpm - res[1].control_cpm) / res[1].control_cpm < 0.1


class TestDELMLRecoveryAndLazyScoring:
    """Planted synthon effect recovery (>= 80%) and >= 10^8 lazy product-space scoring."""

    def test_recovers_at_least_80pct_planted_synthon_effects_across_seeds(self):
        rates = []
        for seed in (0, 1, 2):
            sim = simulate_del_selection(
                cycle_sizes=(40, 40, 40),
                n_observed_barcodes=3500,
                n_planted_main_per_cycle=3,
                n_planted_interactions=4,
                seed=seed,
            )
            enrichments = compute_enrichment(sim.records)
            model = InteractionSynthonModel(sim.cycle_sizes).fit(enrichments)
            rec = evaluate_planted_recovery(model, sim.planted_main_effects)
            rates.append(rec["recovery_rate"])

            # Verify interaction model beats additive baseline on observed fit R^2
            add_only = AdditiveSynthonModel(sim.cycle_sizes).fit(enrichments)
            y = np.asarray([e.log2_enrichment for e in enrichments])
            mse_add = float(np.mean((y - np.asarray([add_only.predict_one(e.barcode) for e in enrichments])) ** 2))
            mse_int = float(np.mean((y - np.asarray([model.predict_one(e.barcode) for e in enrichments])) ** 2))
            assert mse_int < mse_add

        assert float(np.mean(rates)) >= 0.80
        assert min(rates) >= 0.80

    def test_lazy_scoring_over_100m_virtual_products_and_off_dna_selection(self):
        # 500 x 500 x 500 = 1.25e8 (> 10^8) virtual products
        lib = DELLibrary.make_synthetic_3cycle_library(cycle_sizes=(500, 500, 500))
        assert lib.virtual_size == 125_000_000

        sim = simulate_del_selection(
            cycle_sizes=lib.cycle_sizes,
            n_observed_barcodes=3000,
            n_planted_main_per_cycle=3,
            n_planted_interactions=3,
            seed=42,
        )
        enrichments = compute_enrichment(sim.records)
        model = InteractionSynthonModel(lib.cycle_sizes).fit(enrichments)

        report = score_virtual_space_lazy(lib, model, top_k=60)
        assert report.virtual_space_size >= 100_000_000
        assert report.n_candidates_evaluated < 5_000  # Never materialized 1.25e8 space
        assert len(report.top_barcodes) == 60
        assert report.top_barcodes[0].predicted_score >= report.top_barcodes[-1].predicted_score

        hits = select_off_dna_hits(lib, report.top_barcodes, n_hits=10, max_tanimoto=0.75)
        assert len(hits) >= 5
        for h in hits:
            assert h.synthesizability_kind == "route_backed"
            assert h.route_verified is True
            assert h.max_tanimoto_to_selected <= 0.75
            assert "*" not in h.smiles
