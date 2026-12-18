"""DNA-Encoded Library (DEL) analysis package (Appendix D).

Named ``del_analysis`` because ``del`` is a reserved Python keyword (see ADR-006).
"""

from .counts import (
    EnrichmentResult,
    SelectionRecord,
    SimulatedDELSelection,
    compute_enrichment,
    estimate_nb_dispersion,
    simulate_del_selection,
)
from .hits import OffDNAHit, select_off_dna_hits
from .ml import (
    AdditiveSynthonModel,
    InteractionSynthonModel,
    ScoredBarcode,
    VirtualSpaceScoreReport,
    evaluate_planted_recovery,
    score_virtual_space_lazy,
)
from .synthon import DELLibrary, DELProduct, Synthon

__all__ = [
    "AdditiveSynthonModel",
    "DELLibrary",
    "DELProduct",
    "EnrichmentResult",
    "InteractionSynthonModel",
    "OffDNAHit",
    "ScoredBarcode",
    "SelectionRecord",
    "SimulatedDELSelection",
    "Synthon",
    "VirtualSpaceScoreReport",
    "compute_enrichment",
    "estimate_nb_dispersion",
    "evaluate_planted_recovery",
    "score_virtual_space_lazy",
    "select_off_dna_hits",
    "simulate_del_selection",
]
