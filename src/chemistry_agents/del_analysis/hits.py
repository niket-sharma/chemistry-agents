"""Off-DNA resynthesis candidate selection: route-backed synthesizability + chemstore diversity."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..chemstore.fpstore import smiles_to_packed_fp
from ..chemstore.tanimoto import batch_tanimoto
from ..design.base import DesignConstraints
from ..design.feasibility import compute_sa_score
from ..design.filters import check_pains, check_property_window, check_reos
from .ml import ScoredBarcode
from .synthon import DELLibrary


@dataclass(frozen=True)
class OffDNAHit:
    """Selected off-DNA resynthesis candidate with verified route, score, and diversity metrics."""

    barcode: Tuple[int, ...]
    synthon_ids: Tuple[str, ...]
    smiles: str
    predicted_score: float
    synthesizability_kind: str
    route_verified: bool
    sa_score: float
    max_tanimoto_to_selected: float
    route: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_off_dna_hits(
    library: DELLibrary,
    candidates: Sequence[ScoredBarcode],
    *,
    n_hits: int = 20,
    max_tanimoto: float = 0.70,
    constraints: Optional[DesignConstraints] = None,
) -> List[OffDNAHit]:
    """Lazily enumerate top scored DEL barcodes, filter for off-DNA feasibility, and diversify via chemstore."""
    cons = constraints or DesignConstraints(
        mw_range=(150.0, 650.0),
        logp_range=(-2.0, 6.0),
        tpsa_range=(0.0, 160.0),
        hbd_max=6,
        hba_max=12,
        rotbonds_max=12,
        exclude_pains=True,
        exclude_reos=True,
    )

    selected: List[OffDNAHit] = []
    selected_fps: List[np.ndarray] = []
    seen_smiles = set()

    for cand in candidates:
        if len(selected) >= n_hits:
            break
        prod = library.enumerate_one(cand.barcode)
        if prod is None or prod.smiles in seen_smiles:
            continue

        # Structural alert & property-window checks (Phase 2 filters)
        if cons.exclude_pains and check_pains(prod.smiles):
            continue
        if cons.exclude_reos and check_reos(prod.smiles):
            continue
        if check_property_window(prod.smiles, cons):
            continue

        # Verify route re-enumeration deterministically & compute SA score
        re_enum = library.enumerate_one(prod.barcode)
        route_ok = re_enum is not None and re_enum.smiles == prod.smiles
        if not route_ok:
            continue
        sa = compute_sa_score(prod.smiles)
        fp = smiles_to_packed_fp(prod.smiles)
        if fp is None or sa is None:
            continue

        # Diversity selection via chemstore packed fingerprints
        max_sim = 0.0
        if selected_fps:
            db = np.vstack(selected_fps)
            sims = batch_tanimoto(fp, db, backend="auto")
            max_sim = float(np.max(sims)) if len(sims) else 0.0
            if max_sim > max_tanimoto:
                continue

        seen_smiles.add(prod.smiles)
        selected_fps.append(fp)
        selected.append(
            OffDNAHit(
                barcode=prod.barcode,
                synthon_ids=prod.synthon_ids,
                smiles=prod.smiles,
                predicted_score=cand.predicted_score,
                synthesizability_kind="route_backed",
                route_verified=route_ok,
                sa_score=round(float(sa), 3),
                max_tanimoto_to_selected=round(max_sim, 4),
                route=prod.route.to_dict(),
            )
        )

    return selected
