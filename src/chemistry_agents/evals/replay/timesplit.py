"""Strict temporal splitting by first-publication year for retrospective campaign replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd


@dataclass
class TemporalSplitData:
    """Strictly non-overlapping prior (year <= split_year) and future (year > split_year) sets."""

    split_year: int
    active_threshold: float
    prior: pd.DataFrame
    future: pd.DataFrame

    @property
    def prior_actives(self) -> pd.DataFrame:
        return self.prior[self.prior["pchembl_value"] >= self.active_threshold].reset_index(drop=True)

    @property
    def future_actives(self) -> pd.DataFrame:
        return self.future[self.future["pchembl_value"] >= self.active_threshold].reset_index(drop=True)

    def summary(self) -> Dict[str, object]:
        return {
            "split_year": self.split_year,
            "active_threshold_pchembl": self.active_threshold,
            "n_prior": int(len(self.prior)),
            "n_prior_actives": int(len(self.prior_actives)),
            "prior_active_rate": round(len(self.prior_actives) / max(1, len(self.prior)), 4),
            "n_future": int(len(self.future)),
            "n_future_actives": int(len(self.future_actives)),
            "future_active_rate": round(len(self.future_actives) / max(1, len(self.future)), 4),
            "prior_years": [int(self.prior["first_year"].min()), int(self.prior["first_year"].max())]
            if len(self.prior)
            else [],
            "future_years": [int(self.future["first_year"].min()), int(self.future["first_year"].max())]
            if len(self.future)
            else [],
        }


def make_temporal_split(
    df: pd.DataFrame,
    split_year: int,
    *,
    active_threshold: float = 7.0,
) -> TemporalSplitData:
    """Split standardized bioactivity DataFrame strictly at ``first_year <= split_year``."""
    prior = df[df["first_year"] <= int(split_year)].copy().reset_index(drop=True)
    future = df[df["first_year"] > int(split_year)].copy().reset_index(drop=True)

    # Guarantee zero canonical SMILES or InChIKey overlap between prior and future
    prior_smiles = set(prior["smiles"])
    prior_iks = set(prior["inchikey"]) if "inchikey" in prior.columns else set()
    mask = ~future["smiles"].isin(prior_smiles)
    if prior_iks and "inchikey" in future.columns:
        mask &= ~future["inchikey"].isin(prior_iks)
    future = future[mask].reset_index(drop=True)

    return TemporalSplitData(
        split_year=int(split_year),
        active_threshold=float(active_threshold),
        prior=prior,
        future=future,
    )
