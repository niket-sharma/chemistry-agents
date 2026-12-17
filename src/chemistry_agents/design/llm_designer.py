"""Constrained LLM analog designer with explicit invalid-generation accounting."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set, Tuple

from ..llm.client import LLMClient
from ..telemetry.chem import canonical
from ..telemetry.recorder import TrajectoryRecorder
from .base import DesignBatchStats, DesignConstraints, Designer, Proposal
from .filters import filter_proposals

_SYSTEM_PROMPT = (
    "You are a medicinal chemist proposing valid small-molecule analogs. "
    "Return ONLY valid JSON of the form: "
    '{"proposals": [{"smiles": "<SMILES>", "parent": "<PARENT_SMILES>", '
    '"transform": "<short_name>", "rationale": "<one sentence>"}]}. '
    "Every proposed SMILES must parse cleanly and differ from its parent."
)


class LLMDesigner(Designer):
    """LLM-backed analog designer that strictly validates and logs rejected SMILES."""

    name = "llm_designer"

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        temperature: float = 0.0,
        apply_filters: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.temperature = float(temperature)
        self.apply_filters = apply_filters

    def _build_user_prompt(
        self,
        parents: List[str],
        n: int,
        constraints: Optional[DesignConstraints],
    ) -> str:
        payload: Dict[str, Any] = {
            "parents": parents,
            "n_proposals": n,
        }
        if constraints is not None:
            payload["constraints"] = {
                "mw_range": list(constraints.mw_range),
                "logp_range": list(constraints.logp_range),
                "tpsa_range": list(constraints.tpsa_range),
                "hbd_max": constraints.hbd_max,
                "hba_max": constraints.hba_max,
                "rotbonds_max": constraints.rotbonds_max,
                "strategy_tags": constraints.strategy_tags or [],
            }
        return json.dumps(payload, sort_keys=True)

    def _propose_impl(
        self,
        parents: List[str],
        n: int,
        constraints: Optional[DesignConstraints],
        *,
        seed: int = 0,
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> Tuple[List[Proposal], DesignBatchStats]:
        if not parents or n <= 0:
            return [], DesignBatchStats(self.name, n, 0, 0, 0, 0, 1.0, [])

        user_prompt = self._build_user_prompt(parents, n, constraints)
        response = self.llm_client.generate(
            _SYSTEM_PROMPT,
            user_prompt,
            temperature=self.temperature,
            seed=seed,
            response_format="json",
            recorder=recorder,
        )

        invalid_generations: List[Dict[str, Any]] = []
        valid_proposals: List[Proposal] = []
        parent_set: Set[str] = set(parents)
        default_parent = parents[0]

        parsed = response.parsed_json
        raw_items: List[Any] = []
        if isinstance(parsed, dict) and isinstance(parsed.get("proposals"), list):
            raw_items = parsed["proposals"]
        else:
            invalid_generations.append(
                {
                    "category": "invalid_generation",
                    "reason": "unparseable_json_payload",
                    "raw": response.content[:200],
                }
            )

        n_raw = len(raw_items) if raw_items else (1 if invalid_generations else 0)
        seen_local: Set[str] = set()

        for idx, item in enumerate(raw_items):
            if isinstance(item, str):
                raw_smi = item
                raw_parent = default_parent
                transform_name = "llm_edit"
                rationale = ""
            elif isinstance(item, dict):
                raw_smi = str(item.get("smiles", ""))
                raw_parent = str(item.get("parent", default_parent))
                transform_name = str(item.get("transform", "llm_edit"))
                rationale = str(item.get("rationale", ""))
            else:
                invalid_generations.append(
                    {
                        "category": "invalid_generation",
                        "index": idx,
                        "reason": "malformed_item",
                        "raw": repr(item)[:200],
                    }
                )
                continue

            canon_smi = canonical(raw_smi)
            if canon_smi is None:
                invalid_generations.append(
                    {
                        "category": "invalid_generation",
                        "index": idx,
                        "reason": "invalid_smiles",
                        "raw_smiles": raw_smi,
                    }
                )
                continue

            canon_parent = canonical(raw_parent) or default_parent
            if canon_smi == canon_parent or canon_smi in parent_set:
                invalid_generations.append(
                    {
                        "category": "invalid_generation",
                        "index": idx,
                        "reason": "identical_to_parent",
                        "raw_smiles": raw_smi,
                    }
                )
                continue

            if canon_smi in seen_local:
                continue
            seen_local.add(canon_smi)

            valid_proposals.append(
                Proposal(
                    smiles=canon_smi,
                    parent_smiles=canon_parent,
                    transform_name=transform_name,
                    provenance=f"{self.name}:{response.model}",
                    route=None,
                    metadata={
                        "rationale": rationale,
                        "prompt_sha256": response.prompt_sha256,
                        "response_sha256": response.response_sha256,
                    },
                )
            )

        if self.apply_filters and constraints is not None:
            report = filter_proposals(valid_proposals, constraints)
            kept = report.kept[:n]
        else:
            kept = valid_proposals[:n]

        n_valid = len(valid_proposals)
        n_invalid = len(invalid_generations)
        denom = max(1, n_raw)
        validity_rate = n_valid / denom if n_raw > 0 else 1.0

        stats = DesignBatchStats(
            designer_name=self.name,
            n_requested=n,
            n_raw=n_raw,
            n_valid=n_valid,
            n_invalid=n_invalid,
            n_returned=len(kept),
            validity_rate=validity_rate,
            invalid_generations=invalid_generations,
        )
        return kept, stats
