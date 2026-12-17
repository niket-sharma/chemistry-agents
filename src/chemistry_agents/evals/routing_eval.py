"""Specialist agent routing evaluation harness (v2 Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..agents.intelligent_chemberta_agent import IntelligentChemBERTaAgent
from .taxonomy import CheckFailure, CheckResult

ROUTING_LABELS = ("solubility", "toxicity", "bioactivity", "general")
DEFAULT_ROUTING_DATASET = Path("data/evals/routing_v1.jsonl")


@dataclass(frozen=True)
class RoutingExample:
    """Single labelled query in a routing evaluation set."""

    example_id: str
    query: str
    expected: str


def load_routing_dataset(path: Path | str = DEFAULT_ROUTING_DATASET) -> Tuple[List[RoutingExample], Dict[str, Any]]:
    """Load labelled routing queries and metadata (including canary string) from JSONL."""
    examples: List[RoutingExample] = []
    meta: Dict[str, Any] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if obj.get("_meta"):
                meta = obj
                continue
            examples.append(
                RoutingExample(
                    example_id=str(obj["id"]),
                    query=str(obj["query"]),
                    expected=str(obj["expected"]),
                )
            )
    return examples, meta


def evaluate_routing(
    dataset_path: Path | str = DEFAULT_ROUTING_DATASET,
    *,
    router_fn: Optional[Callable[[str], Tuple[str, float]]] = None,
) -> Tuple[Dict[str, Any], CheckResult]:
    """Evaluate routing accuracy, per-class F1, and confusion matrix on ``dataset_path``.

    Defaults to ``IntelligentChemBERTaAgent.detect_task_type`` without loading any
    model weights or touching the network.
    """
    examples, meta = load_routing_dataset(dataset_path)
    if router_fn is None:
        agent = IntelligentChemBERTaAgent()
        router_fn = agent.detect_task_type

    labels = list(meta.get("labels", ROUTING_LABELS))
    confusion: Dict[str, Dict[str, int]] = {
        exp: {pred: 0 for pred in labels} for exp in labels
    }
    correct = 0
    misrouted: List[Dict[str, Any]] = []
    failures: List[CheckFailure] = []

    for idx, ex in enumerate(examples):
        predicted, confidence = router_fn(ex.query)
        if predicted not in confusion[ex.expected]:
            confusion[ex.expected][predicted] = 0
        confusion[ex.expected][predicted] += 1

        if predicted == ex.expected:
            correct += 1
        else:
            record = {
                "id": ex.example_id,
                "query": ex.query,
                "expected": ex.expected,
                "predicted": predicted,
                "confidence": round(float(confidence), 4),
            }
            misrouted.append(record)
            failures.append(
                CheckFailure(
                    check_name="routing_eval",
                    category="routing_error",
                    run_id=f"routing:{Path(dataset_path).name}",
                    step_index=idx,
                    message=(
                        f"Query {ex.example_id} misrouted: expected={ex.expected!r}, "
                        f"predicted={predicted!r} (conf={confidence:.2f})"
                    ),
                    excerpt=record,
                )
            )

    n_total = len(examples)
    accuracy = (correct / n_total) if n_total > 0 else 0.0

    per_class: Dict[str, Dict[str, float]] = {}
    for lbl in labels:
        tp = confusion.get(lbl, {}).get(lbl, 0)
        fn = sum(v for k, v in confusion.get(lbl, {}).items() if k != lbl)
        fp = sum(confusion.get(other, {}).get(lbl, 0) for other in labels if other != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": float(tp + fn),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    report = {
        "dataset": str(dataset_path),
        "canary": meta.get("canary"),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "n_queries": n_total,
        "n_correct": correct,
        "n_errors": len(misrouted),
        "accuracy": round(accuracy, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "misrouted_examples": misrouted[:25],
    }
    check = CheckResult(
        check_name="routing_eval",
        run_id=f"routing:{Path(dataset_path).name}",
        passed=(len(failures) == 0),
        failures=failures,
        metrics={"accuracy": report["accuracy"], "n_queries": n_total, "n_errors": len(misrouted)},
    )
    return report, check
