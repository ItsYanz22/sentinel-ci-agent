"""Dev-only triage evaluation and threshold calibration metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sentinel.sie import SentinelSIE
from sentinel.store import SentinelStore
from sentinel.triage.classifier import TriageDecision, classify_failure
from sentinel.triage.extractor import DEFAULT_TRIAGE_RULES_PATH, load_triage_rules


@dataclass(frozen=True)
class TriageMetrics:
    """Measured accuracy, macro-F1, and escalation counts on a dataset split."""

    split: str
    total_runs: int
    evaluated_runs: int
    unknown_label_runs: int
    correct: int
    escalated: int
    accuracy: float
    macro_f1: float
    classes_present: list[str]
    per_class_f1: dict[str, float]


def compute_triage_metrics(
    records: Sequence[tuple[str, str]],
    *,
    split: str = "dev",
) -> TriageMetrics:
    """Compute accuracy and macro-F1 from ``(gold_proxy_label, predicted_label)`` pairs.

    Runs whose proxy label is ``'unknown'`` are excluded from accuracy/F1 and reported
    separately in ``unknown_label_runs``. ``'not_sure'`` predictions count as escalated
    and non-correct when scored against known ground truth.
    """
    total = len(records)
    unknown_cnt = sum(1 for gold, _ in records if gold not in {"real", "flaky", "infra"})
    scored = [(gold, pred) for gold, pred in records if gold in {"real", "flaky", "infra"}]
    escalated_cnt = sum(1 for _, pred in records if pred == "not_sure")
    correct_cnt = sum(1 for gold, pred in scored if gold == pred)

    evaluated = len(scored)
    accuracy = round(correct_cnt / evaluated, 4) if evaluated else 0.0

    classes_present = sorted({gold for gold, _ in scored})
    per_class_f1: dict[str, float] = {}
    for cls in classes_present:
        tp = sum(1 for gold, pred in scored if gold == cls and pred == cls)
        fp = sum(1 for gold, pred in scored if gold != cls and pred == cls)
        fn = sum(1 for gold, pred in scored if gold == cls and pred != cls)
        denom = (2 * tp) + fp + fn
        per_class_f1[cls] = round((2 * tp) / denom, 4) if denom > 0 else 0.0

    macro_f1 = (
        round(sum(per_class_f1.values()) / len(classes_present), 4) if classes_present else 0.0
    )
    return TriageMetrics(
        split=split,
        total_runs=total,
        evaluated_runs=evaluated,
        unknown_label_runs=unknown_cnt,
        correct=correct_cnt,
        escalated=escalated_cnt,
        accuracy=accuracy,
        macro_f1=macro_f1,
        classes_present=classes_present,
        per_class_f1=per_class_f1,
    )


def evaluate_triage_split(
    *,
    store: SentinelStore,
    sie: SentinelSIE,
    split: str = "dev",
    rules_path: object = DEFAULT_TRIAGE_RULES_PATH,
    persist: bool = True,
    use_extract: bool = True,
) -> tuple[TriageMetrics, list[tuple[int, str, TriageDecision]]]:
    """Run triage on ``split`` rows in SQLite and return metrics + per-run decisions."""
    from pathlib import Path

    rules = load_triage_rules(Path(str(rules_path)))
    rows = store.list_runs(split=split)
    pairs: list[tuple[str, str]] = []
    details: list[tuple[int, str, TriageDecision]] = []

    for row in rows:
        run_db_id = int(str(row["id"]))
        gh_run_id = int(str(row["github_run_id"]))
        gold = str(row.get("proxy_label") or "unknown")
        excerpt = str(row.get("log_excerpt") or "")
        decision = classify_failure(excerpt, sie=sie, rules=rules, use_extract=use_extract)
        pairs.append((gold, decision.predicted_label))
        details.append((gh_run_id, gold, decision))
        if persist:
            store.record_triage_result(
                run_id=run_db_id,
                predicted_label=decision.predicted_label,
                confidence=decision.confidence,
                probabilities=decision.probabilities,
                extracted=decision.extracted.to_dict(),
                escalated=decision.escalated,
            )

    return compute_triage_metrics(pairs, split=split), details
