"""SIE-powered CI failure triage and confidence thresholding."""

from sentinel.triage.classifier import TriageDecision, classify_failure
from sentinel.triage.eval_dev import TriageMetrics, compute_triage_metrics, evaluate_triage_split
from sentinel.triage.extractor import (
    DEFAULT_TRIAGE_RULES_PATH,
    ExtractedFailure,
    extract_failure_signals,
    load_triage_rules,
)

__all__ = [
    "DEFAULT_TRIAGE_RULES_PATH",
    "ExtractedFailure",
    "TriageDecision",
    "TriageMetrics",
    "classify_failure",
    "compute_triage_metrics",
    "evaluate_triage_split",
    "extract_failure_signals",
    "load_triage_rules",
]
