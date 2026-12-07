"""Unit tests for Phase 4 SIE triage (mocked SIEClient doubles, labelled fixtures)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sie_sdk.client.errors import InputTooLongError
from sie_sdk.types import Item

from sentinel.sie import SentinelSIE
from sentinel.store import SentinelStore
from sentinel.triage import (
    classify_failure,
    compute_triage_metrics,
    evaluate_triage_split,
    extract_failure_signals,
)


class _MockTriageSIEClient:
    """Mock SIEClient returning deterministic extract & decide replies for unit tests."""

    def __init__(self, mode: str = "normal") -> None:
        self.mode = mode

    def extract(self, model: str, items: Item | list[Item], **kwargs: Any) -> Any:
        _ = model
        if "output_schema" in kwargs:
            if self.mode == "overflow":
                raise InputTooLongError("too long", model="fastino/GLiNER2.5-Decide")
            if self.mode == "low_conf":
                probs = {"real": 0.40, "flaky": 0.35, "infra": 0.25}
            elif self.mode == "narrow_margin":
                probs = {"real": 0.50, "flaky": 0.45, "infra": 0.05}
            else:
                text = str(items.get("text", "")) if isinstance(items, dict) else ""
                if "Could not resolve" in text or "503" in text:
                    probs = {"infra": 0.85, "flaky": 0.10, "real": 0.05}
                elif "linkcheck" in text or "Dependabot" in text:
                    probs = {"flaky": 0.78, "real": 0.14, "infra": 0.08}
                else:
                    probs = {"real": 0.82, "flaky": 0.12, "infra": 0.06}
            return {
                "data": {"failure_kind": {"probabilities": probs}},
                "request": {"served_by": "local"},
            }
        item_list = items if isinstance(items, list) else [items]
        return [
            {
                "entities": [
                    {"label": "test name", "text": "test_parse_dates", "score": 0.91},
                    {"label": "exception type", "text": "AssertionError", "score": 0.88},
                ],
                "request": {"served_by": "local"},
            }
            for _ in item_list
        ]

    def encode(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        return []

    def score(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
        return {}

    def generate(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
        return {}

    def chat_completions(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
        return {}

    def list_models(self) -> list[dict[str, Any]]:
        return []

    def close(self) -> None:
        return None


def test_extract_failure_signals_combines_pytest_and_sie(tmp_path: Path) -> None:
    store = SentinelStore(tmp_path / "s.sqlite")
    store.init_schema()
    sie = SentinelSIE(store=store, client_factory=lambda: _MockTriageSIEClient())

    log = (
        "Workflow: test\n"
        "Job: build (ubuntu-py312) (conclusion=failure)\n"
        "FAILED testing/test_assertion.py::test_summary_width - AssertionError: width mismatch\n"
        "E       AssertionError: width mismatch\n"
        "/home/runner/work/pytest/pytest/testing/test_assertion.py:102:\n"
    )
    ext = extract_failure_signals(log, sie=sie)
    assert ext.test_name == "test_summary_width"
    assert ext.exception_type == "AssertionError"
    assert "testing/test_assertion.py" in ext.file_paths
    assert "test_summary_width" in ext.summary_for_classifier
    assert store.count_rows("sie_calls") == 1


def test_classify_failure_thresholds_and_overflow_escalation(tmp_path: Path) -> None:
    store = SentinelStore(tmp_path / "s.sqlite")
    store.init_schema()

    sie_low = SentinelSIE(store=store, client_factory=lambda: _MockTriageSIEClient("low_conf"))
    d_low = classify_failure("AssertionError in test_x.py", sie=sie_low)
    assert d_low.predicted_label == "not_sure"
    assert d_low.escalated is True

    sie_margin = SentinelSIE(
        store=store, client_factory=lambda: _MockTriageSIEClient("narrow_margin")
    )
    d_margin = classify_failure("AssertionError in test_x.py", sie=sie_margin)
    assert d_margin.predicted_label == "not_sure"
    assert d_margin.escalated is True

    sie_overflow = SentinelSIE(store=store, client_factory=lambda: _MockTriageSIEClient("overflow"))
    d_ovf = classify_failure("AssertionError in test_x.py", sie=sie_overflow)
    assert d_ovf.predicted_label == "not_sure"
    assert d_ovf.escalated is True
    assert d_ovf.escalation_reason is not None


def test_evaluate_triage_split_and_metrics(tmp_path: Path) -> None:
    store = SentinelStore(tmp_path / "s.sqlite")
    store.init_schema()
    repo_id = store.register_repo("org/repo", "sha1", loc_count=50000)
    store.record_run(
        repo_id=repo_id,
        github_run_id=1,
        head_sha="s1",
        proxy_label="real",
        split="dev",
        log_excerpt="FAILED testing/test_a.py::test_1 - AssertionError: bad",
    )
    store.record_run(
        repo_id=repo_id,
        github_run_id=2,
        head_sha="s2",
        proxy_label="flaky",
        split="dev",
        log_excerpt="Job: doc-check-links failed linkcheck",
    )
    store.record_run(
        repo_id=repo_id,
        github_run_id=3,
        head_sha="s3",
        proxy_label="infra",
        split="dev",
        log_excerpt="Could not resolve host: pypi.org",
    )
    store.record_run(
        repo_id=repo_id,
        github_run_id=4,
        head_sha="s4",
        proxy_label="unknown",
        split="dev",
        log_excerpt="exit code 1",
    )

    sie = SentinelSIE(store=store, client_factory=lambda: _MockTriageSIEClient("normal"))
    metrics, details = evaluate_triage_split(store=store, sie=sie, split="dev", persist=True)
    assert metrics.total_runs == 4
    assert metrics.evaluated_runs == 3
    assert metrics.unknown_label_runs == 1
    assert metrics.correct == 3
    assert metrics.accuracy == 1.0
    assert metrics.macro_f1 == 1.0
    assert len(details) == 4
    assert store.count_rows("triage_results") == 4


def test_compute_triage_metrics_counts_not_sure_as_non_correct() -> None:
    m = compute_triage_metrics(
        [("real", "real"), ("real", "not_sure"), ("flaky", "flaky")],
        split="dev",
    )
    assert m.correct == 2
    assert m.evaluated_runs == 3
    assert m.escalated == 1
