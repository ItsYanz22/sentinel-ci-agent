"""Tests for Phase 9 baseline & ablation evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path

from sentinel.eval_suite import (
    baseline_keyword_triage,
    default_agent_benchmark_cases,
    evaluate_localisation_lexical_baseline,
    evaluate_triage_keyword_baseline,
)
from sentinel.store import SentinelStore


def test_baseline_keyword_triage_variants() -> None:
    assert baseline_keyword_triage("Read timed out after 30s; retry") == "flaky"
    assert baseline_keyword_triage("No space left on device during setup-python") == "infra"
    assert baseline_keyword_triage("FAILED testing/test_a.py::test_x - AssertionError") == "real"
    assert baseline_keyword_triage("exit code 1") == "not_sure"


def test_evaluate_baselines_on_temp_store(tmp_path: Path) -> None:
    db = tmp_path / "eval_unit.sqlite"
    store = SentinelStore(db)
    store.init_schema()
    repo_id = store.register_repo("org/sample", "sha1", loc_count=100)
    store.record_run(
        repo_id=repo_id,
        github_run_id=1,
        head_sha="sha1",
        workflow_name="CI",
        job_name="unit",
        html_url="https://github.com/org/sample/actions/runs/1",
        conclusion="failure",
        proxy_label="real",
        label_source="test",
        split="dev",
        log_excerpt="FAILED src/calc.py::test_add - AssertionError",
        fix_commit_sha="fix1",
        fix_files=["src/calc.py"],
    )
    store.record_run(
        repo_id=repo_id,
        github_run_id=2,
        head_sha="sha1",
        workflow_name="CI",
        job_name="unit",
        html_url="https://github.com/org/sample/actions/runs/2",
        conclusion="failure",
        proxy_label="flaky",
        label_source="test",
        split="dev",
        log_excerpt="Connection timed out during download",
    )
    store.upsert_code_chunks(
        repo_id=repo_id,
        rows=[
            (
                "src/calc.py",
                1,
                5,
                "sha_calc",
                "def add(a, b): return a + b",
                json.dumps([1.0, 0.0]),
                json.dumps({"indices": [1], "values": [1.0]}),
            ),
            (
                "src/other.py",
                1,
                5,
                "sha_other",
                "def mul(a, b): return a * b",
                json.dumps([0.0, 1.0]),
                json.dumps({"indices": [2], "values": [1.0]}),
            ),
        ],
    )

    tri = evaluate_triage_keyword_baseline(store=store, split="dev")
    assert tri.correct == 2
    assert tri.accuracy == 1.0

    loc = evaluate_localisation_lexical_baseline(repo_id=repo_id, store=store, split="dev")
    assert loc.evaluated_runs == 1
    assert loc.hits_at_5 == 1
    assert loc.recall_at_5 == 1.0


def test_default_agent_benchmark_cases_shape() -> None:
    cases = default_agent_benchmark_cases()
    assert len(cases) == 5
    assert sum(1 for c in cases if c.kind == "bug") == 3
    assert sum(1 for c in cases if c.kind != "bug") == 2
