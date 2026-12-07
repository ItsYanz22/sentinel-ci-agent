"""Unit tests for Phase 3 ingestion, redaction, proxy labelling, and split (mocked)."""

from __future__ import annotations

import json
import ssl
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from sentinel.ingest import (
    GitHubAuthError,
    GitHubIngestor,
    assign_dev_heldout_split,
    assign_proxy_label,
    frame_untrusted_log,
    ingest_target_runs,
    redact_log_text,
    redact_patterns,
)
from sentinel.net import AllowListedHttpClient
from sentinel.sie import SentinelSIE
from sentinel.store import SentinelStore


class _FakeResponse:
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self._body = body
        self._headers = headers or {"Content-Type": "application/json"}

    def read(self) -> bytes:
        return self._body

    def getheaders(self) -> list[tuple[str, str]]:
        return list(self._headers.items())


class _FakeGitHubConnection:
    """Mock HTTPS connection serving canned GitHub REST responses for unit tests."""

    def __init__(self, routes: dict[str, tuple[int, Any, dict[str, str] | None]]) -> None:
        self._routes = routes
        self._last_url = ""

    def request(
        self,
        _method: str,
        url: str,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        _ = (body, headers)
        self._last_url = url

    def getresponse(self) -> _FakeResponse:
        status, payload, hdrs = self._routes.get(
            self._last_url, (404, {"message": "not found"}, None)
        )
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        return _FakeResponse(status, raw, hdrs)

    def close(self) -> None:
        return None


class _MockPIISIEClient:
    """Mock SIEClient returning PII entity spans for unit tests."""

    def extract(self, model: str, items: Any, **kwargs: Any) -> list[dict[str, Any]]:
        _ = (model, kwargs)
        item_list = items if isinstance(items, list) else [items]
        return [
            {
                "entities": [{"label": "person", "text": "Alice Maintainer", "score": 0.95}],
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


def test_redact_patterns_and_sie_pii(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_realenvtoken12345678901234567890")
    raw = (
        "Author Alice Maintainer <alice@example.org> failed with "
        "token=mysecretvalue123 and ghp_realenvtoken12345678901234567890"
    )
    store = SentinelStore(tmp_path / "s.sqlite")
    store.init_schema()
    sie = SentinelSIE(store=store, client_factory=lambda: _MockPIISIEClient())

    cleaned, warnings = redact_log_text(raw, sie=sie, use_sie_pii=True)
    assert warnings == []
    assert "alice@example.org" not in cleaned
    assert "mysecretvalue123" not in cleaned
    assert "ghp_realenvtoken" not in cleaned
    assert "Alice Maintainer" not in cleaned
    assert "[REDACTED:PERSON]" in cleaned
    assert store.count_rows("sie_calls") == 1

    framed = frame_untrusted_log(cleaned)
    assert framed.startswith("<<<UNTRUSTED_CI_LOG_DATA>>>")
    assert redact_patterns("Bearer abcdefghijklmnop").startswith("[REDACTED:BEARER]")


def test_proxy_labelling_flaky_infra_real_and_unknown() -> None:
    flaky = assign_proxy_label(
        has_passing_same_sha_rerun=True,
        log_text="AssertionError in test_x.py",
        candidate_fix_commits=[],
    )
    assert flaky.proxy_label == "flaky"

    infra = assign_proxy_label(
        has_passing_same_sha_rerun=False,
        log_text="fatal: unable to access 'https://github.com/x': Could not resolve host",
        candidate_fix_commits=[],
    )
    assert infra.proxy_label == "infra"

    real = assign_proxy_label(
        has_passing_same_sha_rerun=False,
        log_text="FAILED src/pytest/parser.py:42 AssertionError",
        candidate_fix_commits=[("deadbeef1234", ["src/pytest/parser.py", "tests/test_p.py"])],
    )
    assert real.proxy_label == "real"
    assert real.fix_commit_sha == "deadbeef1234"

    unknown = assign_proxy_label(
        has_passing_same_sha_rerun=False,
        log_text="exited with code 1",
        candidate_fix_commits=[],
    )
    assert unknown.proxy_label == "unknown"


def test_deterministic_stratified_split() -> None:
    items = [
        {"id": i, "label": lbl}
        for i, lbl in enumerate(
            ["real", "real", "real", "real", "real", "flaky", "flaky", "infra", "infra", "infra"]
        )
    ]
    s1 = assign_dev_heldout_split(items, key_fn=lambda x: x["id"], label_fn=lambda x: x["label"])
    s2 = assign_dev_heldout_split(items, key_fn=lambda x: x["id"], label_fn=lambda x: x["label"])
    assert s1 == s2
    assert set(s1.values()) == {"dev", "held_out"}


def test_github_ingestor_missing_token_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(GitHubAuthError):
        GitHubIngestor(env_path=tmp_path / "missing.env")


def test_ingest_target_runs_end_to_end_with_mock_github(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-github-ro-token")
    routes: dict[str, tuple[int, Any, dict[str, str] | None]] = {
        "/repos/org/proj": (200, {"default_branch": "main"}, None),
        "/repos/org/proj/commits/main": (200, {"sha": "sha_head"}, None),
        "/repos/org/proj/commits?sha=main&per_page=100&page=1": (
            200,
            [{"sha": "sha_fix"}, {"sha": "sha_fail_real"}, {"sha": "sha_fail_flaky"}],
            None,
        ),
        "/repos/org/proj/commits?sha=main&per_page=100&page=2": (200, [], None),
        "/repos/org/proj/commits/sha_fix": (
            200,
            {"files": [{"filename": "src/mod.py"}]},
            None,
        ),
        "/repos/org/proj/actions/runs?status=completed&per_page=100&page=1": (
            200,
            {
                "workflow_runs": [
                    {
                        "id": 101,
                        "head_sha": "sha_fail_real",
                        "name": "CI",
                        "html_url": "https://github.com/org/proj/actions/runs/101",
                        "conclusion": "failure",
                        "head_commit": {"message": "break mod.py"},
                    },
                    {
                        "id": 102,
                        "head_sha": "sha_fail_flaky",
                        "name": "CI",
                        "html_url": "https://github.com/org/proj/actions/runs/102",
                        "conclusion": "failure",
                        "head_commit": {"message": "flaky test"},
                    },
                ]
            },
            None,
        ),
        "/repos/org/proj/actions/runs?status=completed&per_page=100&page=2": (
            200,
            {"workflow_runs": []},
            None,
        ),
        "/repos/org/proj/actions/runs/101/jobs?per_page=100": (
            200,
            {"jobs": [{"id": 1001, "name": "pytest", "conclusion": "failure", "steps": []}]},
            None,
        ),
        "/repos/org/proj/actions/runs/102/jobs?per_page=100": (
            200,
            {"jobs": [{"id": 1002, "name": "pytest", "conclusion": "failure", "steps": []}]},
            None,
        ),
        "/repos/org/proj/check-runs/1001/annotations": (
            200,
            [{"path": "src/mod.py", "start_line": 10, "message": "AssertionError"}],
            None,
        ),
        "/repos/org/proj/check-runs/1002/annotations": (200, [], None),
        "/repos/org/proj/actions/jobs/1001/logs": (
            302,
            b"",
            {"Location": "https://pipelines.actions.githubusercontent.com/blocked"},
        ),
        "/repos/org/proj/actions/jobs/1002/logs": (200, b"PASSED after rerun", None),
        "/repos/org/proj/actions/runs?head_sha=sha_fail_real&status=completed&per_page=20": (
            200,
            {"workflow_runs": [{"id": 101, "conclusion": "failure"}]},
            None,
        ),
        "/repos/org/proj/actions/runs?head_sha=sha_fail_flaky&status=completed&per_page=20": (
            200,
            {
                "workflow_runs": [
                    {"id": 102, "conclusion": "failure"},
                    {"id": 103, "conclusion": "success"},
                ]
            },
            None,
        ),
    }

    def conn_factory(
        _host: str, _port: int, _timeout: float, _ctx: ssl.SSLContext
    ) -> _FakeGitHubConnection:
        return _FakeGitHubConnection(routes)

    store = SentinelStore(tmp_path / "s.sqlite")
    http = AllowListedHttpClient(connection_factory=conn_factory)
    ingestor = GitHubIngestor(store=store, http_client=http, env_path=tmp_path / "missing.env")
    out_jsonl = tmp_path / "runs.jsonl"

    runs = ingest_target_runs(
        owner_repo="org/proj",
        store=store,
        ingestor=ingestor,
        sie=None,
        use_sie_pii=False,
        limit=10,
        out_jsonl_path=out_jsonl,
        loc_count=55000,
    )

    assert len(runs) == 2
    by_id = {r.github_run_id: r for r in runs}
    assert by_id[101].proxy_label == "real"
    assert by_id[101].fix_commit_sha == "sha_fix"
    assert by_id[102].proxy_label == "flaky"
    assert len(ingestor.blocked_redirect_hosts) == 1
    assert out_jsonl.exists()
    assert store.count_rows("runs") == 2
