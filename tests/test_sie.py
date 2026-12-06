"""Unit tests for the central SIE wrapper, config loader, and doctor (SIEClient mocked)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sie_sdk.client.errors import ProvisioningError, RequestError
from sie_sdk.types import Item

from sentinel.net import NetworkPolicyError
from sentinel.sie import SentinelSIE, SIEUnavailableError, load_models_config, run_doctor
from sentinel.store import SentinelStore


class _MockSIEClient:
    """Mock ``SIEClient`` double for unit tests only."""

    def __init__(self, *, fail_once_provisioning: bool = False) -> None:
        self.closed = False
        self._fail_once = fail_once_provisioning
        self.calls: list[tuple[str, str]] = []

    def list_models(self) -> list[dict[str, Any]]:
        self.calls.append(("list_models", "catalog"))
        return [
            {"name": "BAAI/bge-m3"},
            {"name": "Qwen/Qwen3-Reranker-4B"},
            {"name": "urchade/gliner_multi-v2.1"},
            {"name": "fastino/GLiNER2.5-Decide"},
            {"name": "Qwen/Qwen3Guard-Gen-4B"},
        ]

    def encode(self, model: str, items: Item | list[Item], **_kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(("encode", model))
        if self._fail_once:
            self._fail_once = False
            raise ProvisioningError("cold start", retry_after=2.0)
        item_list = items if isinstance(items, list) else [items]
        return [
            {
                "dense": [0.1, 0.2, 0.3],
                "request": {
                    "served_by": "local",
                    "upstream": "dedicated",
                    "fallback_reason": None,
                },
            }
            for _ in item_list
        ]

    def score(self, model: str, query: Item, items: list[Item], **kwargs: Any) -> dict[str, Any]:
        _ = (query, kwargs)
        self.calls.append(("score", model))
        return {
            "scores": [{"rank": i, "score": 1.0 - i * 0.1} for i in range(len(items))],
            "request": {"served_by": "local", "upstream": "dedicated", "fallback_reason": None},
        }

    def extract(self, model: str, items: Item | list[Item], **kwargs: Any) -> Any:
        self.calls.append(("extract", model))
        if "output_schema" in kwargs:
            return {
                "data": {
                    "failure_kind": {"probabilities": {"real": 0.85, "flaky": 0.10, "infra": 0.05}}
                },
                "request": {
                    "served_by": "remote",
                    "upstream": "sie-relay",
                    "fallback_reason": "provisioning",
                },
            }
        item_list = items if isinstance(items, list) else [items]
        return [
            {
                "entities": [{"label": "file path", "text": "tests/test_cli.py", "score": 0.9}],
                "request": {"served_by": "local", "upstream": "dedicated", "fallback_reason": None},
            }
            for _ in item_list
        ]

    def generate(self, model: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
        _ = (prompt, kwargs)
        self.calls.append(("generate", model))
        return {
            "text": "Tests fail due to assertion mismatch.",
            "request": {
                "served_by": "remote",
                "upstream": "sie-relay",
                "fallback_reason": "provisioning",
            },
        }

    def chat_completions(
        self, model: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> dict[str, Any]:
        _ = (messages, kwargs)
        self.calls.append(("chat_completions", model))
        return {
            "choices": [{"message": {"content": "Safety: Safe\nCategories: None"}}],
            "request": {"served_by": "local", "upstream": "dedicated", "fallback_reason": None},
        }

    def close(self) -> None:
        self.closed = True


def test_models_config_loads_yaml() -> None:
    cfg = load_models_config(Path("config/models.yaml"))
    assert cfg.get_model("decide") == "fastino/GLiNER2.5-Decide"
    assert cfg.get_model("guard") == "Qwen/Qwen3Guard-Gen-4B"
    assert cfg.get_quickstart_model("encode") == "BAAI/bge-m3"
    assert cfg.get_quickstart_model("score") == "Qwen/Qwen3-Reranker-4B"
    assert cfg.get_quickstart_model("generate") == "Qwen/Qwen3.5-4B"


def test_sie_wrapper_constructs_allowlisted_httpx_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIE_API_KEY", "dummy-test-key-not-real")
    monkeypatch.delenv("SIE_BASE_URL", raising=False)
    sie = SentinelSIE(store=SentinelStore(tmp_path / "s.sqlite"), env_path=tmp_path / "missing.env")
    try:
        assert sie._http_client is not None
        assert str(sie._http_client.base_url) == "https://api.superlinked.com"
    finally:
        sie.close()


def test_sie_wrapper_forbids_local_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIE_API_KEY", "dummy-test-key-not-real")
    monkeypatch.setenv("SIE_BASE_URL", "http://localhost:8080")
    with pytest.raises(NetworkPolicyError):
        SentinelSIE(store=SentinelStore(tmp_path / "s.sqlite"), env_path=tmp_path / "missing.env")


def test_sie_wrapper_records_ledger_and_retries_provisioning(tmp_path: Path) -> None:
    db_path = tmp_path / "sentinel.sqlite"
    store = SentinelStore(db_path)
    store.init_schema()

    sleeps: list[float] = []
    mock_client = _MockSIEClient(fail_once_provisioning=True)
    sie = SentinelSIE(
        store=store,
        sleep_fn=sleeps.append,
        client_factory=lambda: mock_client,
    )
    try:
        vecs = sie.embed(["a", "b"], stage="localise")
        assert len(vecs) == 2
        assert sleeps == [2.0]

        scores = sie.rerank("q", ["c1", "c2"], stage="localise")
        assert scores[0]["rank"] == 0

        entities = sie.extract("FAILED test_a.py", ["file path"], stage="triage")
        assert entities[0]["entities"][0]["text"] == "tests/test_cli.py"

        decision = sie.decide(
            "AssertionError",
            {"failure_kind": {"type": "choice", "instructions": "c", "criteria": {"real": "r"}}},
            stage="triage",
        )
        assert decision["data"]["failure_kind"]["probabilities"]["real"] == 0.85

        verdict = sie.guard("pytest tests/", stage="gatekeeper")
        assert verdict.verdict == "Safe"
        assert verdict.categories == []
    finally:
        sie.close()

    assert mock_client.closed is True
    ledger = store.get_sie_usage_ledger()
    assert len(ledger) == 5
    # Encode had 1 failed ProvisioningError + 1 succeeded call -> 2 calls recorded.
    encode_row = next(r for r in ledger if r["task"] == "encode")
    assert encode_row["calls"] == 2


def test_sie_wrapper_fails_loudly_on_404(tmp_path: Path) -> None:
    class _FailingClient(_MockSIEClient):
        def encode(
            self, model: str, items: Item | list[Item], **_kwargs: Any
        ) -> list[dict[str, Any]]:
            raise RequestError("Model not found", code="MODEL_NOT_FOUND", status_code=404)

    store = SentinelStore(tmp_path / "s.sqlite")
    store.init_schema()
    sie = SentinelSIE(store=store, client_factory=lambda: _FailingClient())
    with pytest.raises(SIEUnavailableError) as exc_info:
        sie.embed(["hello"], stage="doctor")
    assert exc_info.value.status_code == 404
    assert store.count_rows("sie_calls") == 1


def test_run_doctor_writes_models_json_with_mock_sie(tmp_path: Path) -> None:
    out_json = tmp_path / "models.json"
    db_path = tmp_path / "doc.sqlite"
    report = run_doctor(
        db_path=db_path,
        models_out_path=out_json,
        sie_factory=lambda s: SentinelSIE(store=s, client_factory=lambda: _MockSIEClient()),
    )
    assert out_json.exists()
    assert report["catalog_count"] == 5
    assert all(c["success"] for c in report["checks"])
    assert len(report["usage_ledger"]) >= 6
