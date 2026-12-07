"""Unit tests for Phase 5 chunker, hybrid index, reranker, and recall@5 (mocked SIE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sie_sdk.types import Item

from sentinel.localise import (
    chunk_repository,
    evaluate_localisation_split,
    index_repository,
    localise_failure,
)
from sentinel.sie import SentinelSIE
from sentinel.store import SentinelStore


class _MockLocaliseSIEClient:
    """Mock SIEClient returning deterministic dense+sparse vectors and item_id rerank scores."""

    @staticmethod
    def _vec(text: str) -> tuple[list[float], dict[str, list[Any]]]:
        low = text.lower()
        dense = [
            1.0 if ("parser" in low or "parse" in low) else 0.05,
            1.0 if ("auth" in low or "token" in low) else 0.05,
            1.0 if ("cache" in low or "redis" in low) else 0.05,
        ]
        indices = []
        values = []
        if "parser" in low:
            indices.append(10)
            values.append(0.9)
        if "auth" in low:
            indices.append(20)
            values.append(0.9)
        return dense, {"indices": indices, "values": values}

    def encode(self, model: str, items: Item | list[Item], **kwargs: Any) -> list[dict[str, Any]]:
        _ = (model, kwargs)
        item_list = items if isinstance(items, list) else [items]
        out: list[dict[str, Any]] = []
        for item in item_list:
            txt = str(item.get("text", "")) if isinstance(item, dict) else ""
            dense, sparse = self._vec(txt)
            out.append(
                {
                    "dense": dense,
                    "sparse": sparse,
                    "request": {"served_by": "local"},
                }
            )
        return out

    def score(self, model: str, query: Item, items: list[Item], **kwargs: Any) -> dict[str, Any]:
        _ = (model, kwargs)
        q_txt = str(query.get("text", "")).lower() if isinstance(query, dict) else ""
        scored: list[tuple[str, float]] = []
        for idx, item in enumerate(items):
            item_id = str(item.get("id", idx)) if isinstance(item, dict) else str(idx)
            txt = str(item.get("text", "")).lower() if isinstance(item, dict) else ""
            bonus = 0.95 if ("parser" in q_txt and "parser" in txt) else 0.1
            scored.append((item_id, bonus))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return {
            "scores": [
                {"item_id": iid, "rank": r, "score": sc} for r, (iid, sc) in enumerate(scored)
            ],
            "request": {"served_by": "local"},
        }

    def extract(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        return []

    def generate(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
        return {}

    def chat_completions(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
        return {}

    def list_models(self) -> list[dict[str, Any]]:
        return []

    def close(self) -> None:
        return None


def test_chunker_respects_gitignore_binary_and_size_caps(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "ignored_dir").mkdir()
    (repo / ".gitignore").write_text("ignored_dir/\n*.secret.py\n", encoding="utf-8")
    (repo / "src" / "parser.py").write_text("def parse():\n    return 1\n", encoding="utf-8")
    (repo / "src" / "a.secret.py").write_text("SECRET = 1\n", encoding="utf-8")
    (repo / "ignored_dir" / "skip.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "src" / "binary.py").write_bytes(b"\x00\x01\x02bin")
    (repo / "src" / "huge.py").write_text("x = 1\n" * 60000, encoding="utf-8")

    chunks = chunk_repository(repo, max_file_bytes=10_000)
    paths = {c.file_path for c in chunks}
    assert paths == {"src/parser.py"}


def test_index_rerank_item_id_and_recall_at_5(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "auth.py").write_text("def login_token():\n    return True\n", encoding="utf-8")
    (repo / "src" / "cache.py").write_text("def redis_get():\n    return None\n", encoding="utf-8")
    (repo / "src" / "parser.py").write_text(
        "def parse_expr():\n    raise ValueError('bad syntax')\n", encoding="utf-8"
    )

    store = SentinelStore(tmp_path / "s.sqlite")
    store.init_schema()
    sie = SentinelSIE(store=store, client_factory=lambda: _MockLocaliseSIEClient())

    summary = index_repository(
        repo_dir=repo,
        owner_repo="org/repo",
        pinned_sha="sha1",
        store=store,
        sie=sie,
        batch_size=2,
    )
    assert summary.total_chunks == 3
    assert summary.embedded_chunks == 3
    assert summary.batches == 2

    # Second run must skip all cached chunks without calling SIE embed again.
    summary2 = index_repository(
        repo_dir=repo,
        owner_repo="org/repo",
        pinned_sha="sha1",
        store=store,
        sie=sie,
        batch_size=2,
    )
    assert summary2.embedded_chunks == 0
    assert summary2.skipped_cached == 3

    top = localise_failure(
        "ValueError in parser parse_expr",
        repo_id=summary.repo_id,
        store=store,
        sie=sie,
        top_k=5,
    )
    assert top[0].file_path == "src/parser.py"

    store.record_run(
        repo_id=summary.repo_id,
        github_run_id=501,
        head_sha="sha1",
        proxy_label="real",
        split="dev",
        log_excerpt="FAILED src/parser.py::test_parse_expr - ValueError",
        fix_files=["src/parser.py"],
    )
    metrics, outcomes = evaluate_localisation_split(
        repo_id=summary.repo_id,
        store=store,
        sie=sie,
        split="dev",
        top_k=5,
    )
    assert metrics.evaluated_runs == 1
    assert metrics.hits_at_5 == 1
    assert metrics.recall_at_5 == 1.0
    assert outcomes[0].reciprocal_rank == 1.0
