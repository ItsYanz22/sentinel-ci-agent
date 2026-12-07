"""Batched SIE ``BAAI/bge-m3`` dense + sparse repository indexing into SQLite."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from sentinel.localise.chunker import CodeChunk, chunk_repository
from sentinel.sie import SentinelSIE
from sentinel.store import SentinelStore


@dataclass(frozen=True)
class IndexSummary:
    """Stats returned after indexing a repository."""

    repo_id: int
    total_chunks: int
    embedded_chunks: int
    skipped_cached: int
    batches: int


def index_repository(
    *,
    repo_dir: Path,
    owner_repo: str,
    pinned_sha: str,
    store: SentinelStore,
    sie: SentinelSIE,
    batch_size: int = 32,
    loc_count: int | None = None,
) -> IndexSummary:
    """Chunk ``repo_dir``, batch-embed uncached chunks via SIE, and store in SQLite."""
    store.init_schema()
    repo_id = store.register_repo(owner_repo, pinned_sha, loc_count=loc_count)
    chunks = chunk_repository(repo_dir)
    existing_hashes = store.get_chunk_hashes(repo_id)

    pending: list[CodeChunk] = [
        c
        for c in chunks
        if existing_hashes.get((c.file_path, c.start_line, c.end_line)) != c.content_sha256
    ]
    skipped = len(chunks) - len(pending)

    batches = 0
    embedded_count = 0
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset : offset + batch_size]
        texts = [c.text for c in batch]
        results = sie.embed(
            texts,
            stage="localise",
            output_types=["dense", "sparse"],
            is_query=False,
        )
        batches += 1
        rows_to_upsert: list[tuple[str, int, int, str, str, str, str]] = []
        for chunk, vec in zip(batch, results, strict=True):
            dense = [round(float(x), 6) for x in (vec.get("dense") or [])]
            sparse_raw = vec.get("sparse") or {}
            sparse = {
                "indices": [int(i) for i in (sparse_raw.get("indices") or [])],
                "values": [round(float(v), 5) for v in (sparse_raw.get("values") or [])],
            }
            rows_to_upsert.append(
                (
                    chunk.file_path,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.content_sha256,
                    chunk.text,
                    json.dumps(dense, separators=(",", ":")),
                    json.dumps(sparse, separators=(",", ":")),
                )
            )
        embedded_count += store.upsert_code_chunks(repo_id=repo_id, rows=rows_to_upsert)

    return IndexSummary(
        repo_id=repo_id,
        total_chunks=len(chunks),
        embedded_chunks=embedded_count,
        skipped_cached=skipped,
        batches=batches,
    )
