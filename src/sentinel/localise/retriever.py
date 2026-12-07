"""Hybrid dense+sparse retrieval and SIE cross-encoder reranking localisation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from sentinel.sie import SentinelSIE
from sentinel.store import SentinelStore


@dataclass(frozen=True)
class LocalisedFile:
    """Ranked candidate file returned by localisation."""

    file_path: str
    rerank_score: float
    hybrid_score: float
    start_line: int
    end_line: int
    snippet: str


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _sparse_dot(q_map: dict[int, float], doc_sparse: dict[str, Any]) -> float:
    indices = doc_sparse.get("indices") or []
    values = doc_sparse.get("values") or []
    score = 0.0
    for idx, val in zip(indices, values, strict=False):
        q_val = q_map.get(int(idx))
        if q_val is not None:
            score += q_val * float(val)
    return score


def localise_failure(
    query_text: str,
    *,
    repo_id: int,
    store: SentinelStore,
    sie: SentinelSIE,
    top_k: int = 5,
    candidate_chunks: int = 24,
    max_chunks_per_file: int = 2,
    alpha_dense: float = 0.7,
    use_rerank: bool = True,
) -> list[LocalisedFile]:
    """Retrieve hybrid dense+sparse chunks and rerank via SIE ``Qwen/Qwen3-Reranker-4B``."""
    stored = store.list_code_chunks(repo_id)
    if not stored:
        raise RuntimeError(f"No indexed code chunks found for repo_id={repo_id}; run index first.")

    q_res = sie.embed(
        [query_text],
        stage="localise",
        output_types=["dense", "sparse"],
        is_query=True,
    )
    q_dense = [float(x) for x in (q_res[0].get("dense") or [])]
    q_sparse_raw = q_res[0].get("sparse") or {}
    q_sparse_map = {
        int(idx): float(val)
        for idx, val in zip(
            q_sparse_raw.get("indices") or [],
            q_sparse_raw.get("values") or [],
            strict=False,
        )
    }

    raw_scored: list[tuple[float, float, dict[str, object]]] = []
    max_sparse = 0.0
    for row in stored:
        dense_vec = json.loads(str(row["dense_json"]))
        sparse_obj = json.loads(str(row["sparse_json"]))
        d_sim = _cosine_similarity(q_dense, dense_vec)
        s_dot = _sparse_dot(q_sparse_map, sparse_obj) if q_sparse_map else 0.0
        max_sparse = max(max_sparse, s_dot)
        raw_scored.append((d_sim, s_dot, row))

    hybrid_ranked: list[tuple[float, dict[str, object]]] = []
    for d_sim, s_dot, row in raw_scored:
        s_norm = (s_dot / max_sparse) if max_sparse > 0.0 else 0.0
        combined = (alpha_dense * d_sim) + ((1.0 - alpha_dense) * s_norm)
        hybrid_ranked.append((combined, row))

    hybrid_ranked.sort(key=lambda item: item[0], reverse=True)

    # Select diverse top candidates across files for cross-encoder reranking.
    per_file_counts: dict[str, int] = {}
    selected: list[tuple[float, dict[str, object]]] = []
    for h_score, row in hybrid_ranked:
        fpath = str(row["file_path"])
        cnt = per_file_counts.get(fpath, 0)
        if cnt >= max_chunks_per_file:
            continue
        per_file_counts[fpath] = cnt + 1
        selected.append((h_score, row))
        if len(selected) >= candidate_chunks:
            break

    if not use_rerank:
        no_rerank_best: dict[str, LocalisedFile] = {}
        for h_score, row in selected:
            fpath = str(row["file_path"])
            cand_obj = LocalisedFile(
                file_path=fpath,
                rerank_score=round(h_score, 6),
                hybrid_score=round(h_score, 6),
                start_line=int(str(row["start_line"])),
                end_line=int(str(row["end_line"])),
                snippet=str(row["text"])[:400],
            )
            prev = no_rerank_best.get(fpath)
            if prev is None or cand_obj.hybrid_score > prev.hybrid_score:
                no_rerank_best[fpath] = cand_obj
        ranked_no_rerank = sorted(
            no_rerank_best.values(), key=lambda f: f.hybrid_score, reverse=True
        )
        return ranked_no_rerank[:top_k]

    cand_texts = [str(row["text"]) for _, row in selected]
    reranked = sie.rerank(query_text, cand_texts, stage="localise")

    # Aggregate best rerank score per distinct file_path.
    best_by_file: dict[str, LocalisedFile] = {}
    for entry in reranked:
        raw_id = entry.get("item_id")
        idx = int(raw_id) if raw_id is not None else int(entry.get("index", entry.get("rank", 0)))
        if idx < 0 or idx >= len(selected):
            continue
        h_score, row = selected[idx]
        r_score = float(entry.get("score", 0.0))
        fpath = str(row["file_path"])
        cand_obj = LocalisedFile(
            file_path=fpath,
            rerank_score=round(r_score, 6),
            hybrid_score=round(h_score, 6),
            start_line=int(str(row["start_line"])),
            end_line=int(str(row["end_line"])),
            snippet=str(row["text"])[:400],
        )
        prev = best_by_file.get(fpath)
        if prev is None or cand_obj.rerank_score > prev.rerank_score:
            best_by_file[fpath] = cand_obj

    ranked_files = sorted(best_by_file.values(), key=lambda f: f.rerank_score, reverse=True)
    return ranked_files[:top_k]
