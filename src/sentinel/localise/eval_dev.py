"""Dev-only localisation evaluation (recall@5 against real fix commit files)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from sentinel.localise.retriever import LocalisedFile, localise_failure
from sentinel.sie import SentinelSIE
from sentinel.store import SentinelStore
from sentinel.triage import extract_failure_signals


@dataclass(frozen=True)
class LocaliseRunOutcome:
    """Per-run localisation result vs proxy fix_files."""

    github_run_id: int
    hit_at_5: bool
    reciprocal_rank: float
    predicted_files: list[str]
    fix_files: list[str]
    has_code_fix_file: bool


@dataclass(frozen=True)
class LocaliseEvalMetrics:
    """Aggregated localisation recall@5 on a dataset split."""

    split: str
    evaluated_runs: int
    hits_at_5: int
    recall_at_5: float
    mrr: float
    code_only_runs: int
    code_only_hits_at_5: int
    code_only_recall_at_5: float


def build_localise_query(log_excerpt: str) -> str:
    """Build a concise retrieval query from a CI failure excerpt without calling SIE."""
    extracted = extract_failure_signals(log_excerpt, sie=None, summary_max_words=160)
    return extracted.summary_for_classifier or log_excerpt[-1200:]


def _path_matches(pred_path: str, fix_path: str) -> bool:
    p = pred_path.lstrip("./").replace("\\", "/")
    f = fix_path.lstrip("./").replace("\\", "/")
    return p == f or p.endswith(f"/{f}") or f.endswith(f"/{p}")


def evaluate_localisation_split(
    *,
    repo_id: int,
    store: SentinelStore,
    sie: SentinelSIE,
    split: str = "dev",
    top_k: int = 5,
    alpha_dense: float = 0.7,
    use_rerank: bool = True,
) -> tuple[LocaliseEvalMetrics, list[LocaliseRunOutcome]]:
    """Evaluate recall@5 on ``proxy_label='real'`` runs in ``split``."""
    runs = [
        r
        for r in store.list_runs(split=split)
        if str(r.get("proxy_label") or "") == "real" and r.get("fix_files_json")
    ]
    outcomes: list[LocaliseRunOutcome] = []
    for row in runs:
        gh_id = int(str(row["github_run_id"]))
        fix_files = [str(f) for f in json.loads(str(row["fix_files_json"]))]
        if not fix_files:
            continue
        query = build_localise_query(str(row.get("log_excerpt") or ""))
        ranked: list[LocalisedFile] = localise_failure(
            query,
            repo_id=repo_id,
            store=store,
            sie=sie,
            top_k=top_k,
            alpha_dense=alpha_dense,
            use_rerank=use_rerank,
        )
        pred_paths = [item.file_path for item in ranked]
        rr = 0.0
        for rank_idx, p_path in enumerate(pred_paths, start=1):
            if any(_path_matches(p_path, f_path) for f_path in fix_files):
                rr = 1.0 / rank_idx
                break
        has_code = any(
            f.endswith((".py", ".pyi", ".toml", ".ini", ".cfg", ".yml", ".yaml")) for f in fix_files
        )
        outcomes.append(
            LocaliseRunOutcome(
                github_run_id=gh_id,
                hit_at_5=rr > 0.0,
                reciprocal_rank=round(rr, 4),
                predicted_files=pred_paths,
                fix_files=fix_files,
                has_code_fix_file=has_code,
            )
        )

    evaluated = len(outcomes)
    hits = sum(1 for o in outcomes if o.hit_at_5)
    recall = round(hits / evaluated, 4) if evaluated else 0.0
    mrr = round(sum(o.reciprocal_rank for o in outcomes) / evaluated, 4) if evaluated else 0.0

    code_runs = [o for o in outcomes if o.has_code_fix_file]
    code_hits = sum(1 for o in code_runs if o.hit_at_5)
    code_recall = round(code_hits / len(code_runs), 4) if code_runs else 0.0

    return (
        LocaliseEvalMetrics(
            split=split,
            evaluated_runs=evaluated,
            hits_at_5=hits,
            recall_at_5=recall,
            mrr=mrr,
            code_only_runs=len(code_runs),
            code_only_hits_at_5=code_hits,
            code_only_recall_at_5=code_recall,
        ),
        outcomes,
    )
