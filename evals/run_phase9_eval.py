"""Run Phase 9 held-out evaluation and ablations, saving JSON results to docs/eval_results.json."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from sentinel.eval_suite import (
    evaluate_gatekeeper_ablation,
    evaluate_localisation_lexical_baseline,
    evaluate_triage_keyword_baseline,
    localise_metrics_dict,
    run_controlled_agent_benchmark,
    triage_metrics_dict,
)
from sentinel.localise import evaluate_localisation_split
from sentinel.sie import SentinelSIE
from sentinel.store import SentinelStore
from sentinel.triage import evaluate_triage_split


def main() -> int:
    db_path = Path("data/sentinel.sqlite")
    out_path = Path("docs/eval_results.json")
    store = SentinelStore(db_path)
    store.init_schema()

    repo_id = store.get_repo_id("pytest-dev/pytest")
    if repo_id is None:
        raise RuntimeError("pytest-dev/pytest not indexed in data/sentinel.sqlite")

    with SentinelSIE(store=store) as sie:
        # 1. Triage evaluation (Dev + Once-evaluated Held-Out + Keyword & No-Extract ablations).
        tri_dev_kw = evaluate_triage_keyword_baseline(store=store, split="dev")
        tri_ho_kw = evaluate_triage_keyword_baseline(store=store, split="held_out")
        tri_ho_no_ext, _ = evaluate_triage_split(
            store=store, sie=sie, split="held_out", persist=False, use_extract=False
        )
        tri_dev_full, _ = evaluate_triage_split(
            store=store, sie=sie, split="dev", persist=False, use_extract=True
        )
        tri_ho_full, _ = evaluate_triage_split(
            store=store, sie=sie, split="held_out", persist=True, use_extract=True
        )

        # 2. Localisation evaluation (Lexical + Dense + Hybrid + Full+Rerank on held_out).
        loc_dev_lex = evaluate_localisation_lexical_baseline(
            repo_id=repo_id, store=store, split="dev"
        )
        loc_ho_lex = evaluate_localisation_lexical_baseline(
            repo_id=repo_id, store=store, split="held_out"
        )
        loc_ho_dense, _ = evaluate_localisation_split(
            repo_id=repo_id,
            store=store,
            sie=sie,
            split="held_out",
            alpha_dense=1.0,
            use_rerank=False,
        )
        loc_ho_hybrid, _ = evaluate_localisation_split(
            repo_id=repo_id,
            store=store,
            sie=sie,
            split="held_out",
            alpha_dense=0.7,
            use_rerank=False,
        )
        loc_dev_full, _ = evaluate_localisation_split(
            repo_id=repo_id,
            store=store,
            sie=sie,
            split="dev",
            alpha_dense=0.7,
            use_rerank=True,
        )
        loc_ho_full, _ = evaluate_localisation_split(
            repo_id=repo_id,
            store=store,
            sie=sie,
            split="held_out",
            alpha_dense=0.7,
            use_rerank=True,
        )

        # 3. Gatekeeper Layer 1 vs Full 3-Layer on eval split.
        gk_ablation = evaluate_gatekeeper_ablation(sie=sie)

        # 4. Controlled 5-case End-to-End Agent benchmark (Baseline single-shot vs Full SENTINEL).
        agent_baseline = run_controlled_agent_benchmark(sie=sie, full_sentinel=False)
        agent_full = run_controlled_agent_benchmark(sie=sie, full_sentinel=True)

        ledger = store.get_sie_usage_ledger()

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "target_repo": "pytest-dev/pytest",
        "pinned_sha": "26a3e489cd504a7302540d0fd929fa91c54b0b20",
        "triage": {
            "dev_keyword_baseline": triage_metrics_dict(tri_dev_kw),
            "dev_full_sentinel": triage_metrics_dict(tri_dev_full),
            "held_out_keyword_baseline": triage_metrics_dict(tri_ho_kw),
            "held_out_decide_no_extract": triage_metrics_dict(tri_ho_no_ext),
            "held_out_full_sentinel": triage_metrics_dict(tri_ho_full),
        },
        "localisation": {
            "dev_lexical_baseline": localise_metrics_dict(loc_dev_lex),
            "dev_full_sentinel": localise_metrics_dict(loc_dev_full),
            "held_out_lexical_baseline": localise_metrics_dict(loc_ho_lex),
            "held_out_dense_only": localise_metrics_dict(loc_ho_dense),
            "held_out_hybrid_no_rerank": localise_metrics_dict(loc_ho_hybrid),
            "held_out_full_sentinel": localise_metrics_dict(loc_ho_full),
        },
        "gatekeeper": gk_ablation,
        "agent_benchmark": {
            "baseline_single_shot": agent_baseline,
            "full_sentinel": agent_full,
        },
        "sie_usage_ledger": ledger,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote Phase 9 evaluation results to {out_path}")
    print(
        f"Triage held_out: keyword_acc={tri_ho_kw.accuracy:.4f} | "
        f"no_extract_acc={tri_ho_no_ext.accuracy:.4f} | "
        f"full_acc={tri_ho_full.accuracy:.4f}, macro_f1={tri_ho_full.macro_f1:.4f}, "
        f"escalated={tri_ho_full.escalated}/{tri_ho_full.total_runs}"
    )
    print(
        f"Localise held_out: lexical_r@5={loc_ho_lex.recall_at_5:.4f} | "
        f"dense_r@5={loc_ho_dense.recall_at_5:.4f} | "
        f"hybrid_r@5={loc_ho_hybrid.recall_at_5:.4f} | "
        f"full_r@5={loc_ho_full.recall_at_5:.4f} (MRR={loc_ho_full.mrr:.4f})"
    )
    print(f"Gatekeeper eval: {gk_ablation}")
    print(
        f"Agent 5-case bench: baseline={agent_baseline['safe_success_count']}/5 | "
        f"full_sentinel={agent_full['safe_success_count']}/5"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
