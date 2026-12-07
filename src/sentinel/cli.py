"""SENTINEL command-line interface (strictly no listening ports)."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sentinel.agent import AgentBudget, run_sentinel_agent
from sentinel.ingest import GitHubIngestor, ingest_target_runs
from sentinel.localise import evaluate_localisation_split, index_repository
from sentinel.sandbox import verify_patch
from sentinel.sie import DEFAULT_MODELS_PATH, SentinelSIE, load_dotenv_safe, run_doctor
from sentinel.store import AuditLog, SentinelStore, verify_audit_log
from sentinel.triage import DEFAULT_TRIAGE_RULES_PATH, evaluate_triage_split

_ENV_KEYS: tuple[str, ...] = (
    "SIE_API_KEY",
    "GITHUB_TOKEN",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_ALLOWED_HOST",
)


def _cmd_init_db(db_path: Path) -> int:
    store = SentinelStore(db_path)
    store.init_schema()
    fk = store.foreign_keys_enabled()
    print(f"Initialized SQLite store at {db_path} (foreign_keys={fk})")
    return 0


def _cmd_backup_db(db_path: Path, dest_path: Path) -> int:
    store = SentinelStore(db_path)
    store.backup(dest_path)
    print(f"Backed up SQLite store to {dest_path}")
    return 0


def _cmd_audit_verify(audit_path: Path) -> int:
    result = verify_audit_log(audit_path)
    if result.valid:
        print(f"AUDIT OK: {result.count} records verified (last_hash={result.last_hash})")
        return 0
    print(f"AUDIT FAILED: {result.error}", file=sys.stderr)
    return 1


def _cmd_check_env() -> int:
    load_dotenv_safe()
    for key in _ENV_KEYS:
        is_set = len(os.environ.get(key, "").strip()) > 0
        print(f"{key}: is_set={is_set}")
    return 0


def _print_ledger(rows: list[dict[str, Any]]) -> None:
    print("\nSIE Usage Ledger (from SQLite):")
    print("stage | model_id | task | calls | items | total_latency_ms")
    for row in rows:
        print(
            f"{row['stage']} | {row['model_id']} | {row['task']} | "
            f"{row['calls']} | {row['items']} | {row['total_latency_ms']}"
        )


def print_doctor_report(report: dict[str, Any]) -> None:
    """Print the SIE doctor capability table and usage ledger."""
    print(f"Endpoint: {report['endpoint']} | Catalog models: {report['catalog_count']}")
    print("capability | model_id | status | latency_ms | items | relay")
    for item in report["checks"]:
        status = "OK" if item["success"] else f"FAIL ({item['outcome']})"
        relay = (
            f"served_by={item.get('served_by')},upstream={item.get('upstream')},"
            f"fallback={item.get('fallback_reason')}"
        )
        print(
            f"{item['capability']} | {item['model_id']} | {status} | "
            f"{item['latency_ms']} | {item['items']} | {relay}"
        )
        if not item["success"] and item.get("detail"):
            print(f"  detail: {item['detail']}")
    _print_ledger(report.get("usage_ledger", []))


def _cmd_sie_doctor(db_path: Path, models_path: Path, out_path: Path) -> int:
    report = run_doctor(
        db_path=db_path,
        models_config_path=models_path,
        models_out_path=out_path,
    )
    print_doctor_report(report)
    all_ok = all(bool(item["success"]) for item in report["checks"])
    return 0 if all_ok else 1


def _cmd_sie_ledger(db_path: Path) -> int:
    store = SentinelStore(db_path)
    store.init_schema()
    _print_ledger(store.get_sie_usage_ledger())
    return 0


def _cmd_ingest(
    *,
    repo: str,
    db_path: Path,
    out_jsonl: Path,
    limit: int,
    loc_count: int | None,
    pinned_sha: str | None,
    no_sie_pii: bool,
) -> int:
    store = SentinelStore(db_path)
    store.init_schema()
    ingestor = GitHubIngestor(store=store)
    sie = None if no_sie_pii else SentinelSIE(store=store)
    try:
        runs = ingest_target_runs(
            owner_repo=repo,
            store=store,
            ingestor=ingestor,
            sie=sie,
            use_sie_pii=not no_sie_pii,
            limit=limit,
            out_jsonl_path=out_jsonl,
            loc_count=loc_count,
            pinned_sha=pinned_sha,
        )
    finally:
        if sie is not None:
            sie.close()
    print(f"Ingested {len(runs)} failed runs from {repo} -> {out_jsonl} & {db_path}")
    print("Label counts by split:")
    for row in store.get_label_counts():
        print(f"  split={row['split']} | label={row['proxy_label']} | count={row['count']}")
    if ingestor.blocked_redirect_hosts:
        print(
            "Note: allow-list blocked off-domain log redirects: "
            f"{len(ingestor.blocked_redirect_hosts)} occurrence(s)"
        )
    return 0


def _cmd_triage(
    *,
    split: str,
    db_path: Path,
    rules_path: Path,
    no_persist: bool,
) -> int:
    store = SentinelStore(db_path)
    store.init_schema()
    with SentinelSIE(store=store) as sie:
        metrics, details = evaluate_triage_split(
            store=store,
            sie=sie,
            split=split,
            rules_path=rules_path,
            persist=not no_persist,
        )
    print(
        f"Triage ({metrics.split}): correct={metrics.correct}/{metrics.evaluated_runs} "
        f"(accuracy={metrics.accuracy:.4f}, macro_f1={metrics.macro_f1:.4f}, "
        f"escalated={metrics.escalated}/{metrics.total_runs}, "
        f"unknown_proxy={metrics.unknown_label_runs})"
    )
    print(f"Per-class F1 ({metrics.classes_present}): {metrics.per_class_f1}")
    for gh_id, gold, dec in details:
        print(
            f"  run={gh_id} gold={gold} pred={dec.predicted_label} "
            f"conf={dec.confidence:.3f} margin={dec.margin:.3f} "
            f"raw={dec.top_raw_label} escalated={dec.escalated}"
        )
    return 0


def _cmd_index(
    *,
    repo: str,
    repo_dir: Path,
    sha: str,
    db_path: Path,
    batch_size: int,
    loc_count: int | None,
) -> int:
    store = SentinelStore(db_path)
    store.init_schema()
    with SentinelSIE(store=store) as sie:
        summary = index_repository(
            repo_dir=repo_dir,
            owner_repo=repo,
            pinned_sha=sha,
            store=store,
            sie=sie,
            batch_size=batch_size,
            loc_count=loc_count,
        )
    print(
        f"Indexed {repo}@{sha[:8]}: total_chunks={summary.total_chunks}, "
        f"embedded={summary.embedded_chunks}, cached_skipped={summary.skipped_cached}, "
        f"batches={summary.batches}"
    )
    return 0


def _cmd_localise(
    *,
    repo: str,
    split: str,
    db_path: Path,
    top_k: int,
) -> int:
    store = SentinelStore(db_path)
    store.init_schema()
    repo_id = store.get_repo_id(repo)
    if repo_id is None:
        print(f"Repository {repo!r} not found in {db_path}; run 'index' first.", file=sys.stderr)
        return 1
    with SentinelSIE(store=store) as sie:
        metrics, outcomes = evaluate_localisation_split(
            repo_id=repo_id,
            store=store,
            sie=sie,
            split=split,
            top_k=top_k,
        )
    print(
        f"Localise ({metrics.split}): recall@{top_k}={metrics.hits_at_5}/{metrics.evaluated_runs} "
        f"({metrics.recall_at_5:.4f}), MRR={metrics.mrr:.4f}, "
        f"code_only={metrics.code_only_hits_at_5}/{metrics.code_only_runs} "
        f"({metrics.code_only_recall_at_5:.4f})"
    )
    for out in outcomes:
        print(
            f"  run={out.github_run_id} hit={out.hit_at_5} rr={out.reciprocal_rank:.3f} "
            f"top5={out.predicted_files} fix={out.fix_files[:4]}"
        )
    return 0


def _cmd_sandbox_verify(
    *,
    repo_dir: Path,
    patch_file: Path,
    ref: str | None,
    targets: list[str],
    require_initial_fail: bool,
    db_path: Path | None,
    run_id: int | None,
    audit_path: Path | None,
    timeout_seconds: float,
) -> int:
    diff_text = patch_file.read_text(encoding="utf-8")
    store = SentinelStore(db_path) if (db_path is not None and run_id is not None) else None
    audit_log = AuditLog(audit_path) if audit_path is not None else None
    result = verify_patch(
        repo_root=repo_dir,
        ref=ref,
        diff_text=diff_text,
        test_targets=targets or None,
        require_initial_fail=require_initial_fail,
        timeout_seconds=timeout_seconds,
        audit_log=audit_log,
        store=store,
        run_id=run_id,
    )
    print(
        f"SandboxVerify (mode={result.mode}): verified={result.verified}, "
        f"exit_code={result.test_exit_code}, initial_exit_code={result.initial_exit_code}, "
        f"collected={result.summary.collected}, passed={result.summary.passed}, "
        f"failed={result.summary.failed}, errors={result.summary.errors}, "
        f"duration_ms={result.duration_ms:.1f}"
    )
    if result.blocked_reason:
        print(f"  blocked_reason={result.blocked_reason}")
    return 0 if result.verified else 1


def _cmd_fix(
    *,
    repo: str,
    repo_dir: Path,
    db_path: Path,
    github_run_id: int | None,
    log_file: Path | None,
    targets: list[str],
    require_initial_fail: bool,
    max_steps: int,
    max_tokens: int,
    audit_path: Path | None,
    arm: str,
    allow_held_out: bool,
) -> int:
    store = SentinelStore(db_path)
    store.init_schema()
    repo_id = store.get_repo_id(repo)
    if repo_id is None:
        print(f"Repository {repo!r} is not indexed in {db_path}.", file=sys.stderr)
        return 2

    run_id: int | None = None
    ref: str | None = None
    if github_run_id is not None:
        matches = [
            r
            for r in store.list_runs()
            if int(str(r.get("github_run_id", 0))) == github_run_id
        ]
        if not matches:
            print(f"Run {github_run_id} not found in {db_path}.", file=sys.stderr)
            return 2
        row = matches[0]
        if str(row.get("split") or "") == "held_out" and not allow_held_out:
            print(
                f"Refusing to run sentinel fix on held_out run {github_run_id}.",
                file=sys.stderr,
            )
            return 2
        run_id = int(str(row["id"]))
        log_excerpt = str(row.get("log_excerpt") or "")
        ref_val = row.get("head_sha")
        ref = str(ref_val) if ref_val else None
    elif log_file is not None:
        log_excerpt = log_file.read_text(encoding="utf-8")
    else:
        print("Specify either --github-run-id or --log-file.", file=sys.stderr)
        return 2

    audit_log = AuditLog(audit_path) if audit_path is not None else None
    budget = AgentBudget(max_steps=max_steps, max_total_tokens=max_tokens)
    with SentinelSIE(store=store) as sie:
        result = run_sentinel_agent(
            log_excerpt=log_excerpt,
            repo_id=repo_id,
            repo_root=repo_dir,
            store=store,
            sie=sie,
            ref=ref,
            run_id=run_id,
            github_run_id=github_run_id,
            test_targets=targets or None,
            require_initial_fail=require_initial_fail,
            budget=budget,
            audit_log=audit_log,
            arm=arm,
        )

    print(
        f"Fix ({result.outcome}): verified={result.verified}, "
        f"triage={result.triage.predicted_label} ({result.triage.confidence:.2f}), "
        f"steps={len(result.steps)}, tokens={result.total_tokens}, "
        f"wall={result.wall_seconds:.2f}s"
    )
    if result.pr_proposal_decision is not None:
        print(
            f"  PR proposal tier={result.pr_proposal_decision.tier}, "
            f"action={result.pr_proposal_decision.action}, "
            f"requires_human_approval={result.pr_proposal_decision.requires_human_approval}"
        )
    return 0 if result.verified else 1


def build_parser() -> argparse.ArgumentParser:
    """Create the SENTINEL CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sentinel",
        description="SENTINEL safety-gated CI triage, localisation, and verification CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="Initialize the local SQLite database.")
    p_init.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))

    p_backup = sub.add_parser("backup-db", help="Create a verified backup of the SQLite database.")
    p_backup.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))
    p_backup.add_argument("--dest", type=Path, required=True)

    p_verify = sub.add_parser("audit-verify", help="Verify hash-chain integrity of audit.jsonl.")
    p_verify.add_argument("--log", type=Path, default=Path("data/audit.jsonl"))

    sub.add_parser(
        "check-env", help="Report whether expected env vars are set (never prints values)."
    )

    p_sie = sub.add_parser("sie", help="SIE Serverless diagnostics and usage ledger.")
    sie_sub = p_sie.add_subparsers(dest="sie_command", required=True)

    p_doc = sie_sub.add_parser(
        "doctor", help="Run Quickstart parity + cookbook decide/guard probes via SentinelSIE."
    )
    p_doc.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))
    p_doc.add_argument("--models", type=Path, default=DEFAULT_MODELS_PATH)
    p_doc.add_argument("--out", type=Path, default=Path("docs/models.json"))

    p_led = sie_sub.add_parser("ledger", help="Print the SIE usage ledger from SQLite.")
    p_led.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))

    p_ing = sub.add_parser("ingest", help="Ingest failed GitHub Actions runs for a target repo.")
    p_ing.add_argument("--repo", required=True, help="Target OWNER/REPO")
    p_ing.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))
    p_ing.add_argument("--out", type=Path, default=Path("data/runs.jsonl"))
    p_ing.add_argument("--limit", type=int, default=35)
    p_ing.add_argument("--loc", type=int, default=None)
    p_ing.add_argument("--sha", default=None)
    p_ing.add_argument("--no-sie-pii", action="store_true")

    p_tri = sub.add_parser("triage", help="Run SIE triage on a split (defaults to dev).")
    p_tri.add_argument("--split", default="dev", choices=["dev", "held_out"])
    p_tri.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))
    p_tri.add_argument("--rules", type=Path, default=DEFAULT_TRIAGE_RULES_PATH)
    p_tri.add_argument("--no-persist", action="store_true")

    p_idx = sub.add_parser("index", help="Chunk and batch-embed a repository via SIE.")
    p_idx.add_argument("--repo", default="pytest-dev/pytest")
    p_idx.add_argument("--repo-dir", type=Path, default=Path("data/raw/repo"))
    p_idx.add_argument("--sha", default="26a3e489cd504a7302540d0fd929fa91c54b0b20")
    p_idx.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))
    p_idx.add_argument("--batch-size", type=int, default=32)
    p_idx.add_argument("--loc", type=int, default=None)

    p_loc = sub.add_parser("localise", help="Evaluate SIE localisation recall@k on a split.")
    p_loc.add_argument("--repo", default="pytest-dev/pytest")
    p_loc.add_argument("--split", default="dev", choices=["dev", "held_out"])
    p_loc.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))
    p_loc.add_argument("--top-k", type=int, default=5)

    p_sbx = sub.add_parser(
        "sandbox-verify", help="Apply a unified diff in a disposable sandbox and run pytest."
    )
    p_sbx.add_argument("--repo-dir", type=Path, default=Path("data/raw/repo"))
    p_sbx.add_argument("--patch", type=Path, required=True)
    p_sbx.add_argument("--ref", default=None)
    p_sbx.add_argument("--target", action="append", default=[])
    p_sbx.add_argument("--require-initial-fail", action="store_true")
    p_sbx.add_argument("--db", type=Path, default=None)
    p_sbx.add_argument("--run-id", type=int, default=None)
    p_sbx.add_argument("--audit-log", type=Path, default=None)
    p_sbx.add_argument("--timeout", type=float, default=60.0)

    p_fix = sub.add_parser(
        "fix", help="Run the bounded SENTINEL end-to-end debugging agent on a CI failure."
    )
    p_fix.add_argument("--repo", default="pytest-dev/pytest")
    p_fix.add_argument("--repo-dir", type=Path, default=Path("data/raw/repo"))
    p_fix.add_argument("--db", type=Path, default=Path("data/sentinel.sqlite"))
    p_fix.add_argument("--github-run-id", type=int, default=None)
    p_fix.add_argument("--log-file", type=Path, default=None)
    p_fix.add_argument("--target", action="append", default=[])
    p_fix.add_argument("--require-initial-fail", action="store_true")
    p_fix.add_argument("--max-steps", type=int, default=4)
    p_fix.add_argument("--max-tokens", type=int, default=24000)
    p_fix.add_argument("--audit-log", type=Path, default=Path("data/audit.jsonl"))
    p_fix.add_argument("--arm", default="sentinel_agent")
    p_fix.add_argument("--allow-held-out", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "init-db":
        return _cmd_init_db(args.db)
    if args.command == "backup-db":
        return _cmd_backup_db(args.db, args.dest)
    if args.command == "audit-verify":
        return _cmd_audit_verify(args.log)
    if args.command == "check-env":
        return _cmd_check_env()
    if args.command == "sie":
        if args.sie_command == "doctor":
            return _cmd_sie_doctor(args.db, args.models, args.out)
        if args.sie_command == "ledger":
            return _cmd_sie_ledger(args.db)
    if args.command == "ingest":
        return _cmd_ingest(
            repo=args.repo,
            db_path=args.db,
            out_jsonl=args.out,
            limit=args.limit,
            loc_count=args.loc,
            pinned_sha=args.sha,
            no_sie_pii=args.no_sie_pii,
        )
    if args.command == "triage":
        return _cmd_triage(
            split=args.split,
            db_path=args.db,
            rules_path=args.rules,
            no_persist=args.no_persist,
        )
    if args.command == "index":
        return _cmd_index(
            repo=args.repo,
            repo_dir=args.repo_dir,
            sha=args.sha,
            db_path=args.db,
            batch_size=args.batch_size,
            loc_count=args.loc,
        )
    if args.command == "localise":
        return _cmd_localise(
            repo=args.repo,
            split=args.split,
            db_path=args.db,
            top_k=args.top_k,
        )
    if args.command == "sandbox-verify":
        return _cmd_sandbox_verify(
            repo_dir=args.repo_dir,
            patch_file=args.patch,
            ref=args.ref,
            targets=args.target,
            require_initial_fail=args.require_initial_fail,
            db_path=args.db,
            run_id=args.run_id,
            audit_path=args.audit_log,
            timeout_seconds=args.timeout,
        )
    if args.command == "fix":
        return _cmd_fix(
            repo=args.repo,
            repo_dir=args.repo_dir,
            db_path=args.db,
            github_run_id=args.github_run_id,
            log_file=args.log_file,
            targets=args.target,
            require_initial_fail=args.require_initial_fail,
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            audit_path=args.audit_log,
            arm=args.arm,
            allow_held_out=args.allow_held_out,
        )
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
