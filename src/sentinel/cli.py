"""SENTINEL command-line interface (strictly no listening ports)."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sentinel.sie import DEFAULT_MODELS_PATH, load_dotenv_safe, run_doctor
from sentinel.store import SentinelStore, verify_audit_log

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
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
