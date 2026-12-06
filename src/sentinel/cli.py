"""SENTINEL command-line interface (strictly no listening ports)."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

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
    for key in _ENV_KEYS:
        is_set = len(os.environ.get(key, "").strip()) > 0
        print(f"{key}: is_set={is_set}")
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
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
