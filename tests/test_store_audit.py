"""Unit tests for SQLite store, foreign keys, backup/restore, and hash-chained audit log."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sentinel.cli import main as cli_main
from sentinel.store import AuditLog, SentinelStore, verify_audit_log


def test_sqlite_schema_foreign_keys_and_backup_restore(tmp_path: Path) -> None:
    db_path = tmp_path / "sentinel.sqlite"
    store = SentinelStore(db_path)
    store.init_schema()

    assert store.foreign_keys_enabled() is True
    assert store.count_rows("schema_migrations") == 1

    # Foreign key constraint must reject orphaned run rows.
    with pytest.raises(sqlite3.IntegrityError):
        store.record_run(
            repo_id=9999,
            github_run_id=123456,
            head_sha="deadbeef",
        )

    repo_id = store.register_repo("octocat/hello-world", "abc123", loc_count=51000)
    run_id = store.record_run(
        repo_id=repo_id,
        github_run_id=42,
        head_sha="abc123",
        workflow_name="CI",
        conclusion="failure",
    )
    assert run_id > 0
    fetched = store.get_run(42)
    assert fetched is not None
    assert fetched["head_sha"] == "abc123"

    backup_path = tmp_path / "backup.sqlite"
    store.backup(backup_path)
    assert backup_path.exists()

    # Corrupt original and restore from backup.
    db_path.unlink()
    restored = SentinelStore.restore(backup_path, db_path)
    assert restored.foreign_keys_enabled() is True
    restored_run = restored.get_run(42)
    assert restored_run is not None
    assert restored_run["workflow_name"] == "CI"


def test_audit_log_hash_chain_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SIE_API_KEY", "secret-sie-value-123")
    log_path = tmp_path / "audit.jsonl"
    audit = AuditLog(log_path)

    r1 = audit.append(
        event_type="init",
        actor="cli",
        tier=0,
        payload={"msg": "started with secret-sie-value-123"},
    )
    r2 = audit.append(
        event_type="tool_call",
        actor="agent",
        tier=1,
        payload={"tool": "read_file", "path": "src/app.py"},
    )
    r3 = audit.append(
        event_type="gate_deny",
        actor="gatekeeper",
        tier=3,
        payload={"tool": "shell", "cmd": "rm -rf /"},
    )

    assert r1.seq == 1
    assert r2.prev_hash == r1.record_hash
    assert r3.prev_hash == r2.record_hash
    assert "secret-sie-value-123" not in log_path.read_text(encoding="utf-8")

    ok = verify_audit_log(log_path)
    assert ok.valid is True
    assert ok.count == 3
    assert cli_main(["audit-verify", "--log", str(log_path)]) == 0

    # Tamper with line 2 payload without updating hashes: verification MUST FAIL.
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tampered_obj = json.loads(lines[1])
    tampered_obj["payload"]["path"] = "tampered.py"
    lines[1] = json.dumps(tampered_obj, sort_keys=True, separators=(",", ":"))
    tampered_path = tmp_path / "audit_tampered.jsonl"
    tampered_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bad = verify_audit_log(tampered_path)
    assert bad.valid is False
    assert bad.error is not None
    assert "tampering detected" in bad.error
    assert cli_main(["audit-verify", "--log", str(tampered_path)]) == 1

    # Deleting a middle record also breaks sequence/prev_hash.
    deleted_path = tmp_path / "audit_deleted.jsonl"
    deleted_path.write_text(f"{lines[0]}\n{lines[2]}\n", encoding="utf-8")
    deleted_check = verify_audit_log(deleted_path)
    assert deleted_check.valid is False
