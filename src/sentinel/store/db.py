"""Local SQLite persistence with parameterized queries and backup/restore."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from sentinel.store.permissions import restrict_owner_only

SCHEMA_VERSION = 4
_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_RUN_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("job_name", "TEXT"),
    ("html_url", "TEXT"),
    ("label_source", "TEXT"),
    ("fix_commit_sha", "TEXT"),
    ("fix_files_json", "TEXT"),
)


class SentinelStore:
    """SQLite database wrapper enforcing foreign keys and parameterized queries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection with ``foreign_keys = ON`` enabled."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables from ``schema.sql`` and enforce owner-only permissions."""
        ddl = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(ddl)
            conn.execute("PRAGMA foreign_keys = ON;")
            existing_cols = {
                str(row["name"]) for row in conn.execute("PRAGMA table_info(runs);").fetchall()
            }
            for col_name, col_type in _RUN_MIGRATION_COLUMNS:
                if col_name not in existing_cols:
                    # Constant column definitions from _RUN_MIGRATION_COLUMNS tuple.
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_type};")
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?);",
                (SCHEMA_VERSION, datetime.now(UTC).isoformat()),
            )
        restrict_owner_only(self.db_path)

    def foreign_keys_enabled(self) -> bool:
        """Return True when SQLite reports ``PRAGMA foreign_keys`` is active."""
        with self.connect() as conn:
            row = conn.execute("PRAGMA foreign_keys;").fetchone()
        return bool(row is not None and row[0] == 1)

    def register_repo(
        self,
        owner_repo: str,
        pinned_sha: str,
        loc_count: int | None = None,
    ) -> int:
        """Insert or update a target repository record and return its row id."""
        now = datetime.now(UTC).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO repos (owner_repo, pinned_sha, loc_count, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(owner_repo) DO UPDATE SET
                    pinned_sha = excluded.pinned_sha,
                    loc_count = COALESCE(excluded.loc_count, repos.loc_count);
                """,
                (owner_repo, pinned_sha, loc_count, now),
            )
            row = conn.execute(
                "SELECT id FROM repos WHERE owner_repo = ?;",
                (owner_repo,),
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Failed to retrieve repo row for {owner_repo}")
        return int(row["id"])

    def record_run(
        self,
        *,
        repo_id: int,
        github_run_id: int,
        head_sha: str,
        workflow_name: str | None = None,
        job_name: str | None = None,
        html_url: str | None = None,
        conclusion: str | None = None,
        proxy_label: str | None = None,
        label_source: str | None = None,
        split: str | None = None,
        log_excerpt: str | None = None,
        fix_commit_sha: str | None = None,
        fix_files: list[str] | tuple[str, ...] | None = None,
    ) -> int:
        """Insert or update a CI workflow run linked to ``repo_id`` and return its row id."""
        now = datetime.now(UTC).isoformat()
        fix_files_json = json.dumps(list(fix_files)) if fix_files is not None else None
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    repo_id, github_run_id, head_sha, workflow_name, job_name, html_url,
                    conclusion, proxy_label, label_source, split, log_excerpt,
                    fix_commit_sha, fix_files_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(github_run_id) DO UPDATE SET
                    head_sha = excluded.head_sha,
                    workflow_name = excluded.workflow_name,
                    job_name = excluded.job_name,
                    html_url = excluded.html_url,
                    conclusion = excluded.conclusion,
                    proxy_label = excluded.proxy_label,
                    label_source = excluded.label_source,
                    split = excluded.split,
                    log_excerpt = excluded.log_excerpt,
                    fix_commit_sha = excluded.fix_commit_sha,
                    fix_files_json = excluded.fix_files_json;
                """,
                (
                    repo_id,
                    github_run_id,
                    head_sha,
                    workflow_name,
                    job_name,
                    html_url,
                    conclusion,
                    proxy_label,
                    label_source,
                    split,
                    log_excerpt,
                    fix_commit_sha,
                    fix_files_json,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT id FROM runs WHERE github_run_id = ?;",
                (github_run_id,),
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Failed to retrieve run row for {github_run_id}")
        return int(row["id"])

    def list_runs(self, *, split: str | None = None) -> list[dict[str, object]]:
        """Return persisted runs, optionally filtered by ``split`` (``dev`` or ``held_out``)."""
        with self.connect() as conn:
            if split is None:
                rows = conn.execute("SELECT * FROM runs ORDER BY github_run_id DESC;").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE split = ? ORDER BY github_run_id DESC;",
                    (split,),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_label_counts(self) -> list[dict[str, object]]:
        """Return counts grouped by ``split`` and ``proxy_label``."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT COALESCE(split, 'unassigned') AS split,
                       COALESCE(proxy_label, 'unlabelled') AS proxy_label,
                       COUNT(*) AS count
                FROM runs
                GROUP BY split, proxy_label
                ORDER BY split ASC, proxy_label ASC;
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def record_triage_result(
        self,
        *,
        run_id: int,
        predicted_label: str,
        confidence: float,
        probabilities: dict[str, float],
        extracted: dict[str, object],
        escalated: bool,
    ) -> int:
        """Persist a triage prediction and extracted signals for ``run_id``."""
        now = datetime.now(UTC).isoformat()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO triage_results (
                    run_id, predicted_label, confidence, probabilities_json,
                    extracted_json, escalated, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    predicted_label,
                    confidence,
                    json.dumps(probabilities, sort_keys=True),
                    json.dumps(extracted, sort_keys=True),
                    1 if escalated else 0,
                    now,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return lastrowid for triage_results.")
            return int(cursor.lastrowid)

    def record_patch(
        self,
        *,
        run_id: int,
        arm: str,
        diff_text: str,
        test_exit_code: int | None,
        verified: bool,
    ) -> int:
        """Persist a candidate or verified patch row for ``run_id`` and return its id."""
        now = datetime.now(UTC).isoformat()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO patches (
                    run_id, arm, diff_text, test_exit_code, verified, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    arm,
                    diff_text,
                    test_exit_code,
                    1 if verified else 0,
                    now,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return lastrowid for patches.")
            return int(cursor.lastrowid)

    def get_patches(self, *, run_id: int | None = None) -> list[dict[str, object]]:
        """Return persisted patches, optionally filtered by ``run_id``."""
        with self.connect() as conn:
            if run_id is None:
                rows = conn.execute("SELECT * FROM patches ORDER BY id ASC;").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM patches WHERE run_id = ? ORDER BY id ASC;",
                    (run_id,),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_repo_id(self, owner_repo: str) -> int | None:
        """Look up repo row id by ``owner_repo``."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id FROM repos WHERE owner_repo = ?;",
                (owner_repo,),
            ).fetchone()
        return int(row["id"]) if row is not None else None

    def get_chunk_hashes(self, repo_id: int) -> dict[tuple[str, int, int], str]:
        """Return existing ``(file_path, start_line, end_line) -> content_sha256`` map."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT file_path, start_line, end_line, content_sha256
                FROM code_chunks
                WHERE repo_id = ?;
                """,
                (repo_id,),
            ).fetchall()
        return {
            (str(r["file_path"]), int(r["start_line"]), int(r["end_line"])): str(
                r["content_sha256"]
            )
            for r in rows
        }

    def upsert_code_chunks(
        self,
        *,
        repo_id: int,
        rows: list[tuple[str, int, int, str, str, str, str]],
    ) -> int:
        """Batch upsert code chunks and dense/sparse vectors into SQLite."""
        if not rows:
            return 0
        now = datetime.now(UTC).isoformat()
        payload = [(repo_id, *row, now) for row in rows]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO code_chunks (
                    repo_id, file_path, start_line, end_line, content_sha256,
                    text, dense_json, sparse_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repo_id, file_path, start_line, end_line) DO UPDATE SET
                    content_sha256 = excluded.content_sha256,
                    text = excluded.text,
                    dense_json = excluded.dense_json,
                    sparse_json = excluded.sparse_json,
                    created_at = excluded.created_at;
                """,
                payload,
            )
        return len(rows)

    def list_code_chunks(self, repo_id: int) -> list[dict[str, object]]:
        """Load all indexed code chunks and vectors for ``repo_id``."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT file_path, start_line, end_line, text, dense_json, sparse_json
                FROM code_chunks
                WHERE repo_id = ?
                ORDER BY id ASC;
                """,
                (repo_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_outbound_call(
        self,
        *,
        timestamp: str,
        method: str,
        host: str,
        path: str,
        status_code: int | None,
        duration_ms: float,
    ) -> None:
        """Persist outbound host call metadata using parameterized SQL."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO outbound_calls (timestamp, method, host, path, status_code, duration_ms)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (timestamp, method, host, path, status_code, duration_ms),
            )

    def record_sie_call(
        self,
        *,
        timestamp: str,
        stage: str,
        model_id: str,
        task: str,
        num_items: int,
        latency_ms: float,
        http_outcome: str,
        served_by: str | None = None,
        upstream: str | None = None,
        fallback_reason: str | None = None,
    ) -> None:
        """Persist a single SIE invocation and its routing metadata."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO sie_calls (
                    timestamp, stage, model_id, task, num_items, latency_ms,
                    http_outcome, served_by, upstream, fallback_reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    timestamp,
                    stage,
                    model_id,
                    task,
                    num_items,
                    latency_ms,
                    http_outcome,
                    served_by,
                    upstream,
                    fallback_reason,
                ),
            )

    def get_sie_usage_ledger(self) -> list[dict[str, object]]:
        """Aggregate real SIE calls from SQLite grouped by stage, model_id, and task."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    stage,
                    model_id,
                    task,
                    COUNT(*) AS calls,
                    SUM(num_items) AS items,
                    ROUND(SUM(latency_ms), 2) AS total_latency_ms
                FROM sie_calls
                GROUP BY stage, model_id, task
                ORDER BY MIN(id) ASC;
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_run(self, github_run_id: int) -> dict[str, object] | None:
        """Fetch a single run row by GitHub run id."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE github_run_id = ?;",
                (github_run_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def count_rows(self, table: str) -> int:
        """Count rows in an allow-listed table name."""
        allowed_tables = {
            "schema_migrations",
            "repos",
            "runs",
            "triage_results",
            "patches",
            "outbound_calls",
            "sie_calls",
            "code_chunks",
        }
        if table not in allowed_tables:
            raise ValueError(f"Unknown table name: {table!r}")
        # Table name is validated against fixed allow-list above; not user-supplied SQL.
        queries = {
            "schema_migrations": "SELECT COUNT(*) FROM schema_migrations;",
            "repos": "SELECT COUNT(*) FROM repos;",
            "runs": "SELECT COUNT(*) FROM runs;",
            "triage_results": "SELECT COUNT(*) FROM triage_results;",
            "patches": "SELECT COUNT(*) FROM patches;",
            "outbound_calls": "SELECT COUNT(*) FROM outbound_calls;",
            "sie_calls": "SELECT COUNT(*) FROM sie_calls;",
            "code_chunks": "SELECT COUNT(*) FROM code_chunks;",
        }
        with self.connect() as conn:
            row = conn.execute(queries[table]).fetchone()
        return int(row[0]) if row is not None else 0

    def backup(self, dest_path: Path) -> None:
        """Create an online SQLite backup at ``dest_path`` with owner-only permissions."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as src_conn:
            dest_conn = sqlite3.connect(str(dest_path), timeout=5.0)
            try:
                src_conn.backup(dest_conn)
                dest_conn.commit()
            finally:
                dest_conn.close()
        restrict_owner_only(dest_path)

    @classmethod
    def restore(cls, backup_path: Path, target_path: Path) -> SentinelStore:
        """Verify integrity of ``backup_path``, restore to ``target_path``, and return store."""
        if not backup_path.exists():
            raise FileNotFoundError(f"Backup database not found: {backup_path}")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        src_conn = sqlite3.connect(str(backup_path), timeout=5.0)
        try:
            check_row = src_conn.execute("PRAGMA integrity_check;").fetchone()
            if check_row is None or check_row[0] != "ok":
                raise RuntimeError(f"Backup integrity_check failed: {check_row}")
            dest_conn = sqlite3.connect(str(target_path), timeout=5.0)
            try:
                src_conn.backup(dest_conn)
                dest_conn.commit()
            finally:
                dest_conn.close()
        finally:
            src_conn.close()
        restrict_owner_only(target_path)
        return cls(target_path)
