PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_repo TEXT NOT NULL UNIQUE,
    pinned_sha TEXT NOT NULL,
    loc_count INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    github_run_id INTEGER NOT NULL UNIQUE,
    head_sha TEXT NOT NULL,
    workflow_name TEXT,
    job_name TEXT,
    html_url TEXT,
    conclusion TEXT,
    proxy_label TEXT,
    label_source TEXT,
    split TEXT,
    log_excerpt TEXT,
    fix_commit_sha TEXT,
    fix_files_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS triage_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    predicted_label TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities_json TEXT NOT NULL,
    extracted_json TEXT NOT NULL,
    escalated INTEGER NOT NULL CHECK (escalated IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    arm TEXT NOT NULL,
    diff_text TEXT NOT NULL,
    test_exit_code INTEGER,
    verified INTEGER NOT NULL CHECK (verified IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outbound_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    method TEXT NOT NULL,
    host TEXT NOT NULL,
    path TEXT NOT NULL,
    status_code INTEGER,
    duration_ms REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sie_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    stage TEXT NOT NULL,
    model_id TEXT NOT NULL,
    task TEXT NOT NULL,
    num_items INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    http_outcome TEXT NOT NULL,
    served_by TEXT,
    upstream TEXT,
    fallback_reason TEXT
);

CREATE TABLE IF NOT EXISTS code_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    text TEXT NOT NULL,
    dense_json TEXT NOT NULL,
    sparse_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(repo_id, file_path, start_line, end_line)
);
