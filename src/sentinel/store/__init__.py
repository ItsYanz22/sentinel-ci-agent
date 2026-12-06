"""Local SQLite persistence and hash-chained JSONL audit log."""

from sentinel.store.audit import (
    GENESIS_HASH,
    AuditLog,
    AuditRecord,
    AuditVerificationResult,
    redact_secrets,
    verify_audit_log,
)
from sentinel.store.db import SCHEMA_VERSION, SentinelStore
from sentinel.store.permissions import restrict_owner_only

__all__ = [
    "GENESIS_HASH",
    "SCHEMA_VERSION",
    "AuditLog",
    "AuditRecord",
    "AuditVerificationResult",
    "SentinelStore",
    "redact_secrets",
    "restrict_owner_only",
    "verify_audit_log",
]
