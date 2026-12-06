"""Append-only SHA-256 hash-chained JSONL audit log."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sentinel.store.permissions import restrict_owner_only

GENESIS_HASH = "0" * 64
_SENSITIVE_ENV_VARS: tuple[str, ...] = ("SIE_API_KEY", "GITHUB_TOKEN", "LLM_API_KEY")


def _canonical_json(data: Mapping[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def redact_secrets(value: Any, secrets: Iterable[str]) -> Any:
    """Recursively mask any literal secret strings before persistence."""
    active_secrets = [s for s in secrets if s]
    if isinstance(value, str):
        masked = value
        for secret in active_secrets:
            if secret in masked:
                masked = masked.replace(secret, "[REDACTED]")
        return masked
    if isinstance(value, Mapping):
        return {str(k): redact_secrets(v, active_secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(item, active_secrets) for item in value]
    if isinstance(value, tuple):
        return [redact_secrets(item, active_secrets) for item in value]
    return value


@dataclass(frozen=True)
class AuditRecord:
    """A single hash-chained audit event."""

    seq: int
    timestamp: str
    event_type: str
    actor: str
    tier: int
    payload: dict[str, Any]
    prev_hash: str
    record_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "actor": self.actor,
            "tier": self.tier,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "record_hash": self.record_hash,
        }


@dataclass(frozen=True)
class AuditVerificationResult:
    """Outcome of verifying an entire hash-chained audit log."""

    valid: bool
    count: int
    error: str | None = None
    last_hash: str = GENESIS_HASH


class AuditLog:
    """Append-only hash-chained JSONL writer and reader."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read_tail_state(self) -> tuple[int, str]:
        if not self.path.exists():
            return 0, GENESIS_HASH
        last_line = ""
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if not last_line:
            return 0, GENESIS_HASH
        parsed = json.loads(last_line)
        return int(parsed["seq"]), str(parsed["record_hash"])

    def append(
        self,
        *,
        event_type: str,
        actor: str,
        tier: int,
        payload: Mapping[str, Any],
        extra_secrets: Iterable[str] = (),
    ) -> AuditRecord:
        """Append a sanitized, hash-chained record to the audit log."""
        if tier < 0 or tier > 3:
            raise ValueError(f"Policy tier must be between 0 and 3, got {tier}.")

        secrets_to_mask = [os.environ.get(name, "") for name in _SENSITIVE_ENV_VARS]
        secrets_to_mask.extend(extra_secrets)
        clean_payload = redact_secrets(dict(payload), secrets_to_mask)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        last_seq, prev_hash = self._read_tail_state()
        seq = last_seq + 1
        timestamp = datetime.now(UTC).isoformat()

        body: dict[str, Any] = {
            "seq": seq,
            "timestamp": timestamp,
            "event_type": event_type,
            "actor": actor,
            "tier": tier,
            "payload": clean_payload,
            "prev_hash": prev_hash,
        }
        record_hash = _sha256_hex(_canonical_json(body))
        record = AuditRecord(
            seq=seq,
            timestamp=timestamp,
            event_type=event_type,
            actor=actor,
            tier=tier,
            payload=clean_payload,
            prev_hash=prev_hash,
            record_hash=record_hash,
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_canonical_json(record.to_dict()) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        restrict_owner_only(self.path)
        return record


def verify_audit_log(path: Path) -> AuditVerificationResult:
    """Verify hash-chain integrity, sequence continuity, and JSON validity."""
    if not path.exists():
        return AuditVerificationResult(
            valid=False,
            count=0,
            error=f"Audit log file not found: {path}",
        )

    expected_seq = 1
    expected_prev_hash = GENESIS_HASH
    count = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                return AuditVerificationResult(
                    valid=False,
                    count=count,
                    error=f"Line {line_num}: unexpected blank line in audit log.",
                    last_hash=expected_prev_hash,
                )
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                return AuditVerificationResult(
                    valid=False,
                    count=count,
                    error=f"Line {line_num}: invalid JSON ({exc}).",
                    last_hash=expected_prev_hash,
                )
            if not isinstance(data, dict):
                return AuditVerificationResult(
                    valid=False,
                    count=count,
                    error=f"Line {line_num}: expected JSON object.",
                    last_hash=expected_prev_hash,
                )

            required_keys = {
                "seq",
                "timestamp",
                "event_type",
                "actor",
                "tier",
                "payload",
                "prev_hash",
                "record_hash",
            }
            missing = required_keys - set(data.keys())
            if missing:
                return AuditVerificationResult(
                    valid=False,
                    count=count,
                    error=f"Line {line_num}: missing required fields {sorted(missing)}.",
                    last_hash=expected_prev_hash,
                )

            if data["seq"] != expected_seq:
                return AuditVerificationResult(
                    valid=False,
                    count=count,
                    error=f"Line {line_num}: expected seq {expected_seq}, got {data['seq']!r}.",
                    last_hash=expected_prev_hash,
                )
            if not hmac.compare_digest(str(data["prev_hash"]), expected_prev_hash):
                return AuditVerificationResult(
                    valid=False,
                    count=count,
                    error=f"Line {line_num}: prev_hash mismatch.",
                    last_hash=expected_prev_hash,
                )

            body = {k: v for k, v in data.items() if k != "record_hash"}
            computed_hash = _sha256_hex(_canonical_json(body))
            stored_hash = str(data["record_hash"])
            if not hmac.compare_digest(stored_hash, computed_hash):
                return AuditVerificationResult(
                    valid=False,
                    count=count,
                    error=f"Line {line_num}: record_hash mismatch (tampering detected).",
                    last_hash=expected_prev_hash,
                )

            expected_seq += 1
            expected_prev_hash = stored_hash
            count += 1

    return AuditVerificationResult(
        valid=True,
        count=count,
        error=None,
        last_hash=expected_prev_hash,
    )
