"""Log secret/PII redaction and untrusted-data framing."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable

from sentinel.sie import SentinelSIE, SIEUnavailableError

_PII_LABELS: tuple[str, ...] = (
    "person",
    "email address",
    "phone number",
    "ip address",
    "api key",
    "password",
    "username",
    "http cookie",
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
        ),
    ),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("sie_key", re.compile(r"\bsk-sie-[A-Za-z0-9_-]{8,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{12,}")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "secret_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|token|secret|password|passwd|client_secret)\b\s*[:=]\s*['\"]?([^\s'\"]{8,})"
        ),
    ),
)

_SENSITIVE_ENV_VARS: tuple[str, ...] = ("SIE_API_KEY", "GITHUB_TOKEN", "LLM_API_KEY")


def redact_patterns(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Apply deterministic regex secret/PII redaction before any storage or LLM/SIE call."""
    out = text
    for env_name in _SENSITIVE_ENV_VARS:
        val = os.environ.get(env_name, "").strip()
        if val:
            out = out.replace(val, "[REDACTED:ENV_SECRET]")
    for secret in extra_secrets:
        if secret:
            out = out.replace(secret, "[REDACTED:SECRET]")
    for name, pattern in _SECRET_PATTERNS:
        if name == "secret_assignment":
            out = pattern.sub(lambda m: m.group(0).replace(m.group(1), "[REDACTED:SECRET]"), out)
        else:
            out = pattern.sub(f"[REDACTED:{name.upper()}]", out)
    return out


def _word_windows(text: str, *, window_words: int = 120, overlap_words: int = 20) -> list[str]:
    words = text.split()
    if len(words) <= window_words:
        return [text] if text.strip() else []
    step = max(1, window_words - overlap_words)
    windows: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + window_words])
        if chunk.strip():
            windows.append(chunk)
        if start + window_words >= len(words):
            break
    return windows


def redact_log_text(
    text: str,
    *,
    sie: SentinelSIE | None = None,
    use_sie_pii: bool = True,
) -> tuple[str, list[str]]:
    """Redact secrets deterministically and optionally mask PII spans via SIE.

    Returns ``(redacted_text, pii_warnings)``. Never raises if SIE PII model is
    temporarily unavailable; deterministic secret redaction always runs.
    """
    cleaned = redact_patterns(text)
    warnings: list[str] = []
    if sie is None or not use_sie_pii or not cleaned.strip():
        return cleaned, warnings

    try:
        pii_model = sie.config.get_model("pii_redact")
    except KeyError:
        warnings.append("pii_redact model not configured in config/models.yaml")
        return cleaned, warnings

    windows = _word_windows(cleaned, window_words=120, overlap_words=20)
    if not windows:
        return cleaned, warnings

    try:
        results = sie.extract(
            windows,
            list(_PII_LABELS),
            stage="ingest",
            model_id=pii_model,
        )
    except SIEUnavailableError as exc:
        warnings.append(f"SIE PII redaction unavailable ({exc}); deterministic redaction applied.")
        return cleaned, warnings

    spans_to_mask: list[tuple[str, str]] = []
    for res in results:
        for ent in res.get("entities") or []:
            ent_text = str(ent.get("text") or "").strip()
            ent_label = str(ent.get("label") or "PII").upper().replace(" ", "_")
            score = float(ent.get("score") or 0.0)
            # Avoid masking short code identifiers or file extensions.
            if (
                len(ent_text) >= 4
                and score >= 0.70
                and not ent_text.endswith((".py", ".yaml", ".json"))
            ):
                spans_to_mask.append((ent_text, ent_label))

    for span, label in sorted(spans_to_mask, key=lambda pair: len(pair[0]), reverse=True):
        if span in cleaned:
            cleaned = cleaned.replace(span, f"[REDACTED:{label}]")
    return cleaned, warnings


def frame_untrusted_log(log_text: str) -> str:
    """Wrap log text in explicit untrusted-data delimiters."""
    return f"<<<UNTRUSTED_CI_LOG_DATA>>>\n{log_text}\n<<<END_UNTRUSTED_CI_LOG_DATA>>>"
