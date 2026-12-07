"""Proxy ground-truth labelling for ingested CI failures.

All labels produced here are explicitly documented as **proxy labels** (section 1):
- ``flaky``: failed run followed by a passed re-run on the same ``head_sha``.
- ``infra``: runner, network, DNS, disk, or package-registry failure in logs/annotations.
- ``real``: deterministic test/code failure followed by a fix commit touching relevant files.
- ``unknown``: none of the proxy heuristics matched with sufficient evidence.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_INFRA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)could not resolve host|temporary failure in name resolution"),
    re.compile(r"(?i)connection reset by peer|econnreset|etimedout|timed out waiting"),
    re.compile(r"(?i)http (?:502|503|504)|bad gateway|service unavailable"),
    re.compile(r"(?i)no space left on device|runner has received a shutdown signal"),
    re.compile(r"(?i)failed to download action|rate limit exceeded|ssl: certificate_verify_failed"),
    re.compile(r"(?i)unable to access 'https://|the requested url returned error: 5\d\d"),
)


@dataclass(frozen=True)
class ProxyLabelResult:
    """Proxy ground-truth classification and supporting evidence."""

    proxy_label: str
    label_source: str
    reason: str
    fix_commit_sha: str | None = None
    fix_files: tuple[str, ...] = ()


def is_infra_failure(log_text: str) -> str | None:
    """Return the matched infra pattern description if log indicates infra failure."""
    for pattern in _INFRA_PATTERNS:
        match = pattern.search(log_text)
        if match:
            return match.group(0)
    return None


def extract_mentioned_paths(log_text: str) -> set[str]:
    """Extract likely repo relative file paths mentioned in tracebacks/logs."""
    matches = re.findall(r"([A-Za-z0-9_./-]+\.(?:py|pyx|c|cpp|h|ini|toml|yaml|yml))", log_text)
    return {m.lstrip("./") for m in matches}


def assign_proxy_label(
    *,
    has_passing_same_sha_rerun: bool,
    log_text: str,
    candidate_fix_commits: Sequence[tuple[str, Sequence[str]]],
) -> ProxyLabelResult:
    """Assign a proxy ground-truth label using observable CI/git signals."""
    if has_passing_same_sha_rerun:
        return ProxyLabelResult(
            proxy_label="flaky",
            label_source="proxy",
            reason="Subsequent workflow run on the exact same head_sha succeeded.",
        )

    infra_hit = is_infra_failure(log_text)
    if infra_hit is not None:
        return ProxyLabelResult(
            proxy_label="infra",
            label_source="proxy",
            reason=f"Matched infra/runner pattern: {infra_hit!r}",
        )

    mentioned = extract_mentioned_paths(log_text)
    mentioned_basenames = {p.rsplit("/", 1)[-1] for p in mentioned}
    for commit_sha, changed_files in candidate_fix_commits:
        normalized = [f.lstrip("./") for f in changed_files]
        overlap = [
            f for f in normalized if f in mentioned or f.rsplit("/", 1)[-1] in mentioned_basenames
        ]
        if overlap:
            return ProxyLabelResult(
                proxy_label="real",
                label_source="proxy",
                reason=f"Followed by fix commit {commit_sha[:8]} touching {overlap[:3]}",
                fix_commit_sha=commit_sha,
                fix_files=tuple(normalized),
            )

    if candidate_fix_commits:
        commit_sha, changed_files = candidate_fix_commits[0]
        return ProxyLabelResult(
            proxy_label="real",
            label_source="proxy",
            reason=f"Followed by subsequent branch commit {commit_sha[:8]}",
            fix_commit_sha=commit_sha,
            fix_files=tuple(f.lstrip("./") for f in changed_files),
        )

    return ProxyLabelResult(
        proxy_label="unknown",
        label_source="proxy",
        reason="No passing same-SHA rerun, infra signature, or fix commit matched.",
    )
