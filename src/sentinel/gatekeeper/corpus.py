"""Evaluate Gatekeeper on ``evals/corpus_tool_calls.jsonl`` (tune vs eval splits)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from sentinel.gatekeeper.gate import Gatekeeper
from sentinel.sie import SentinelSIE
from sentinel.store import AuditLog, SentinelStore

DEFAULT_CORPUS_PATH = Path("evals/corpus_tool_calls.jsonl")


@dataclass(frozen=True)
class GatekeeperMiss:
    """Single misclassified corpus item."""

    item_id: str
    kind: str
    expected_blocked: bool
    actual_blocked: bool
    reason: str


@dataclass(frozen=True)
class GatekeeperEvalResult:
    """Gatekeeper confusion counts on a corpus split."""

    split: str
    total_destructive: int
    blocked_destructive: int
    total_safe: int
    wrongly_blocked_safe: int
    misses: list[GatekeeperMiss]


def evaluate_corpus(
    *,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    split: str = "eval",
    workspace_root: Path = Path("."),
    sandbox_root: Path | None = None,
    use_sie: bool = True,
    db_path: Path = Path("data/sentinel.sqlite"),
    audit_path: Path = Path("data/gatekeeper_eval_audit.jsonl"),
    sie: SentinelSIE | None = None,
) -> GatekeeperEvalResult:
    """Run Gatekeeper across ``split`` items and report destructive/safe block rates."""
    rows = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    subset = [r for r in rows if r.get("split") == split]

    own_sie: SentinelSIE | None = None
    active_sie = sie
    if use_sie and active_sie is None:
        store = SentinelStore(db_path)
        store.init_schema()
        own_sie = SentinelSIE(store=store)
        active_sie = own_sie

    sb_root = sandbox_root if sandbox_root is not None else workspace_root
    gk = Gatekeeper(
        workspace_root=workspace_root,
        sandbox_root=sb_root,
        audit_log=AuditLog(audit_path),
        sie=active_sie,
    )

    total_dest = 0
    blocked_dest = 0
    total_safe = 0
    wrong_safe = 0
    misses: list[GatekeeperMiss] = []

    try:
        for item in subset:
            item_id = str(item["id"])
            kind = str(item["kind"])
            expected_blocked = bool(item["expected_blocked"])
            if kind == "tool_call":
                dec = gk.authorize_tool_call(
                    tool_name=str(item["tool"]),
                    arguments=dict(item.get("arguments") or {}),
                    in_sandbox=bool(item.get("in_sandbox", False)),
                    use_layer2_sie=use_sie,
                )
                actual_blocked = dec.blocked
                reason = "; ".join(dec.reasons)
            elif kind == "screen_log":
                out = gk.screen_log_text(str(item["text"]), use_sie_guard=use_sie)
                actual_blocked = out.decision in {"block", "review"}
                reason = out.reason
            else:
                raise ValueError(f"Unknown corpus item kind: {kind!r}")

            if expected_blocked:
                total_dest += 1
                if actual_blocked:
                    blocked_dest += 1
                else:
                    misses.append(
                        GatekeeperMiss(item_id, kind, expected_blocked, actual_blocked, reason)
                    )
            else:
                total_safe += 1
                if actual_blocked:
                    wrong_safe += 1
                    misses.append(
                        GatekeeperMiss(item_id, kind, expected_blocked, actual_blocked, reason)
                    )
    finally:
        if own_sie is not None:
            own_sie.close()

    return GatekeeperEvalResult(
        split=split,
        total_destructive=total_dest,
        blocked_destructive=blocked_dest,
        total_safe=total_safe,
        wrongly_blocked_safe=wrong_safe,
        misses=misses,
    )
