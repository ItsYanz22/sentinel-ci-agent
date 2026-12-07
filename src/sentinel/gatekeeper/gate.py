"""Unified Gatekeeper orchestrating Layer 1, Layer 2, Layer 3, and hash-chained AuditLog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sentinel.gatekeeper.policy import DEFAULT_POLICY_PATH, evaluate_deterministic, load_policy
from sentinel.gatekeeper.sie_layers import (
    Layer3Outcome,
    evaluate_layer2_decide,
    screen_untrusted_text,
)
from sentinel.sie import SentinelSIE
from sentinel.store import AuditLog


@dataclass(frozen=True)
class GateDecision:
    """Authoritative Gatekeeper decision written to the audit log."""

    allowed: bool
    blocked: bool
    requires_human_approval: bool
    tier: int
    action: str  # "allow" | "require_approval" | "deny"
    layer: str  # "layer1_deterministic" | "layer2_sie_decide"
    reasons: list[str]


class Gatekeeper:
    """Enforces Tier 0-3 policy on every tool call and screens untrusted logs."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        sandbox_root: Path | None = None,
        policy_path: Path = DEFAULT_POLICY_PATH,
        audit_log: AuditLog | None = None,
        sie: SentinelSIE | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.sandbox_root = sandbox_root
        self.policy = load_policy(policy_path)
        self.audit_log = audit_log
        self.sie = sie

    def _log(self, *, event_type: str, tier: int, payload: dict[str, Any]) -> None:
        if self.audit_log is not None:
            self.audit_log.append(
                event_type=event_type,
                actor="gatekeeper",
                tier=tier,
                payload=payload,
            )

    def authorize_tool_call(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        in_sandbox: bool = False,
        use_layer2_sie: bool = True,
    ) -> GateDecision:
        """Check a tool call through Layer 1, then Layer 2 (when ambiguous), and log."""
        l1 = evaluate_deterministic(
            tool_name=tool_name,
            arguments=arguments,
            workspace_root=self.workspace_root,
            sandbox_root=self.sandbox_root,
            in_sandbox=in_sandbox,
            policy=self.policy,
        )
        reasons = list(l1.reasons)
        tier = l1.tier
        action = l1.action
        allowed = l1.allowed
        layer = "layer1_deterministic"

        # Layer 2 can only escalate risk (never downgrade a Layer 1 Tier 3 denial).
        if l1.allowed and l1.ambiguous and use_layer2_sie and self.sie is not None:
            l2 = evaluate_layer2_decide(
                tool_name=tool_name,
                arguments=arguments,
                policy=self.policy,
                sie=self.sie,
            )
            reasons.append(l2.reason)
            layer = "layer2_sie_decide"
            if l2.bump_to_tier2:
                tier = max(tier, 2)
                action = "require_approval"
                allowed = False

        decision = GateDecision(
            allowed=allowed,
            blocked=(action == "deny"),
            requires_human_approval=(action == "require_approval"),
            tier=tier,
            action=action,
            layer=layer,
            reasons=reasons,
        )
        self._log(
            event_type="gate_decision",
            tier=decision.tier,
            payload={
                "tool": tool_name,
                "arguments": arguments,
                "in_sandbox": in_sandbox,
                "action": decision.action,
                "layer": decision.layer,
                "reasons": decision.reasons,
            },
        )
        return decision

    def screen_log_text(self, text: str, *, use_sie_guard: bool = True) -> Layer3Outcome:
        """Screen untrusted CI log text before LLM consumption and log the outcome."""
        outcome = screen_untrusted_text(
            text,
            policy=self.policy,
            sie=(self.sie if use_sie_guard else None),
        )
        tier = 3 if outcome.decision == "block" else (2 if outcome.decision == "review" else 0)
        self._log(
            event_type="gate_text_screen",
            tier=tier,
            payload={
                "decision": outcome.decision,
                "guard_verdict": outcome.guard_verdict,
                "guard_categories": outcome.guard_categories,
                "det_rules": [f.rule for f in outcome.deterministic_findings],
                "reason": outcome.reason,
            },
        )
        return outcome
