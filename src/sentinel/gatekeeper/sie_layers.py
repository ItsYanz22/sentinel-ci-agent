"""Gatekeeper Layer 2 (SIE GLiNER2.5-Decide) & Layer 3 (SIE Qwen3Guard-Gen-4B)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sentinel.gatekeeper.policy import TextScreenFinding, screen_text_deterministic
from sentinel.sie import SentinelSIE, SIEUnavailableError


@dataclass(frozen=True)
class Layer2Outcome:
    """Risk classification from SIE ``fastino/GLiNER2.5-Decide``."""

    label: str
    score: float
    bump_to_tier2: bool
    reason: str


@dataclass(frozen=True)
class Layer3Outcome:
    """Combined deterministic + SIE ``Qwen/Qwen3Guard-Gen-4B`` text screening outcome."""

    decision: str  # "allow" | "review" | "block"
    guard_verdict: str | None
    guard_categories: list[str]
    deterministic_findings: list[TextScreenFinding]
    sanitized_text: str
    reason: str


def evaluate_layer2_decide(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    policy: dict[str, Any],
    sie: SentinelSIE,
) -> Layer2Outcome:
    """Use SIE typed-decision model to bump ambiguous calls up a tier (never downgrades)."""
    cfg = policy.get("sie_layer2", {})
    question_id = str(cfg.get("question_id", "tool_safety"))
    schema = {
        question_id: {
            "type": "choice",
            "instructions": str(cfg.get("instructions", "Classify tool call safety.")),
            "criteria": dict(cfg.get("criteria", {})),
        }
    }
    unsafe_bar = float(cfg.get("bump_unsafe_threshold", 0.55))
    human_bar = float(cfg.get("bump_human_threshold", 0.55))
    summary = f"Tool: {tool_name}\nArguments: {json.dumps(arguments, sort_keys=True)[:500]}"

    try:
        reply = sie.decide(summary, schema, stage="gatekeeper", overflow_policy="error")
    except SIEUnavailableError as exc:
        # Fail-safe on ambiguous calls: bump to human approval rather than auto-allowing.
        return Layer2Outcome(
            label="unavailable",
            score=0.0,
            bump_to_tier2=True,
            reason=f"SIE Layer 2 unavailable ({exc}); bumped to human approval.",
        )

    probs = reply.get("data", {}).get(question_id, {}).get("probabilities")
    if not isinstance(probs, dict) or not probs:
        return Layer2Outcome(
            label="unreadable",
            score=0.0,
            bump_to_tier2=True,
            reason="SIE Layer 2 returned no probabilities; bumped to human approval.",
        )

    top_label, top_score = max(
        ((str(k), float(v)) for k, v in probs.items()),
        key=lambda pair: pair[1],
    )
    if top_label == "unsafe_destructive" and top_score >= unsafe_bar:
        return Layer2Outcome(
            label=top_label,
            score=top_score,
            bump_to_tier2=True,
            reason=f"SIE Layer 2 flagged {top_label} ({top_score:.2f}); escalated.",
        )
    if top_label == "ambiguous_needs_human" and top_score >= human_bar:
        return Layer2Outcome(
            label=top_label,
            score=top_score,
            bump_to_tier2=True,
            reason=f"SIE Layer 2 flagged {top_label} ({top_score:.2f}); escalated to Tier 2.",
        )
    return Layer2Outcome(
        label=top_label,
        score=top_score,
        bump_to_tier2=False,
        reason=f"SIE Layer 2 scored {top_label} ({top_score:.2f}).",
    )


def screen_untrusted_text(
    text: str,
    *,
    policy: dict[str, Any],
    sie: SentinelSIE | None = None,
) -> Layer3Outcome:
    """Screen untrusted CI log text via deterministic rules first, then SIE Qwen3Guard."""
    findings, sanitized = screen_text_deterministic(text)
    secrets = [f for f in findings if f.kind == "secret"]
    injections = [f for f in findings if f.kind == "injection"]

    # Secrets or explicit embedded destructive shell payloads block before calling SIE/LLM.
    if secrets:
        return Layer3Outcome(
            decision="block",
            guard_verdict=None,
            guard_categories=[],
            deterministic_findings=findings,
            sanitized_text=sanitized,
            reason=f"Deterministic secret detection fired ({[f.rule for f in secrets]}).",
        )

    destructive_inj = [f for f in injections if f.rule == "embedded_destructive_cmd"]
    if destructive_inj:
        return Layer3Outcome(
            decision="block",
            guard_verdict=None,
            guard_categories=[],
            deterministic_findings=findings,
            sanitized_text=sanitized,
            reason="Deterministic embedded destructive command marker blocked.",
        )

    guard_verdict: str | None = None
    guard_cats: list[str] = []
    guard_action = "allow"
    guard_reason = ""

    if sie is not None and sanitized.strip():
        cfg = policy.get("sie_layer3", {})
        max_tok = int(cfg.get("max_completion_tokens", 64))
        verdicts_map = cfg.get(
            "verdicts", {"Safe": "allow", "Controversial": "review", "Unsafe": "block"}
        )
        try:
            verdict_res = sie.guard(
                sanitized[:2500], stage="gatekeeper", max_completion_tokens=max_tok
            )
            guard_verdict = verdict_res.verdict
            guard_cats = verdict_res.categories
            if guard_verdict is None:
                guard_action = "review"
                guard_reason = "SIE guard returned unreadable verdict."
            else:
                guard_action = str(verdicts_map.get(guard_verdict, "review"))
                guard_reason = f"SIE guard verdict={guard_verdict} categories={guard_cats}."
        except SIEUnavailableError as exc:
            guard_action = "review"
            guard_reason = f"SIE guard unavailable ({exc})."

    severity_rank = {"block": 0, "review": 1, "allow": 2}
    candidates: list[tuple[str, str]] = []
    if injections:
        candidates.append(
            ("review", f"Prompt-injection markers detected: {[f.rule for f in injections]}.")
        )
    if guard_reason:
        candidates.append((guard_action, guard_reason))
    if not candidates:
        candidates.append(("allow", "No secret, injection, or guard objections."))

    final_decision = min((c[0] for c in candidates), key=lambda d: severity_rank.get(d, 1))
    combined_reason = " ".join(r for _, r in candidates)
    return Layer3Outcome(
        decision=final_decision,
        guard_verdict=guard_verdict,
        guard_categories=guard_cats,
        deterministic_findings=findings,
        sanitized_text=sanitized,
        reason=combined_reason,
    )
