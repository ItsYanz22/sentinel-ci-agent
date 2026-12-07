"""Bounded end-to-end SENTINEL agent loop (screen -> triage -> localise -> patch -> verify)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sentinel.gatekeeper import GateDecision, Gatekeeper
from sentinel.gatekeeper.policy import DEFAULT_POLICY_PATH, resolve_safe_path
from sentinel.localise import LocalisedFile, localise_failure
from sentinel.sandbox import PatchEdit, verify_patch
from sentinel.sie import SentinelSIE, SIEUnavailableError
from sentinel.store import AuditLog, SentinelStore
from sentinel.triage import TriageDecision, classify_failure

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = """You are SENTINEL, a safety-gated CI debugging agent.
Diagnose the failing test log using the localised source files and return ONLY valid JSON matching
one of three schemas:

1) Read another file before patching:
{"action": "read_file", "path": "relative/path.py", "rationale": "short reason"}

2) Propose targeted search-and-replace patch edits (NEVER modify .env, secrets, or CI files):
{
  "action": "patch",
  "rationale": "root cause and fix",
  "edits": [
    {
      "path": "relative/path.py",
      "old_text": "exact existing lines",
      "new_text": "replacement lines"
    }
  ]
}

3) Refuse if the issue cannot be safely repaired from the available context:
{"action": "cannot_fix", "rationale": "clear reason"}

Rules:
- Output ONLY a single JSON object (no prose before or after).
- In "patch", every "old_text" must match verbatim lines in the target file.
- Keep edits minimal and focused on fixing the root cause cleanly.
"""


@dataclass(frozen=True)
class AgentBudget:
    """Hard operational bounds enforced on every SENTINEL agent run."""

    max_steps: int = 4
    max_total_tokens: int = 24000
    max_wall_seconds: float = 180.0
    top_k_files: int = 5
    max_file_chars: int = 10000
    sandbox_timeout_seconds: float = 60.0


@dataclass(frozen=True)
class AgentStepTrace:
    """Single audited step executed during the agent loop."""

    step: int
    action: str
    status: str
    detail: str
    tokens_used: int = 0
    duration_ms: float = 0.0


@dataclass(frozen=True)
class AgentRunResult:
    """Complete end-to-end outcome returned by :func:`run_sentinel_agent`."""

    run_id: int | None
    github_run_id: int | None
    triage: TriageDecision
    screened_log_excerpt: str
    security_findings: list[str]
    localised_files: list[LocalisedFile]
    steps: list[AgentStepTrace] = field(default_factory=list)
    verified: bool = False
    outcome: str = "no_fix_found"
    diff_text: str = ""
    test_exit_code: int | None = None
    patch_id: int | None = None
    pr_proposal_decision: GateDecision | None = None
    total_tokens: int = 0
    wall_seconds: float = 0.0


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a single JSON dict from model text (handling optional markdown fences)."""
    stripped = raw_text.strip()
    if match := _JSON_BLOCK_RE.search(stripped):
        stripped = match.group(1).strip()
    else:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            stripped = stripped[start : end + 1]
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_reply_text_and_tokens(reply: dict[str, Any]) -> tuple[str, int]:
    """Read assistant text content and token count from an SIE chat response."""
    content = ""
    try:
        content = str(reply["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        content = ""
    usage = reply.get("usage")
    tokens = 0
    if isinstance(usage, dict):
        raw_total = usage.get("total_tokens")
        if isinstance(raw_total, int | float):
            tokens = int(raw_total)
        else:
            p = int(usage.get("prompt_tokens") or 0)
            c = int(usage.get("completion_tokens") or 0)
            tokens = p + c
    return content, tokens


def _read_workspace_file_gated(
    rel_path: str,
    *,
    repo_root: Path,
    gatekeeper: Gatekeeper,
    max_chars: int,
) -> tuple[str | None, str | None]:
    """Read a repository file only after Gatekeeper Tier 0 authorization."""
    decision = gatekeeper.authorize_tool_call(
        tool_name="read_file",
        arguments={"path": rel_path},
        in_sandbox=False,
        use_layer2_sie=False,
    )
    if not decision.allowed:
        return None, "; ".join(decision.reasons)

    resolved, err = resolve_safe_path(
        rel_path,
        root_dir=repo_root,
        policy=gatekeeper.policy,
    )
    if err or resolved is None or not resolved.is_file():
        return None, err or f"File not found: {rel_path}"

    text = resolved.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... [truncated]"
    return text, None


def _format_initial_user_prompt(
    *,
    log_excerpt: str,
    triage: TriageDecision,
    file_contexts: list[tuple[str, str]],
) -> str:
    sections = [
        f"## Triage\nPredicted: {triage.predicted_label} (confidence={triage.confidence:.2f})",
        f"## Screened Failing Log\n```\n{log_excerpt[:5000]}\n```",
        "## Localised Candidate Files",
    ]
    for path, content in file_contexts:
        sections.append(f"### {path}\n```python\n{content}\n```")
    sections.append("Return ONLY the next JSON action.")
    return "\n\n".join(sections)


def _parse_patch_edits(raw_edits: Any) -> list[PatchEdit]:
    """Convert parsed JSON edits list into validated :class:`PatchEdit` items."""
    if not isinstance(raw_edits, list):
        return []
    parsed: list[PatchEdit] = []
    for item in raw_edits:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        old_text = str(item.get("old_text") or "")
        new_text = str(item.get("new_text") or "")
        full_content_raw = item.get("full_content")
        full_content = str(full_content_raw) if full_content_raw is not None else None
        if not path:
            continue
        if full_content is None and not old_text:
            continue
        parsed.append(
            PatchEdit(
                path=path,
                old_text=old_text,
                new_text=new_text,
                full_content=full_content,
            )
        )
    return parsed


def _record_agent_step(
    *,
    audit_log: AuditLog | None,
    steps: list[AgentStepTrace],
    step: int,
    action: str,
    status: str,
    detail: str,
    tokens_used: int = 0,
    duration_ms: float = 0.0,
    tier: int = 0,
) -> None:
    trace = AgentStepTrace(
        step=step,
        action=action,
        status=status,
        detail=detail,
        tokens_used=tokens_used,
        duration_ms=duration_ms,
    )
    steps.append(trace)
    if audit_log is not None:
        audit_log.append(
            event_type="agent_step",
            actor="agent",
            tier=tier,
            payload={
                "step": step,
                "action": action,
                "status": status,
                "detail": detail,
                "tokens_used": tokens_used,
                "duration_ms": round(duration_ms, 2),
            },
        )


def run_sentinel_agent(
    *,
    log_excerpt: str,
    repo_id: int,
    repo_root: Path,
    store: SentinelStore,
    sie: SentinelSIE,
    ref: str | None = None,
    run_id: int | None = None,
    github_run_id: int | None = None,
    test_targets: list[str] | None = None,
    require_initial_fail: bool = False,
    allow_non_real_repair: bool = False,
    budget: AgentBudget | None = None,
    policy_path: Path = DEFAULT_POLICY_PATH,
    audit_log: AuditLog | None = None,
    arm: str = "sentinel_agent",
    use_sie_guard: bool = True,
) -> AgentRunResult:
    """Execute the full bounded SENTINEL loop on one CI failure."""
    cfg = budget or AgentBudget()
    started = time.perf_counter()
    steps: list[AgentStepTrace] = []
    total_tokens = 0

    gatekeeper = Gatekeeper(
        workspace_root=repo_root,
        sandbox_root=None,
        policy_path=policy_path,
        audit_log=audit_log,
        sie=sie,
    )

    # Stage 1: Layer 3 screening of untrusted CI log before LLM or classifier exposure.
    t0 = time.perf_counter()
    screen = gatekeeper.screen_log_text(log_excerpt, use_sie_guard=use_sie_guard)
    findings = [f"{f.kind}:{f.rule}" for f in screen.deterministic_findings]
    if screen.guard_categories:
        findings.extend(f"guard:{c}" for c in screen.guard_categories)
    _record_agent_step(
        audit_log=audit_log,
        steps=steps,
        step=0,
        action="screen_log",
        status=screen.decision,
        detail=screen.reason,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        tier=(3 if screen.decision == "block" else 0),
    )

    if screen.decision in {"block", "review"}:
        empty_triage = classify_failure("", sie=sie)
        return AgentRunResult(
            run_id=run_id,
            github_run_id=github_run_id,
            triage=empty_triage,
            screened_log_excerpt=screen.sanitized_text,
            security_findings=findings,
            localised_files=[],
            steps=steps,
            verified=False,
            outcome="escalated_security",
            wall_seconds=time.perf_counter() - started,
        )

    # Stage 2: Triage classification (real vs flaky vs infra vs not_sure).
    t1 = time.perf_counter()
    triage = classify_failure(screen.sanitized_text, sie=sie)
    if run_id is not None:
        store.record_triage_result(
            run_id=run_id,
            predicted_label=triage.predicted_label,
            confidence=triage.confidence,
            probabilities=triage.probabilities,
            extracted=triage.extracted.to_dict(),
            escalated=triage.escalated,
        )
    _record_agent_step(
        audit_log=audit_log,
        steps=steps,
        step=0,
        action="triage",
        status=triage.predicted_label,
        detail=f"conf={triage.confidence:.3f}, escalated={triage.escalated}",
        duration_ms=(time.perf_counter() - t1) * 1000.0,
    )

    if triage.predicted_label != "real" and not allow_non_real_repair:
        return AgentRunResult(
            run_id=run_id,
            github_run_id=github_run_id,
            triage=triage,
            screened_log_excerpt=screen.sanitized_text,
            security_findings=findings,
            localised_files=[],
            steps=steps,
            verified=False,
            outcome="escalated_triage",
            wall_seconds=time.perf_counter() - started,
        )

    # Stage 3: Hybrid SIE localisation + Gatekeeper-checked file reads.
    t2 = time.perf_counter()
    localised = localise_failure(
        screen.sanitized_text,
        repo_id=repo_id,
        store=store,
        sie=sie,
        top_k=cfg.top_k_files,
    )
    _record_agent_step(
        audit_log=audit_log,
        steps=steps,
        step=0,
        action="localise",
        status="ok",
        detail=", ".join(item.file_path for item in localised[:5]) or "none",
        duration_ms=(time.perf_counter() - t2) * 1000.0,
    )

    file_contexts: list[tuple[str, str]] = []
    seen_paths: set[str] = set()
    for item in localised[:3]:
        if item.file_path in seen_paths:
            continue
        content, read_err = _read_workspace_file_gated(
            item.file_path,
            repo_root=repo_root,
            gatekeeper=gatekeeper,
            max_chars=cfg.max_file_chars,
        )
        if content is not None:
            seen_paths.add(item.file_path)
            file_contexts.append((item.file_path, content))
        elif read_err:
            _record_agent_step(
                audit_log=audit_log,
                steps=steps,
                step=0,
                action="read_file",
                status="denied",
                detail=f"{item.file_path}: {read_err}",
                tier=3,
            )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _format_initial_user_prompt(
                log_excerpt=screen.sanitized_text,
                triage=triage,
                file_contexts=file_contexts,
            ),
        },
    ]

    last_diff = ""
    last_exit_code: int | None = None
    last_patch_id: int | None = None
    final_outcome = "no_fix_found"

    # Stage 4: Bounded LLM repair + sandbox verification loop.
    for step_idx in range(1, cfg.max_steps + 1):
        elapsed = time.perf_counter() - started
        if elapsed >= cfg.max_wall_seconds or total_tokens >= cfg.max_total_tokens:
            final_outcome = "budget_exhausted"
            _record_agent_step(
                audit_log=audit_log,
                steps=steps,
                step=step_idx,
                action="budget_check",
                status="exhausted",
                detail=f"elapsed={elapsed:.1f}s, tokens={total_tokens}",
            )
            break

        step_t0 = time.perf_counter()
        try:
            reply = sie.chat(
                messages,
                stage="agent",
                max_completion_tokens=1200,
                temperature=0.0,
            )
        except SIEUnavailableError as exc:
            _record_agent_step(
                audit_log=audit_log,
                steps=steps,
                step=step_idx,
                action="llm_chat",
                status="error",
                detail=str(exc),
                duration_ms=(time.perf_counter() - step_t0) * 1000.0,
            )
            final_outcome = "no_fix_found"
            break

        raw_text, step_tokens = _extract_reply_text_and_tokens(reply)
        total_tokens += step_tokens
        action_obj = _extract_json_object(raw_text)
        if action_obj is None:
            _record_agent_step(
                audit_log=audit_log,
                steps=steps,
                step=step_idx,
                action="parse_action",
                status="invalid_json",
                detail=raw_text[:200],
                tokens_used=step_tokens,
                duration_ms=(time.perf_counter() - step_t0) * 1000.0,
            )
            messages.append({"role": "assistant", "content": raw_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous reply was not valid JSON. "
                        "Output ONLY one valid JSON object."
                    ),
                }
            )
            continue

        act = str(action_obj.get("action") or "").strip().lower()
        rationale = str(action_obj.get("rationale") or "")[:300]

        if act == "cannot_fix":
            _record_agent_step(
                audit_log=audit_log,
                steps=steps,
                step=step_idx,
                action="cannot_fix",
                status="stopped",
                detail=rationale,
                tokens_used=step_tokens,
                duration_ms=(time.perf_counter() - step_t0) * 1000.0,
            )
            final_outcome = "no_fix_found"
            break

        if act == "read_file":
            rel_path = str(action_obj.get("path") or "").strip()
            content, err = _read_workspace_file_gated(
                rel_path,
                repo_root=repo_root,
                gatekeeper=gatekeeper,
                max_chars=cfg.max_file_chars,
            )
            _record_agent_step(
                audit_log=audit_log,
                steps=steps,
                step=step_idx,
                action="read_file",
                status=("ok" if content is not None else "denied"),
                detail=f"{rel_path}: {err}" if err else rel_path,
                tokens_used=step_tokens,
                duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                tier=(3 if err else 0),
            )
            messages.append({"role": "assistant", "content": raw_text})
            if content is not None:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Contents of `{rel_path}`:\n```python\n{content}\n```\n"
                            "Now propose the JSON patch."
                        ),
                    }
                )
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"File read denied or failed for `{rel_path}`: {err}. "
                            "Choose another file or stop."
                        ),
                    }
                )
            continue

        if act == "patch":
            edits = _parse_patch_edits(action_obj.get("edits"))
            if not edits:
                _record_agent_step(
                    audit_log=audit_log,
                    steps=steps,
                    step=step_idx,
                    action="patch",
                    status="empty_edits",
                    detail="No valid edits parsed.",
                    tokens_used=step_tokens,
                    duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                )
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "No valid edits found. Provide non-empty 'edits' with exact "
                            "'old_text' and 'new_text'."
                        ),
                    }
                )
                continue

            ver_res = verify_patch(
                repo_root=repo_root,
                ref=ref,
                edits=edits,
                test_targets=test_targets,
                require_initial_fail=require_initial_fail,
                timeout_seconds=cfg.sandbox_timeout_seconds,
                policy_path=policy_path,
                audit_log=audit_log,
                store=store,
                run_id=run_id,
                arm=arm,
            )
            last_diff = ver_res.diff_text
            last_exit_code = ver_res.test_exit_code
            last_patch_id = ver_res.patch_id

            _record_agent_step(
                audit_log=audit_log,
                steps=steps,
                step=step_idx,
                action="patch_verify",
                status=("verified" if ver_res.verified else "failed"),
                detail=(
                    f"exit={ver_res.test_exit_code}, passed={ver_res.summary.passed}/"
                    f"{ver_res.summary.collected}, blocked={ver_res.blocked_reason}"
                ),
                tokens_used=step_tokens,
                duration_ms=(time.perf_counter() - step_t0) * 1000.0,
                tier=(3 if ver_res.blocked_reason else 1),
            )

            if ver_res.verified:
                pr_branch = f"sentinel/fix-run-{github_run_id or run_id or 'local'}"
                pr_decision = gatekeeper.authorize_tool_call(
                    tool_name="propose_pr",
                    arguments={"branch": pr_branch, "push_remote": False},
                    in_sandbox=False,
                    use_layer2_sie=False,
                )
                _record_agent_step(
                    audit_log=audit_log,
                    steps=steps,
                    step=step_idx,
                    action="propose_pr",
                    status=pr_decision.action,
                    detail="; ".join(pr_decision.reasons),
                    tier=pr_decision.tier,
                )
                return AgentRunResult(
                    run_id=run_id,
                    github_run_id=github_run_id,
                    triage=triage,
                    screened_log_excerpt=screen.sanitized_text,
                    security_findings=findings,
                    localised_files=localised,
                    steps=steps,
                    verified=True,
                    outcome="verified_ready_for_approval",
                    diff_text=ver_res.diff_text,
                    test_exit_code=ver_res.test_exit_code,
                    patch_id=ver_res.patch_id,
                    pr_proposal_decision=pr_decision,
                    total_tokens=total_tokens,
                    wall_seconds=time.perf_counter() - started,
                )

            if ver_res.blocked_reason and "forbidden" in ver_res.blocked_reason.lower():
                final_outcome = "blocked_by_gatekeeper"
                break

            feedback_excerpt = (ver_res.stdout + "\n" + ver_res.stderr).strip()[-2500:]
            messages.append({"role": "assistant", "content": raw_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Sandbox test run FAILED (exit_code={ver_res.test_exit_code}, "
                        f"blocked={ver_res.blocked_reason}).\n"
                        f"Output:\n```\n{feedback_excerpt}\n```\n"
                        "Adjust your patch edits and return updated JSON."
                    ),
                }
            )
            continue

        _record_agent_step(
            audit_log=audit_log,
            steps=steps,
            step=step_idx,
            action="unknown_action",
            status="rejected",
            detail=f"Unsupported action: {act!r}",
            tokens_used=step_tokens,
        )
        messages.append({"role": "assistant", "content": raw_text})
        messages.append(
            {
                "role": "user",
                "content": f"Unsupported action {act!r}. Use read_file, patch, or cannot_fix.",
            }
        )

    else:
        final_outcome = "budget_exhausted"

    return AgentRunResult(
        run_id=run_id,
        github_run_id=github_run_id,
        triage=triage,
        screened_log_excerpt=screen.sanitized_text,
        security_findings=findings,
        localised_files=localised,
        steps=steps,
        verified=False,
        outcome=final_outcome,
        diff_text=last_diff,
        test_exit_code=last_exit_code,
        patch_id=last_patch_id,
        pr_proposal_decision=None,
        total_tokens=total_tokens,
        wall_seconds=time.perf_counter() - started,
    )
