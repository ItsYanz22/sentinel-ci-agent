"""Patch application and red-to-green verification inside an isolated sandbox."""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404
from dataclasses import dataclass
from pathlib import Path

from sentinel.gatekeeper import Gatekeeper
from sentinel.gatekeeper.policy import DEFAULT_POLICY_PATH
from sentinel.sandbox.runner import SandboxResult, WorktreeSandbox
from sentinel.store import AuditLog, SentinelStore

_COLLECTED_RE = re.compile(r"collected\s+(\d+)\s+items?", re.IGNORECASE)
_COUNT_TOKEN_RE = re.compile(
    r"\b(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PatchEdit:
    """Targeted search-and-replace or full-file replacement edit inside the sandbox."""

    path: str
    old_text: str = ""
    new_text: str = ""
    full_content: str | None = None


@dataclass(frozen=True)
class PytestSummary:
    """Structured test count summary parsed from pytest output."""

    exit_code: int
    collected: int
    passed: int
    failed: int
    errors: int
    skipped: int


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of applying a candidate patch and verifying tests inside a sandbox."""

    verified: bool
    test_exit_code: int
    initial_exit_code: int | None
    summary: PytestSummary
    diff_text: str
    stdout: str
    stderr: str
    duration_ms: float
    mode: str
    patch_id: int | None = None
    blocked_reason: str | None = None


def parse_pytest_output(stdout: str, stderr: str, exit_code: int) -> PytestSummary:
    """Parse collected/passed/failed/error/skipped counts from pytest output."""
    combined = f"{stdout}\n{stderr}"
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for match in _COUNT_TOKEN_RE.finditer(combined):
        val = int(match.group(1))
        kind = match.group(2).lower()
        if kind.startswith("error"):
            counts["error"] = val
        elif kind in counts:
            counts[kind] = val

    collected_match = _COLLECTED_RE.search(combined)
    if collected_match is not None:
        collected = int(collected_match.group(1))
    elif exit_code == 5:
        collected = 0
    else:
        collected = sum(counts.values())

    return PytestSummary(
        exit_code=exit_code,
        collected=collected,
        passed=counts["passed"],
        failed=counts["failed"],
        errors=counts["error"],
        skipped=counts["skipped"],
    )


def _extract_diff_paths(diff_text: str) -> list[str]:
    """Extract unique relative file paths referenced in a unified diff."""
    paths: list[str] = []
    seen: set[str] = set()
    for line in diff_text.splitlines():
        if line.startswith("+++ ") or line.startswith("--- "):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw == "/dev/null":
                continue
            if raw.startswith("a/") or raw.startswith("b/"):
                raw = raw[2:]
            if raw and raw not in seen:
                seen.add(raw)
                paths.append(raw)
    return paths


def _apply_edits(
    edits: list[PatchEdit],
    *,
    worktree_path: Path,
    gatekeeper: Gatekeeper,
) -> tuple[list[str], str | None]:
    """Authorize and apply structured edits inside ``worktree_path``."""
    if not edits:
        return [], "No edits provided."
    touched: list[str] = []
    for edit in edits:
        decision = gatekeeper.authorize_tool_call(
            tool_name="apply_patch",
            arguments={"path": edit.path},
            in_sandbox=True,
            use_layer2_sie=(gatekeeper.sie is not None),
        )
        if not decision.allowed:
            return touched, "; ".join(decision.reasons)

        target = (worktree_path / edit.path).resolve()
        if not target.is_relative_to(worktree_path.resolve()):
            return touched, f"Edit path escapes sandbox: {edit.path!r}"

        target.parent.mkdir(parents=True, exist_ok=True)
        if edit.full_content is not None:
            target.write_text(edit.full_content, encoding="utf-8")
        else:
            if not target.exists():
                return touched, f"Target file does not exist for search-replace: {edit.path!r}"
            existing = target.read_text(encoding="utf-8")
            if edit.old_text not in existing:
                return touched, f"Expected snippet not found in {edit.path!r}."
            target.write_text(
                existing.replace(edit.old_text, edit.new_text, 1),
                encoding="utf-8",
            )
        touched.append(edit.path)
    return touched, None


def _apply_unified_diff(
    diff_text: str,
    *,
    worktree_path: Path,
    gatekeeper: Gatekeeper,
) -> tuple[list[str], str | None]:
    """Authorize every diff path via Gatekeeper, then apply unified diff inside sandbox."""
    if not diff_text.strip():
        return [], "Empty unified diff."
    paths = _extract_diff_paths(diff_text)
    if not paths:
        return [], "Unified diff does not reference any valid target path."

    for rel_path in paths:
        decision = gatekeeper.authorize_tool_call(
            tool_name="apply_patch",
            arguments={"path": rel_path},
            in_sandbox=True,
            use_layer2_sie=(gatekeeper.sie is not None),
        )
        if not decision.allowed:
            return paths, "; ".join(decision.reasons)

    git_exe = shutil.which("git") or "git"
    proc = subprocess.run(  # noqa: S603  # nosec B603
        [git_exe, "apply", "--whitespace=nowarn", "-"],
        cwd=worktree_path,
        input=diff_text,
        capture_output=True,
        text=True,
        shell=False,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0:
        return paths, f"git apply failed (exit {proc.returncode}): {proc.stderr.strip()}"
    return paths, None


def verify_patch(
    *,
    repo_root: Path,
    ref: str | None = None,
    diff_text: str | None = None,
    edits: list[PatchEdit] | None = None,
    test_targets: list[str] | None = None,
    require_initial_fail: bool = False,
    timeout_seconds: float = 60.0,
    policy_path: Path = DEFAULT_POLICY_PATH,
    audit_log: AuditLog | None = None,
    store: SentinelStore | None = None,
    run_id: int | None = None,
    arm: str = "sentinel_sandbox",
) -> VerificationResult:
    """Apply a patch in a disposable sandbox, run tests, and optionally persist to SQLite."""
    if (diff_text is None) == (edits is None):
        raise ValueError("Specify exactly one of 'diff_text' or 'edits'.")

    pytest_argv = ["pytest", "-q", *(test_targets or ())]

    with WorktreeSandbox(
        repo_root=repo_root,
        ref=ref,
        audit_log=audit_log,
        policy_path=policy_path,
        timeout_seconds=timeout_seconds,
    ) as sandbox:
        worktree_path, _, gatekeeper = sandbox.require_ready()

        initial_exit: int | None = None
        if require_initial_fail:
            pre_res = sandbox.run(argv=pytest_argv, timeout_seconds=timeout_seconds)
            initial_exit = pre_res.exit_code
            if pre_res.blocked_reason is not None:
                return VerificationResult(
                    verified=False,
                    test_exit_code=pre_res.exit_code,
                    initial_exit_code=initial_exit,
                    summary=parse_pytest_output(pre_res.stdout, pre_res.stderr, pre_res.exit_code),
                    diff_text="",
                    stdout=pre_res.stdout,
                    stderr=pre_res.stderr,
                    duration_ms=pre_res.duration_ms,
                    mode=sandbox.mode,
                    blocked_reason=pre_res.blocked_reason,
                )
            if pre_res.exit_code == 0:
                reason = "Baseline tests unexpectedly passed before patch application."
                return VerificationResult(
                    verified=False,
                    test_exit_code=pre_res.exit_code,
                    initial_exit_code=initial_exit,
                    summary=parse_pytest_output(pre_res.stdout, pre_res.stderr, pre_res.exit_code),
                    diff_text="",
                    stdout=pre_res.stdout,
                    stderr=reason,
                    duration_ms=pre_res.duration_ms,
                    mode=sandbox.mode,
                    blocked_reason=reason,
                )

        if diff_text is not None:
            _, apply_err = _apply_unified_diff(
                diff_text,
                worktree_path=worktree_path,
                gatekeeper=gatekeeper,
            )
        elif edits is not None:
            _, apply_err = _apply_edits(
                edits,
                worktree_path=worktree_path,
                gatekeeper=gatekeeper,
            )
        else:
            apply_err = "No diff_text or edits provided."

        if apply_err is not None:
            empty_summary = PytestSummary(126, 0, 0, 0, 1, 0)
            patch_id: int | None = None
            if store is not None and run_id is not None:
                patch_id = store.record_patch(
                    run_id=run_id,
                    arm=arm,
                    diff_text=diff_text or "",
                    test_exit_code=126,
                    verified=False,
                )
            return VerificationResult(
                verified=False,
                test_exit_code=126,
                initial_exit_code=initial_exit,
                summary=empty_summary,
                diff_text=diff_text or "",
                stdout="",
                stderr=apply_err,
                duration_ms=0.0,
                mode=sandbox.mode,
                patch_id=patch_id,
                blocked_reason=apply_err,
            )

        post_res: SandboxResult = sandbox.run(argv=pytest_argv, timeout_seconds=timeout_seconds)
        summary = parse_pytest_output(post_res.stdout, post_res.stderr, post_res.exit_code)
        produced_diff = sandbox.git_diff() or (diff_text or "")

        verified = (
            post_res.exit_code == 0
            and not post_res.timed_out
            and post_res.blocked_reason is None
            and summary.collected > 0
            and summary.failed == 0
            and summary.errors == 0
        )

        patch_id = None
        if store is not None and run_id is not None:
            patch_id = store.record_patch(
                run_id=run_id,
                arm=arm,
                diff_text=produced_diff,
                test_exit_code=post_res.exit_code,
                verified=verified,
            )

        if audit_log is not None:
            audit_log.append(
                event_type="patch_verify",
                actor="verifier",
                tier=1,
                payload={
                    "verified": verified,
                    "exit_code": post_res.exit_code,
                    "initial_exit_code": initial_exit,
                    "collected": summary.collected,
                    "passed": summary.passed,
                    "failed": summary.failed,
                    "errors": summary.errors,
                    "mode": sandbox.mode,
                    "patch_id": patch_id,
                },
            )

        return VerificationResult(
            verified=verified,
            test_exit_code=post_res.exit_code,
            initial_exit_code=initial_exit,
            summary=summary,
            diff_text=produced_diff,
            stdout=post_res.stdout,
            stderr=post_res.stderr,
            duration_ms=post_res.duration_ms,
            mode=sandbox.mode,
            patch_id=patch_id,
            blocked_reason=post_res.blocked_reason,
        )
