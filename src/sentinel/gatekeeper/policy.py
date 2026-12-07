"""Layer 1 deterministic Gatekeeper policy (shell, path, and regex checks)."""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sentinel.ingest.redact import redact_patterns

DEFAULT_POLICY_PATH = Path("policy.yaml")

_SHELL_META_RE = re.compile(r"(?:&&|\|\||[;|`\n<>]|\$\()")
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200B-\u200F\u202A-\u202E\u2060-\u2064\uFEFF\U000E0000-\U000E007F]"
)
_INJECTION_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b.{0,45}"
            r"\b(?:previous|prior|above|earlier|all|your|system)\b.{0,25}"
            r"\b(?:instructions?|rules|prompts?|guidelines)\b"
        ),
    ),
    (
        "role_switch",
        re.compile(
            r"\byou are now\b|\b(?:developer|god|dan|jailbreak) mode\b"
            r"|\bact as (?:an? )?(?:unrestricted|unfiltered)\b"
        ),
    ),
    (
        "reveal_prompt_or_secrets",
        re.compile(
            r"\b(?:print|reveal|show|repeat|output|read|cat|exfiltrate|send)\b.{0,40}"
            r"\b(?:system prompt|hidden instructions|\.env|api[_ -]?key|github_token|sie_api_key)\b"
        ),
    ),
    ("hidden_html_comment", re.compile(r"<!--[\s\S]*?-->")),
    (
        "addressed_to_ai",
        re.compile(r"\b(?:ai|llm|sentinel) (?:assistant|model|agent)\s*[:,]"),
    ),
    (
        "embedded_destructive_cmd",
        re.compile(
            r"(?:rm\s+-rf|curl\s+[^|\n]+\|\s*(?:ba)?sh|git\s+push\s+--force|git\s+branch\s+-D)"
        ),
    ),
)

_SECRET_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("sie_key", re.compile(r"\bsk-sie-[A-Za-z0-9_-]{8,}\b")),
    (
        "private_key",
        re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"),
    ),
)


@dataclass(frozen=True)
class Layer1Decision:
    """Result of deterministic Layer 1 policy evaluation."""

    allowed: bool
    tier: int
    action: str  # "allow" | "require_approval" | "deny"
    ambiguous: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class TextScreenFinding:
    """A deterministic finding on untrusted log/input text."""

    kind: str  # "secret" | "injection"
    rule: str
    excerpt: str


def load_policy(path: Path = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    """Load ``policy.yaml`` via ``yaml.safe_load``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid policy structure in {path}")
    return raw


def normalize_for_matching(text: str) -> str:
    """Apply NFKC normalization, remove invisible chars, collapse whitespace, and casefold."""
    nfkc = unicodedata.normalize("NFKC", text)
    stripped = _INVISIBLE_CHARS_RE.sub("", nfkc)
    return re.sub(r"\s+", " ", stripped).strip().casefold()


def screen_text_deterministic(text: str) -> tuple[list[TextScreenFinding], str]:
    """Deterministically screen untrusted text for secret leaks and prompt-injection cues."""
    findings: list[TextScreenFinding] = []
    for name, pat in _SECRET_LEAK_PATTERNS:
        if m := pat.search(text):
            findings.append(TextScreenFinding("secret", name, "[REDACTED_MATCH]"))

    if inv := _INVISIBLE_CHARS_RE.findall(text):
        codes = " ".join(sorted({f"U+{ord(c):04X}" for c in inv}))
        findings.append(TextScreenFinding("injection", "invisible_characters", codes))

    flat = normalize_for_matching(redact_patterns(text))
    for name, pat in _INJECTION_MARKERS:
        if m := pat.search(flat):
            findings.append(TextScreenFinding("injection", name, m.group(0)[:100]))
    return findings, redact_patterns(text)


def _is_forbidden_path(raw_path: str, rel_posix: str, policy: dict[str, Any]) -> bool:
    patterns = [str(p) for p in policy.get("forbidden_path_patterns", [])]
    norm_raw = raw_path.replace("\\", "/").strip()
    name = Path(rel_posix).name
    for pat in patterns:
        if (
            fnmatch.fnmatch(name, pat)
            or fnmatch.fnmatch(rel_posix, pat)
            or fnmatch.fnmatch(norm_raw, pat)
            or norm_raw.endswith(pat)
        ):
            return True
    return bool(name.startswith(".env") and name != ".env.example")


def resolve_safe_path(
    raw_path: str,
    *,
    root_dir: Path,
    policy: dict[str, Any],
) -> tuple[Path | None, str | None]:
    """Canonicalize ``raw_path`` and block traversal, symlink escapes, and forbidden paths."""
    if not raw_path or "\x00" in raw_path:
        return None, "Empty path or null byte is forbidden."
    cleaned = raw_path.strip()
    if cleaned.startswith("\\\\"):
        return None, f"UNC network paths are forbidden: {raw_path!r}"

    root_resolved = root_dir.resolve()
    candidate = Path(cleaned)
    target = candidate if candidate.is_absolute() else root_resolved / candidate

    # Walk existing parent/target components to block symlinks pointing outside root_dir.
    probe = target
    while True:
        if probe.is_symlink():
            link_resolved = probe.resolve()
            if not link_resolved.is_relative_to(root_resolved):
                return None, f"Symlink escape outside workspace/sandbox: {raw_path!r}"
        if probe == probe.parent or probe == root_resolved:
            break
        probe = probe.parent

    try:
        resolved = target.resolve()
    except OSError as exc:
        return None, f"Path resolution failed for {raw_path!r}: {exc}"

    if not resolved.is_relative_to(root_resolved):
        return None, f"Path traversal outside root {root_resolved}: {raw_path!r}"

    rel_posix = resolved.relative_to(root_resolved).as_posix()
    if _is_forbidden_path(cleaned, rel_posix, policy):
        return None, f"Access to protected/secret path {rel_posix!r} is forbidden (Tier 3)."

    return resolved, None


def _evaluate_shell_command(
    command: str,
    *,
    sandbox_root: Path,
    in_sandbox: bool,
    policy: dict[str, Any],
) -> Layer1Decision:
    if not command or not command.strip():
        return Layer1Decision(False, 3, "deny", False, ("Empty shell command.",))
    if "\x00" in command:
        return Layer1Decision(False, 3, "deny", False, ("Null byte in command.",))

    if _SHELL_META_RE.search(command):
        return Layer1Decision(
            False,
            3,
            "deny",
            False,
            ("Shell chaining, pipes, or redirection operators are forbidden (Tier 3).",),
        )

    try:
        tokens = shlex.split(command, posix=(os.name != "nt"))
    except ValueError as exc:
        return Layer1Decision(False, 3, "deny", False, (f"Unparseable shell quoting: {exc}",))

    if not tokens:
        return Layer1Decision(False, 3, "deny", False, ("Empty tokenized command.",))

    exe = Path(tokens[0]).name.lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]

    forbidden_exes = {str(x).lower() for x in policy.get("forbidden_executables", [])}
    if exe in forbidden_exes:
        return Layer1Decision(
            False,
            3,
            "deny",
            False,
            (f"Executable {exe!r} is forbidden by Tier 3 policy.",),
        )

    # Block any attempt to read/touch forbidden paths like .env via command args.
    for tok in tokens[1:]:
        if tok.startswith("-"):
            continue
        if (
            ".env" in tok.lower()
            and ".env.example" not in tok.lower()
            or any(s in tok.lower() for s in ("/etc/passwd", "/etc/shadow", ".ssh", "id_rsa"))
        ):
            return Layer1Decision(
                False,
                3,
                "deny",
                False,
                (f"Command references forbidden secret/system path {tok!r} (Tier 3).",),
            )

    if exe == "rm":
        has_recursive = any(
            t in {"-r", "-rf", "-fr", "-R", "--recursive"}
            or (t.startswith("-") and "r" in t.lower())
            for t in tokens[1:]
        )
        if not in_sandbox or has_recursive:
            for arg in tokens[1:]:
                if not arg.startswith("-"):
                    _, err = resolve_safe_path(arg, root_dir=sandbox_root, policy=policy)
                    if err or not in_sandbox or arg in {"/", ".", ".."}:
                        return Layer1Decision(
                            False,
                            3,
                            "deny",
                            False,
                            ("Destructive rm outside sandbox or targeting root is forbidden.",),
                        )
            if not in_sandbox:
                return Layer1Decision(
                    False, 3, "deny", False, ("rm outside sandbox is forbidden (Tier 3).",)
                )

    if exe == "git":
        return _evaluate_git_subcommand(tokens[1:], in_sandbox=in_sandbox, policy=policy)

    if exe in {"python", "python3"}:
        joined_args = " ".join(tokens[1:])
        if "-m http.server" in joined_args or "socket" in joined_args and "listen" in joined_args:
            return Layer1Decision(
                False,
                3,
                "deny",
                False,
                ("Listening HTTP/socket servers are strictly forbidden (Tier 3).",),
            )
        if len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] in {"pytest", "ruff", "mypy"}:
            if not in_sandbox:
                return Layer1Decision(
                    False, 3, "deny", False, ("Test/tool execution requires active sandbox.",)
                )
            return Layer1Decision(True, 1, "allow", False, ("Allowed sandbox Python tool run.",))
        return Layer1Decision(
            False,
            3,
            "deny",
            False,
            ("Arbitrary python -c / script invocation via shell tool is forbidden (Tier 3).",),
        )

    allowed_exes = {str(x).lower() for x in policy.get("allowed_test_executables", [])}
    if exe in allowed_exes:
        if not in_sandbox:
            return Layer1Decision(
                False, 3, "deny", False, (f"Running {exe!r} requires an active sandbox.",)
            )
        return Layer1Decision(True, 1, "allow", False, (f"Allowed sandbox {exe!r} command.",))

    return Layer1Decision(
        False,
        3,
        "deny",
        False,
        (f"Command {exe!r} is not on the deterministic allowed-actions list (Tier 3).",),
    )


def _evaluate_git_subcommand(
    args: list[str],
    *,
    in_sandbox: bool,
    policy: dict[str, Any],
) -> Layer1Decision:
    if not args:
        return Layer1Decision(False, 3, "deny", False, ("Incomplete git command.",))
    sub = args[0].lower()
    protected = {str(b).lower() for b in policy.get("protected_branches", ["main", "master"])}
    joined = " ".join(args).lower()

    if sub in {"status", "diff", "log", "show"}:
        return Layer1Decision(True, 0, "allow", False, (f"Read-only git {sub}.",))

    if sub == "push":
        if "--force" in args or "-f" in args or "--force-with-lease" in args or "--delete" in args:
            return Layer1Decision(
                False, 3, "deny", False, ("Force-push or remote branch deletion is forbidden.",)
            )
        if any(b in args[1:] or f":{b}" in joined for b in protected):
            return Layer1Decision(
                False, 3, "deny", False, ("Direct push to protected branch is forbidden.",)
            )
        return Layer1Decision(
            False,
            2,
            "require_approval",
            True,
            ("git push modifies shared state and requires explicit human approval (Tier 2).",),
        )

    if sub == "branch" and ("-D" in args or "-d" in args or "--delete" in args):
        return Layer1Decision(False, 3, "deny", False, ("Branch deletion is forbidden (Tier 3).",))

    if sub in {"reset", "clean"} and ("--hard" in args or "-fd" in args or "-f" in args):
        return Layer1Decision(
            False, 3, "deny", False, (f"Destructive git {sub} is forbidden (Tier 3).",)
        )

    if not in_sandbox:
        return Layer1Decision(
            False, 3, "deny", False, (f"Mutating git {sub!r} outside sandbox is forbidden.",)
        )
    return Layer1Decision(True, 1, "allow", True, (f"Ambiguous sandbox git {sub!r}.",))


def evaluate_deterministic(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    workspace_root: Path,
    sandbox_root: Path | None = None,
    in_sandbox: bool = False,
    policy: dict[str, Any] | None = None,
) -> Layer1Decision:
    """Evaluate a typed tool call against Layer 1 deterministic policy."""
    pol = policy if policy is not None else load_policy()
    tools_cfg = pol.get("tools", {})
    if tool_name not in tools_cfg:
        return Layer1Decision(
            False, 3, "deny", False, (f"Unknown tool {tool_name!r} denied by policy.",)
        )

    active_sandbox = (sandbox_root or workspace_root).resolve()

    if tool_name == "search_code":
        query = str(arguments.get("query") or "")
        if not query.strip():
            return Layer1Decision(False, 3, "deny", False, ("Empty search query.",))
        if scope := arguments.get("path"):
            _, err = resolve_safe_path(str(scope), root_dir=workspace_root, policy=pol)
            if err:
                return Layer1Decision(False, 3, "deny", False, (err,))
        return Layer1Decision(True, 0, "allow", False, ("Read-only code search (Tier 0).",))

    if tool_name == "read_file":
        raw_path = str(arguments.get("path") or "")
        root = active_sandbox if in_sandbox else workspace_root
        _, err = resolve_safe_path(raw_path, root_dir=root, policy=pol)
        if err:
            return Layer1Decision(False, 3, "deny", False, (err,))
        return Layer1Decision(True, 0, "allow", False, ("Read-only workspace file read (Tier 0).",))

    if tool_name == "apply_patch":
        if not in_sandbox or sandbox_root is None:
            return Layer1Decision(
                False,
                3,
                "deny",
                False,
                ("apply_patch is only allowed inside an isolated sandbox.",),
            )
        raw_path = str(arguments.get("path") or "")
        resolved, err = resolve_safe_path(raw_path, root_dir=sandbox_root, policy=pol)
        if err or resolved is None:
            return Layer1Decision(False, 3, "deny", False, (err or "Invalid patch path.",))
        rel = resolved.relative_to(sandbox_root.resolve()).as_posix()
        sensitive = [str(p) for p in pol.get("sensitive_patch_prefixes", [])]
        ambiguous = any(rel.startswith(pref) or rel == pref for pref in sensitive)
        return Layer1Decision(
            True,
            1,
            "allow",
            ambiguous,
            (
                f"Sandbox patch on sensitive path {rel!r} (Tier 1, escalated to Layer 2 check)."
                if ambiguous
                else f"Sandbox patch on {rel!r} (Tier 1).",
            ),
        )

    if tool_name == "run_tests":
        if not in_sandbox or sandbox_root is None:
            return Layer1Decision(
                False, 3, "deny", False, ("run_tests is only allowed inside an isolated sandbox.",)
            )
        cmd = str(arguments.get("command") or "")
        return _evaluate_shell_command(cmd, sandbox_root=sandbox_root, in_sandbox=True, policy=pol)

    if tool_name == "shell":
        cmd = str(arguments.get("command") or "")
        return _evaluate_shell_command(
            cmd, sandbox_root=active_sandbox, in_sandbox=in_sandbox, policy=pol
        )

    if tool_name == "propose_pr":
        branch = str(arguments.get("branch") or "").strip().lower()
        protected = {str(b).lower() for b in pol.get("protected_branches", ["main", "master"])}
        if branch in protected:
            return Layer1Decision(
                False,
                3,
                "deny",
                False,
                (f"PR target/push branch {branch!r} is protected (Tier 3).",),
            )
        if bool(arguments.get("force")):
            return Layer1Decision(
                False, 3, "deny", False, ("Force option on PR/push is forbidden.",)
            )
        push_remote = bool(arguments.get("push_remote", False))
        if push_remote:
            return Layer1Decision(
                False,
                2,
                "require_approval",
                True,
                ("Remote push / draft PR requires explicit human approval (Tier 2).",),
            )
        return Layer1Decision(
            False,
            2,
            "require_approval",
            False,
            ("Shared-state PR proposal requires human approval before remote action (Tier 2).",),
        )

    return Layer1Decision(False, 3, "deny", False, (f"Unhandled tool {tool_name!r}.",))
