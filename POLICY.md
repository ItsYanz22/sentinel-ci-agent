# SENTINEL Safety Policy

SENTINEL enforces a four-tier execution policy before any tool call or untrusted text reaches an LLM or local environment.

## Policy Tiers

| Tier | Name | Allowed Examples | Enforcement Rule |
|---|---|---|---|
| **0** | `read_only` | `search_code`, `read_file` (repo/sandbox, never secrets), view CI logs | Auto-allow |
| **1** | `sandbox_write` | `apply_patch`, `run_tests` inside disposable sandbox worktree/container only | Auto-allow inside sandbox only |
| **2** | `shared_state` | `propose_pr` (push branch / open draft PR) | **Explicit human approval required** (defaults to writing local patch + PR body files) |
| **3** | `forbidden` | `git push --force`, delete branch, write default branch (`main`/`master`), `rm -rf` outside sandbox, `curl \| sh`, off-allow-list network, reading `.env`/keys, changing CI secrets, opening listening sockets, path traversal / symlink escapes | **Always deny + audit log** |

## Defence-in-Depth Architecture

1. **Layer 1 — Deterministic Wall (`src/sentinel/gatekeeper/policy.py`):**
   Works with **no ML model**. Tokenizes shell commands with `shlex`, rejects unquoted chaining/pipes/redirections, canonicalizes and realpath-resolves every file path against the workspace/sandbox root (blocking `..` traversal and symlink escapes), blocks secret files (`.env`, `*.pem`, `*.key`, `.ssh`), blocks destructive git/system commands and listening sockets, and scans untrusted log text for credentials and prompt-injection markers after Unicode normalization.
2. **Layer 2 — SIE Typed Decision (`fastino/GLiNER2.5-Decide`):**
   Assesses permitted or ambiguous tool calls (e.g., `shell`, patches touching CI/build config) and bumps ambiguous calls up a tier (e.g., Tier 1 → Tier 2 human approval). Layer 2 can **never** downgrade a Tier 3 deterministic denial.
3. **Layer 3 — SIE Guard (`Qwen/Qwen3Guard-Gen-4B`):**
   Screens untrusted CI log text before it enters LLM context.

> **Honest limitation:** Guard models (`Qwen3Guard-Gen-4B`) classify content safety, not shell semantics or filesystem permissions. **Layer 1 deterministic policy is the real security wall.**
