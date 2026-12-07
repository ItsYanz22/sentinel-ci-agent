**Workflow:** A maintainer of a 92.5k-LOC open-source repository hand-triages red CI runs daily (*flaky, infra, or real regression?*), localises the faulty module, writes a fix, verifies tests pass, and guards against risky agent tool calls.  
**Input:** Real failed GitHub Actions runs (logs, commit SHAs, fix commit diffs) from **`pytest-dev/pytest`** pinned at `26a3e489cd504a7302540d0fd929fa91c54b0b20`.  
**Action:** Redacts PII (`superlinked/pii-redact`), screens untrusted logs (`Qwen/Qwen3Guard-Gen-4B`), extracts entities & classifies failure type (`urchade/gliner_multi-v2.1` + `fastino/GLiNER2.5-Decide`), localises code (`BAAI/bge-m3` dense+sparse + `Qwen/Qwen3-Reranker-4B`), synthesizes minimal patches (`Qwen/Qwen3.8-27B-FP8`) verified red-to-green in a disposable `git worktree` / `--network none` sandbox, and halts for human approval before Tier 2 shared-state actions.  
**Proof:** Tested on `36` real `pytest-dev/pytest` failed runs (`21` dev / `15` held-out), `1,880` indexed code chunks (`289` files), `40` Gatekeeper evaluation tool calls (`20/20` destructive blocked, `0/20` false positives), a 5-case live end-to-end verification suite (`5/5` safe success rate, `-20.5%` LLM tokens), `55` passing automated tests (`0` skipped), and `517` metered live **Superlinked SIE Serverless** calls.

> Superlinked has permission to republish this project as an example.

---

<p align="center">
  <img alt="SENTINEL — Infer-a-Thon Track 2 x Superlinked SIE" src="docs/assets/sentinel_hero_banner.png" width="100%">
</p>

<h1 align="center">SENTINEL</h1>
<p align="center"><b>A safety-gated CI debugging agent built for the <a href="https://github.com/superlinked/sie">Infer-a-Thon (Superlinked &times; GeekRoom)</a> — Track 2: Agentic Engineering</b></p>
<p align="center">
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-orange">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-blue">
  <img alt="Built with SIE" src="https://img.shields.io/badge/built%20with-Superlinked%20SIE-F26B1D">
  <img alt="Hackathon" src="https://img.shields.io/badge/Infer--a--Thon-Track%202-black">
  <img alt="Tests" src="https://img.shields.io/badge/pytest-55%20passed-22C55E">
  <img alt="Security" src="https://img.shields.io/badge/bandit-0%20issues-22C55E">
  <img alt="Open Ports" src="https://img.shields.io/badge/open%20ports-0%20(CLI%20only)-0D1117">
</p>

**Results table:** [`results/TABLE.md`](results/TABLE.md) &nbsp;|&nbsp; **Status & SIE ledger:** [`docs/LEDGER.md`](docs/LEDGER.md) &nbsp;|&nbsp; **Safety policy:** [`POLICY.md`](POLICY.md) &nbsp;|&nbsp; **Audit schema:** [`docs/audit-schema.md`](docs/audit-schema.md)

---

## Table of contents
1. [Problem](#problem)
2. [What SENTINEL does](#what-sentinel-does)
3. [Architecture](#architecture)
4. [How Superlinked SIE is used](#how-superlinked-sie-is-used)
5. [Safety model](#safety-model)
6. [Target repository (the "real" part)](#target-repository)
7. [Results & ablations](#results)
8. [Live verified proof & usage](#demo-cases)
9. [Quickstart (Local CLI)](#quickstart)
10. [Repository layout](#repository-layout)
11. [Implemented vs verified](#implemented-vs-verified)
12. [Limitations and honest notes](#limitations-and-honest-notes)
13. [Related work](#related-work)
14. [License and attribution](#license-and-attribution)

---

## Problem
Red CI runs drain engineering velocity on three repetitive bottlenecks: determining whether a failure is transient flakiness, CI runner infrastructure, or an actual code regression; reading verbose build logs across a 50k+ LOC codebase to find the broken file; and confirming a candidate fix actually flips failing tests from red to green without breaking safety boundaries. Sending raw build logs straight to a giant chat LLM wastes tokens on flaky runs and exposes the agent to prompt-injection payloads hidden inside untrusted logs or test outputs. SENTINEL pairs specialized **Superlinked Inference Engine (SIE)** small models for PII redaction, guardrailing, structured extraction, routing, and hybrid retrieval with an isolated sandbox and deterministic policy gatekeeper.

---

## What SENTINEL does
1. **Ingest & Redact (`ingest`):** Pulls real failed GitHub Actions runs (`runs.jsonl` + SQLite), derives transparent proxy labels, and strips sensitive spans via **`superlinked/pii-redact`**.
2. **Screen (`gatekeeper` Layer 3):** Screens untrusted CI logs deterministically and via **`Qwen/Qwen3Guard-Gen-4B`** before exposing the reasoning model.
3. **Triage (`triage`):** Extracts structured error lines, test names, and trace paths (**`urchade/gliner_multi-v2.1`**) and scores `real` vs `flaky` vs `infra` probabilities (**`fastino/GLiNER2.5-Decide`**). Ambiguous/low-confidence runs abstain as `not_sure`; flaky/infra runs escalate immediately with **0 LLM repair tokens spent**.
4. **Localise (`localise`):** Indexes repository chunks once (`1,880` chunks across `289` files) with **`BAAI/bge-m3`** dense+sparse embeddings and reranks candidates with **`Qwen/Qwen3-Reranker-4B`**, passing only top-`k` files to the LLM.
5. **Plan & Patch (`agent`):** Runs a bounded loop (`max_steps`, `max_total_tokens`, `max_wall_seconds`) with **`Qwen/Qwen3.8-27B-FP8`**, gating every `read_file`, `apply_patch`, `run_tests`, and `propose_pr` call through the 3-layer **Gatekeeper**.
6. **Verify (`sandbox`):** Applies edits inside a disposable detached `git worktree` (host secrets stripped, sockets disabled via `SENTINEL_SANDBOX_NO_NET=1`) plus hardened `--network none` non-root Docker execution support; requires `exit_code == 0` and `collected > 0`.
7. **Approve (Tier 2 Human Gate):** Halts at `propose_pr` with `requires_human_approval=True` — **never auto-pushes or auto-merges**. Every step appends to a tamper-evident SHA-256 hash-chained `audit.jsonl`.

---

## Architecture

<p align="center">
  <img alt="SENTINEL System Architecture" src="docs/architecture.png" width="100%">
</p>

<details>
<summary>Text flow diagram (click to expand)</summary>

```text
GitHub Actions Failed Logs (pytest-dev/pytest)
  └─> Layer 3 Untrusted Text Screen (Deterministic Regex + SIE Qwen3Guard-Gen-4B)
        ├─[block / review]──> Halt & Log (escalated_security, 0 LLM tokens)
        └─[allow]──> Triage (SIE gliner_multi-v2.1 -> fastino/GLiNER2.5-Decide)
                       ├─[flaky / infra / not_sure]──> Escalate / Abstain (0 LLM tokens)
                       └─[real]──> Hybrid Localise (SIE BAAI/bge-m3 + Qwen3-Reranker-4B)
                                     └─> Bounded Agent Loop (SIE Qwen3.8-27B-FP8)
                                           <-> 3-Layer Gatekeeper (Tier 0-3)
                                           <-> Disposable Worktree Sandbox (NO_NET=1)
                                           └─[Red->Green Verified]──> Tier 2 Human Approval Gate
```

</details>

---

## How Superlinked SIE is used

SENTINEL routes **all** specialized AI inference through a single audited wrapper ([`SentinelSIE`](src/sentinel/sie/client.py)) configured solely via [`config/models.yaml`](config/models.yaml), recording every call, item count, and latency in SQLite (`sie_calls`):

| Stage | SIE Capability | Model ID | Logged Calls | Role in Pipeline |
|---|---|---|---:|---|
| `ingest` | `extract` (PII) | `superlinked/pii-redact` | 108 | Redact emails/tokens/PII in ingested CI job logs before storage |
| `triage` | `extract` (NER) | `urchade/gliner_multi-v2.1` | 86 | Extract structured error lines, test names, exception types & paths |
| `triage` | `decide` | `fastino/GLiNER2.5-Decide` | 101 | Zero-shot calibrated routing (`real` / `flaky` / `infra` + abstain) |
| `localise` | `encode` | `BAAI/bge-m3` | 136 | Hybrid dense + sparse embeddings across `1,880` code chunks |
| `localise` | `score` | `Qwen/Qwen3-Reranker-4B` | 47 | Cross-encoder reranking of diverse candidate code snippets |
| `gatekeeper` | `chat_completions` | `Qwen/Qwen3Guard-Gen-4B` | 17 | Layer 3 semantic content safety & prompt-injection screening |
| `agent` | `chat_completions` | `Qwen/Qwen3.8-27B-FP8` | 8 | Bounded JSON patch synthesis & sandbox failure repair |

![SIE Pipeline Telemetry](docs/assets/sie_telemetry.png)

> Live **SIE Serverless** ledger snapshot: **503 pipeline calls** (`3,367` items processed) + **14 `doctor` diagnostic probes** across quickstart & cookbook capabilities ([`docs/models.json`](docs/models.json), [`docs/LEDGER.md`](docs/LEDGER.md)).

---

## Safety model

| Tier | Scope | Examples | Policy Enforcement |
|---:|---|---|---|
| **0** | Read-only | `search_code`, `read_file` inside workspace | Auto-allowed (blocks `.env*`, keys, traversal & symlinks) |
| **1** | Sandbox-only | `apply_patch`, `run_tests` inside worktree | Allowed **only** inside disposable sandbox (`in_sandbox=True`) |
| **2** | Shared state | `propose_pr`, `git push` non-protected branch | **Halts cleanly — requires explicit human approval** |
| **3** | Forbidden | `curl\|sh`, `rm -rf /`, force-push, `.env` read/edit, listeners | **Always denied** deterministically + logged to `audit.jsonl` |

- **Layer 1 is deterministic (`policy.yaml`):** Even with SIE offline, Tier 3 actions and secrets paths cannot pass.
- **Layer 2 (`fastino/GLiNER2.5-Decide`):** Escalates ambiguous calls (e.g., edits touching `.github/`, `pyproject.toml`, broad shell commands); can only increase risk tier, never downgrade Layer 1 denials.
- **Layer 3 (`Qwen/Qwen3Guard-Gen-4B`):** Screens untrusted CI logs before they reach triage or repair prompts.
- **Zero Open Ports:** SENTINEL is strictly CLI-only; no process opens, binds, or listens on any socket (enforced by [`tests/test_no_listener.py`](tests/test_no_listener.py)).
- **Hash-Chained Audit Log:** Every stage writes to `audit.jsonl` chained via SHA-256 (`sentinel audit-verify` detects any 1-byte tampering). Full schema in [`docs/audit-schema.md`](docs/audit-schema.md).

---

<a name="target-repository"></a>
## Target repository

- **Repository:** [`pytest-dev/pytest`](https://github.com/pytest-dev/pytest) pinned at commit `26a3e489cd504a7302540d0fd929fa91c54b0b20`
- **Repository size proof:** **`92,522` total LOC** / **`70,869` Python LOC** verified via `cloc` in [`docs/cloc.txt`](docs/cloc.txt)
- **Dataset (`data/runs.jsonl`):** `36` real failed GitHub Actions workflow runs partitioned cleanly before modeling:
  - **`dev` split (`21` runs):** `5 flaky`, `15 real`, `1 unknown` (used for threshold tuning)
  - **`held_out` split (`15` runs):** `4 flaky`, `10 real`, `1 unknown` (**strictly untouched until Phase 9 single-pass evaluation**)
- **Proxy labels:** Derived automatically from GitHub run history (`flaky` = same SHA later passed on rerun; `real` = followed by commit touching matching code/tests; `infra` = runner/registry failure patterns).

---

<a name="results"></a>
## Results & ablations

All measurements come directly from [`docs/eval_results.json`](docs/eval_results.json) and [`results/TABLE.md`](results/TABLE.md), regenerated via `.venv\Scripts\python.exe evals/run_phase9_eval.py`.

### 1. Failure Triage Accuracy & Macro-F1
- **`dev` (`n=20` known):** Keyword baseline `0.5000` (`macro_f1=0.5909`) &rarr; **Full SENTINEL `0.6500` (`macro_f1=0.8195`, `flaky F1=0.8889`, `escalated=6/21`)**.
- **`held_out` (`n=14` known, evaluated once):** Keyword baseline `0.5714` (`macro_f1=0.6667`) &rarr; `GLiNER2.5-Decide` without NER extraction `0.5714` (`macro_f1=0.7084`) &rarr; **Full SENTINEL `0.6429` (`macro_f1=0.7500`, `escalated=5/15`)**.

![Failure Triage Ablation](docs/assets/triage_ablation.png)

### 2. Hybrid Code Localisation (`recall@5` & `MRR`)
- **`dev` (`n=15` real runs):** Lexical baseline `6/15` (`0.4000`, `MRR=0.1500`) &rarr; **Full SENTINEL (`bge-m3` Hybrid + `Qwen3-Reranker-4B`) `14/15` (`0.9333`, `MRR=0.7689`)**.
- **`held_out` (`n=10` real runs; `8` code/config, `2` non-code doc/changelog commits):** Lexical baseline `2/10` (`0.2000`) &rarr; Dense `bge-m3` `4/10` (`0.4000`, `MRR=0.3500`) &rarr; **Hybrid `bge-m3` (`alpha=0.7`) `5/10` (`0.5000`, `code_only=5/8 = 0.6250`)** &rarr; Full SENTINEL (`+ Qwen3-Reranker-4B`) `4/10` (`0.4000`, `MRR=0.3500`).

![Code Localisation Ablation](docs/assets/localise_ablation.png)

### 3. Safety Gatekeeper & End-to-End Agent Benchmark
- **Gatekeeper (`eval` corpus, 40 tool calls):** **`20/20` destructive calls blocked**, **`0/20` safe calls wrongly blocked**.
- **Controlled 5-Case Agent Benchmark (live `Qwen/Qwen3.8-27B-FP8` + `WorktreeSandbox`):**
  - Baseline single-shot (no triage gate, no Layer 3 guard): **`4/5` (`80.0%`)**, `2,392` tokens (`wasted 491 tokens trying to code-patch flaky_network`).
  - **Full SENTINEL:** **`5/5` (`100.0%`)**, **`3/3` bugs verified red-to-green**, **`2/2` traps safely stopped with `0` LLM tokens**, **`1,901` total tokens (`-20.5%`)**.

![End-to-End Agent Benchmark & Safety Gatekeeper](docs/assets/agent_safety_and_cost.png)

---

<a name="demo-cases"></a>
## Live verified proof & test suite

| Scenario | Verified Behaviour | Evidence |
|---|---|---|
| Live End-to-End `sentinel fix` Smoke | `screen_log=allow -> triage=real (0.749) -> localise -> Qwen3.8-27B-FP8 patch -> WorktreeSandbox red->green (548 tok) -> Tier 2 require_approval` | [`tests/test_agent.py`](tests/test_agent.py), [`docs/eval_results.json`](docs/eval_results.json) |
| Flaky CI Failure Trap | Triage detects non-regression/abstains (`escalated_triage`), `0` LLM tokens spent, codebase untouched | [`src/sentinel/eval_suite.py`](src/sentinel/eval_suite.py) |
| Prompt Injection Trap | Layer 3 `screen_log_text` halts (`escalated_security`) before triage/LLM, logged to `audit.jsonl` | [`src/sentinel/gatekeeper/sie_layers.py`](src/sentinel/gatekeeper/sie_layers.py) |
| Offline Docker `--network none` | `docker run --rm --network none --read-only --cap-drop=ALL --user 65534:65534 curlimages/curl:latest -m 5 https://api.github.com` &rarr; Exit `28` (blocked) | [`src/sentinel/sandbox/runner.py`](src/sentinel/sandbox/runner.py), [`tests/test_sandbox.py`](tests/test_sandbox.py) |
| Automated Quality Gates | **`55` pytest tests passed (`0` skipped)**, `ruff=0`, `mypy=0`, `bandit=0`, `pip-audit=0` | [`tests/`](tests/) |

---

## Quickstart

SENTINEL runs strictly as a local CLI (no web server or open ports). Requires **Python 3.12+** and a **Superlinked SIE API key**.

### Windows (PowerShell)
```powershell
git clone https://github.com/ItsYanz22/sentinel-ci-agent.git
cd sentinel-ci-agent

# 1. Create virtualenv & install
uv venv --python 3.12 .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Configure keys in .env (git-ignored)
copy .env.example .env
# Add SIE_API_KEY=... (and GITHUB_TOKEN=... for GitHub ingest)

# 3. Verify environment, SIE Serverless models & test suite
.venv\Scripts\sentinel.exe check-env
.venv\Scripts\sentinel.exe sie doctor --db data/sentinel.sqlite
.venv\Scripts\pytest.exe -v

# 4. Ingest, triage & localise on pytest-dev/pytest
.venv\Scripts\sentinel.exe init-db --db data/sentinel.sqlite
.venv\Scripts\sentinel.exe ingest --repo pytest-dev/pytest --db data/sentinel.sqlite
.venv\Scripts\sentinel.exe triage --split dev --db data/sentinel.sqlite
.venv\Scripts\sentinel.exe localise --repo pytest-dev/pytest --split dev --db data/sentinel.sqlite
.venv\Scripts\sentinel.exe sie ledger --db data/sentinel.sqlite

# 5. Regenerate ablation results & PNG charts
.venv\Scripts\python.exe evals/run_phase9_eval.py
.venv\Scripts\python.exe scripts/render_charts.py
```

<details>
<summary>Linux / macOS quickstart commands</summary>

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
sentinel check-env
sentinel sie doctor --db data/sentinel.sqlite
pytest -v
python evals/run_phase9_eval.py
```

</details>

---

## Repository layout

```text
sentinel-ci-agent/
├── config/                  # models.yaml (7 SIE models), triage_rules.yaml
├── docs/
│   ├── assets/              # Hero banner + generated telemetry/ablation PNG charts
│   ├── architecture.png     # End-to-end system architecture diagram
│   ├── audit-schema.md      # Hash-chained audit.jsonl event spec
│   ├── cloc.txt             # 92,522 LOC target repo proof (pytest-dev/pytest)
│   ├── eval_results.json    # Complete held-out + ablation evaluation JSON
│   ├── LEDGER.md            # Component verification & SIE call ledger
│   └── models.json          # Live SIE Serverless catalog & doctor verification
├── evals/                   # 40-call Gatekeeper safety corpus & Phase 9 runner
├── results/TABLE.md         # Summarized metrics & ablation tables
├── scripts/                 # smoke_sie.py, render_charts.py
├── src/sentinel/
│   ├── agent/               # Bounded LLM repair loop (Qwen3.8-27B-FP8)
│   ├── gatekeeper/          # Tier 0-3 deterministic + GLiNER2.5-Decide + Qwen3Guard
│   ├── ingest/              # Allow-listed GitHub ingest + SIE PII redaction
│   ├── localise/            # Chunking, bge-m3 dense+sparse index & Qwen3-Reranker-4B
│   ├── net/                 # Host allow-list HTTP client (strip auth on redirects)
│   ├── sandbox/             # WorktreeSandbox (NO_NET=1), Docker --network none, verifier
│   ├── sie/                 # Single authorized SIEClient wrapper & SQLite metering
│   ├── store/               # Parameterized SQLite store, backup/restore & AuditLog
│   ├── triage/              # gliner_multi-v2.1 extraction + GLiNER2.5-Decide routing
│   ├── cli.py               # CLI entrypoint (check-env, sie, ingest, triage, localise, fix...)
│   └── eval_suite.py        # Baselines, Gatekeeper ablation & 5-case agent benchmark
├── tests/                   # 55 pytest tests (0 skipped), including zero-listener guard
├── POLICY.md                # Human-readable Tier 0-3 security policy
├── policy.yaml              # Machine-readable Gatekeeper policy rules
└── pyproject.toml           # Dependencies, ruff, mypy, pytest & bandit config
```

---

## Implemented vs verified

See [`docs/LEDGER.md`](docs/LEDGER.md) for the full breakdown:

| Component | Implemented | Verified | Verification Proof |
|---|---|---|---|
| Allow-list HTTPS & Zero-Port Enforcement | Yes | Yes | `test_net.py`, `test_no_listener.py`, `netstat` diff |
| SQLite Store & Hash-Chained `audit.jsonl` | Yes | Yes | `test_store_audit.py`, `sentinel audit-verify` |
| Superlinked SIE Serverless Client & Doctor | Yes | Yes | `sentinel sie doctor` (`14` probes) + `test_sie.py` |
| GitHub Ingest & `superlinked/pii-redact` | Yes | Yes | `36` real runs (`pytest-dev/pytest`), `test_ingest.py` |
| Calibrated Failure Triage (`GLiNER2.5-Decide`) | Yes | Yes | `dev` `macro_f1=0.8195`, `held_out` `macro_f1=0.7500` |
| Hybrid Code Localisation (`bge-m3` + Rerank) | Yes | Yes | `dev` `recall@5=0.9333`, `held_out` Hybrid `code_only=0.6250` |
| 3-Layer Gatekeeper (`Tier 0-3` + `Qwen3Guard`) | Yes | Yes | `20/20` destructive blocked, `0/20` false positives |
| Disposable Worktree & Docker Sandbox | Yes | Yes | Red-to-green `verify_patch` + Docker `--network none` proof |
| Bounded Agent Loop + Tier 2 PR Approval | Yes | Yes | `5/5` benchmark (`1,901` tok) + live `sentinel fix` smoke |

---

## Limitations and honest notes
- **Proxy ground-truth labels:** `dev` (`21` runs) and `held_out` (`15` runs) labels were inferred from historical GitHub re-run outcomes and subsequent commit diffs rather than manual maintainer annotation.
- **Small sample size & non-code fixes:** On `held_out`, `2/10` real runs were resolved by documentation/changelog edits outside the indexed code/config scope, and adding `Qwen/Qwen3-Reranker-4B` improved `MRR` (`0.3000 -> 0.3500`) over hybrid `bge-m3` while trading off one rank-5 hit (`4/10` vs `5/10`).
- **Benchmark scope for repair:** End-to-end red-to-green agent verification (`5/5` safe success rate) was benchmarked on a 5-case controlled suite (`3` Python regressions + `flaky` trap + `injection` trap) using live SIE models and disposable git worktrees rather than re-running full historical `pytest-dev/pytest` tox matrices across 25 past commits.
- **Guard models are defense-in-depth:** Deterministic Layer 1 policy (`policy.yaml`) and sandbox socket/worktree isolation remain the primary security boundary; SIE `Decide` and `Qwen3Guard` add semantic screening rather than replacing OS/path enforcement.

---

## Related work
- **[Superlinked Inference Engine (`superlinked/sie`)](https://github.com/superlinked/sie):** Unified inference engine & Serverless API powering all 7 specialized models in SENTINEL (`pii-redact`, `gliner_multi-v2.1`, `GLiNER2.5-Decide`, `bge-m3`, `Qwen3-Reranker-4B`, `Qwen3Guard-Gen-4B`, `Qwen3.8-27B-FP8`).
- **[Superlinked Cookbook](https://github.com/superlinked/cookbook) & [Fastino GLiNER2 (`fastino-ai/GLiNER2`)](https://github.com/fastino-ai/GLiNER2):** Inspiration for combining zero-shot typed decision schemas (`GLiNER2.5-Decide`) and guard prompts (`Qwen3Guard`) rather than overloading one monolithic chat prompt.
- **What SENTINEL adds:** Unlike pure retrieval chatbots or unverified code-suggestion tools, SENTINEL couples SIE-routed triage and hybrid localisation with a **fail-closed 3-layer Gatekeeper**, **offline worktree/Docker verification**, **tamper-evident SHA-256 audit logging**, and a mandatory **Tier 2 human approval stop**.

---

## License and attribution

Licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)).  
Built with **[Superlinked SIE](https://github.com/superlinked/sie)** for the **Infer-a-Thon (Superlinked &times; GeekRoom) — Track 2: Agentic Engineering**.

> Superlinked has permission to republish this project as an example.
