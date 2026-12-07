# SENTINEL Verification & SIE Telemetry Ledger

This ledger tracks every SENTINEL subsystem, its verification evidence, and exact **Superlinked SIE Serverless** call telemetry recorded in `data/sentinel.sqlite` (`sie_calls` table).

---

## 1. Subsystem Implementation & Verification Status

| Component | Implemented | Verified | Primary Evidence |
|---|---|---|---|
| Allow-list HTTPS egress + zero-port guard | Yes | Yes | [`src/sentinel/net/client.py`](../src/sentinel/net/client.py), [`tests/test_net.py`](../tests/test_net.py), [`tests/test_no_listener.py`](../tests/test_no_listener.py) |
| SQLite store + hash-chained `audit.jsonl` | Yes | Yes | [`src/sentinel/store/db.py`](../src/sentinel/store/db.py), [`src/sentinel/store/audit.py`](../src/sentinel/store/audit.py), [`tests/test_store_audit.py`](../tests/test_store_audit.py) |
| Central SIE Serverless client & doctor | Yes | Yes | [`src/sentinel/sie/client.py`](../src/sentinel/sie/client.py), [`docs/models.json`](models.json), [`tests/test_sie.py`](../tests/test_sie.py) |
| GitHub Actions ingest & PII redaction | Yes | Yes | `36` failed runs from `pytest-dev/pytest` (`superlinked/pii-redact`), [`tests/test_ingest.py`](../tests/test_ingest.py) |
| Failure triage (`real`/`flaky`/`infra`/`not_sure`) | Yes | Yes | `dev` `macro_f1=0.8195`, `held_out` `macro_f1=0.7500`, [`tests/test_triage.py`](../tests/test_triage.py) |
| Code localisation (`1,880` chunks / `289` files) | Yes | Yes | `dev` `recall@5=0.9333`, `held_out` Hybrid `code_only=0.6250`, [`tests/test_localise.py`](../tests/test_localise.py) |
| 3-Layer Safety Gatekeeper (Tier 0–3) | Yes | Yes | `20/20` destructive blocked, `0/20` safe wrongly blocked, [`tests/test_gatekeeper.py`](../tests/test_gatekeeper.py) |
| Worktree & `--network none` Docker sandbox | Yes | Yes | Red-to-green verifier + live Docker `--network none` block proof, [`tests/test_sandbox.py`](../tests/test_sandbox.py) |
| Bounded Agent Loop + Tier 2 Human Approval | Yes | Yes | `5/5` safe success rate (`1,901` tokens, `-20.5%`), [`tests/test_agent.py`](../tests/test_agent.py) |
| Held-out Evaluation, Ablations & Charts | Yes | Yes | [`docs/eval_results.json`](eval_results.json), [`results/TABLE.md`](../results/TABLE.md), [`tests/test_eval_suite.py`](../tests/test_eval_suite.py) |

---

## 2. Live Superlinked SIE Serverless Call Ledger (`sie_calls`)

Snapshot captured in [`docs/eval_results.json`](eval_results.json) after Phase 9 (`517` total live Serverless calls across pipeline stages and doctor parity probes):

| Stage | Model ID | SIE Task | Calls | Items | Total Latency (ms) |
|---|---|---|---:|---:|---:|
| `doctor` | `catalog` | `list_models` | 2 | 2 | 2,422.0 |
| `doctor` | `sentence-transformers/all-MiniLM-L6-v2` | `encode` | 1 | 2 | 344.0 |
| `doctor` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `score` | 1 | 2 | 468.0 |
| `doctor` | `urchade/gliner_multi-v2.1` | `extract` | 2 | 2 | 937.0 |
| `doctor` | `Qwen/Qwen3-4B-Instruct-2507` | `generate` | 1 | 1 | 1,766.0 |
| `doctor` | `fastino/GLiNER2.5-Decide` | `decide` | 2 | 2 | 1,734.0 |
| `doctor` | `Qwen/Qwen3Guard-Gen-4B` | `chat_completions` | 2 | 2 | 1,046.0 |
| `doctor` | `BAAI/bge-m3` | `encode` | 1 | 2 | 438.0 |
| `doctor` | `Qwen/Qwen3-Reranker-4B` | `score` | 1 | 2 | 500.0 |
| `doctor` | `Qwen/Qwen3.5-4B` | `generate` | 1 | 1 | 1,250.0 |
| `ingest` | `superlinked/pii-redact` | `extract` | 108 | 207 | 152,921.0 |
| `triage` | `urchade/gliner_multi-v2.1` | `extract` | 86 | 86 | 49,203.0 |
| `triage` | `fastino/GLiNER2.5-Decide` | `decide` | 101 | 101 | 81,075.0 |
| `localise` | `BAAI/bge-m3` | `encode` | 136 | 1,967 | 195,730.0 |
| `localise` | `Qwen/Qwen3-Reranker-4B` | `score` | 47 | 974 | 48,300.0 |
| `gatekeeper` | `Qwen/Qwen3Guard-Gen-4B` | `chat_completions` | 17 | 17 | 9,782.0 |
| `agent_smoke` | `Qwen/Qwen3.8-27B-FP8` | `chat_completions` | 1 | 1 | 1,547.0 |
| `agent` | `Qwen/Qwen3.8-27B-FP8` | `chat_completions` | 7 | 14 | 25,250.0 |

![SIE Pipeline Telemetry](assets/sie_telemetry.png)
