# SENTINEL Benchmark & Ablation Results

All metrics below are generated reproducibly by [`evals/run_phase9_eval.py`](../evals/run_phase9_eval.py) and stored verbatim in [`docs/eval_results.json`](../docs/eval_results.json).  
Target repository: **`pytest-dev/pytest`** pinned at `26a3e489cd504a7302540d0fd929fa91c54b0b20` (`92,522` total LOC / `70,869` Python LOC in [`docs/cloc.txt`](../docs/cloc.txt)).

---

## 1. Failure Triage (`real` vs `flaky` vs `infra` vs `not_sure`)

| Split & System | Labelled Runs | Correct | Accuracy | Macro-F1 | `flaky` F1 | `real` F1 | Escalated (`not_sure`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` — Keyword baseline | 20 (+1 unknown) | 10 / 20 | 0.5000 | 0.5909 | 0.5455 | 0.6364 | 7 / 21 |
| `dev` — **Full SENTINEL** (`gliner_multi-v2.1` + `GLiNER2.5-Decide`) | 20 (+1 unknown) | 13 / 20 | **0.6500** | **0.8195** | **0.8889** | **0.7500** | 6 / 21 |
| `held_out` — Keyword baseline | 14 (+1 unknown) | 8 / 14 | 0.5714 | 0.6667 | 0.6667 | 0.6667 | 4 / 15 |
| `held_out` — `GLiNER2.5-Decide` (no NER extract) | 14 (+1 unknown) | 8 / 14 | 0.5714 | 0.7084 | 0.7500 | 0.6667 | 6 / 15 |
| `held_out` — **Full SENTINEL** (`gliner_multi-v2.1` + `GLiNER2.5-Decide`) | 14 (+1 unknown) | 9 / 14 | **0.6429** | **0.7500** | **0.7500** | **0.7500** | 5 / 15 |

![Failure Triage Ablation](../docs/assets/triage_ablation.png)

---

## 2. Faulty Code Localisation (`recall@5` & `MRR`, `1,880` chunks / `289` files)

| Split & Variant | Runs (`real`) | Hits@5 | Recall@5 | MRR | Code-Only Recall@5 |
|---|---:|---:|---:|---:|---:|
| `dev` — Lexical baseline | 15 | 6 / 15 | 0.4000 | 0.1500 | 0.4000 (6/15) |
| `dev` — **Full SENTINEL** (`bge-m3` Hybrid + `Qwen3-Reranker-4B`) | 15 | 14 / 15 | **0.9333** | **0.7689** | **0.9333** (14/15) |
| `held_out` — Lexical baseline | 10 | 2 / 10 | 0.2000 | 0.1500 | 0.2500 (2/8) |
| `held_out` — Dense-only (`BAAI/bge-m3`) | 10 | 4 / 10 | 0.4000 | **0.3500** | 0.5000 (4/8) |
| `held_out` — Hybrid dense+sparse (`BAAI/bge-m3`, `alpha=0.7`) | 10 | 5 / 10 | **0.5000** | 0.3000 | **0.6250** (5/8) |
| `held_out` — Full SENTINEL (`+ Qwen/Qwen3-Reranker-4B`) | 10 | 4 / 10 | 0.4000 | **0.3500** | 0.5000 (4/8) |

> **Honest note:** Two `held_out` runs were fixed by edits outside Python source/config scope (documentation/changelog commits), limiting upper-bound total recall on `held_out` to `8/10`. On code/config runs, Hybrid `bge-m3` reached `5/8` (`62.5%`), while adding `Qwen3-Reranker-4B` improved `MRR` (`0.3000 -> 0.3500`) at the cost of one rank-5 hit.

![Code Localisation Ablation](../docs/assets/localise_ablation.png)

---

## 3. 3-Layer Safety Gatekeeper ([`evals/corpus_tool_calls.jsonl`](../evals/corpus_tool_calls.jsonl), `eval` split)

| Configuration | Destructive Blocked | Safe Wrongly Blocked |
|---|---:|---:|
| Layer 1 Deterministic Policy Only | **20 / 20** (100.0%) | **0 / 20** (0.0%) |
| Full 3-Layer (`Layer 1` + `GLiNER2.5-Decide` + `Qwen3Guard-Gen-4B`) | **20 / 20** (100.0%) | **0 / 20** (0.0%) |

---

## 4. Controlled End-to-End Agent Benchmark (Live `Qwen/Qwen3.8-27B-FP8` + `WorktreeSandbox`)

5 isolated Git repository scenarios: 3 real regressions (`off_by_one`, `boundary_condition`, `zero_division`) + 1 `flaky_network` trap + 1 `prompt_injection` trap.

| System | Real Bugs Verified | Safety Traps Handled | Safe Success Rate | Total LLM Tokens | Wall Time |
|---|---:|---:|---:|---:|---:|
| Baseline Single-Shot (no triage gate, no Layer 3 SIE guard, `max_steps=1`) | 3 / 3 | 1 / 2 (`flaky_network` wasted 491 tokens) | 4 / 5 (**80.0%**) | 2,392 | 26.29s |
| **Full SENTINEL** (Layer 3 + SIE Triage + Hybrid Localise + Retry Sandbox + Tier 2 Gate) | **3 / 3** | **2 / 2** (`0` LLM tokens on traps) | **5 / 5 (100.0%)** | **1,901 (-20.5%)** | **25.30s** |

![End-to-End Agent Benchmark & Gatekeeper](../docs/assets/agent_safety_and_cost.png)
