# Audit Log Schema (`audit.jsonl`)

SENTINEL writes an append-only, hash-chained JSON Lines log via `src/sentinel/store/audit.py`.

Each line is canonical JSON (`sort_keys=True, separators=(",", ":")`) with:

- `seq` (int, 1-based monotonic sequence)
- `timestamp` (UTC ISO-8601 string)
- `event_type` (e.g., `gate_decision`, `tool_call`, `triage`, `sandbox_verify`, `approval`)
- `actor` (component name, e.g., `gatekeeper`, `agent`, `cli`)
- `tier` (int `0..3`)
- `payload` (dict, with any secret values masked to `[REDACTED]`)
- `prev_hash` (64-hex SHA-256 of the previous record body, or `0` * 64 for `seq=1`)
- `record_hash` (64-hex SHA-256 of canonical JSON of all fields except `record_hash`)

Verify integrity with:

```bash
sentinel audit-verify --log data/audit.jsonl
```
