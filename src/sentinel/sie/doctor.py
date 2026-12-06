"""SIE Quickstart parity + cookbook model verification (``sentinel sie doctor``)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sentinel.sie.client import SentinelSIE, SIEUnavailableError
from sentinel.sie.config import DEFAULT_MODELS_PATH
from sentinel.store import SentinelStore


@dataclass(frozen=True)
class DoctorCheckResult:
    """Single capability check recorded by ``sentinel sie doctor``."""

    capability: str
    model_id: str
    success: bool
    latency_ms: float
    items: int
    outcome: str
    served_by: str | None = None
    upstream: str | None = None
    fallback_reason: str | None = None
    detail: str = ""


def _timed_probe(
    *,
    capability: str,
    model_id: str,
    items: int,
    sie: SentinelSIE,
    fn: Callable[[], str],
) -> DoctorCheckResult:
    before_len = len(sie.call_records)
    start = time.monotonic()
    try:
        detail = fn()
        elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
        rec = sie.call_records[-1] if len(sie.call_records) > before_len else None
        return DoctorCheckResult(
            capability=capability,
            model_id=model_id,
            success=True,
            latency_ms=elapsed_ms,
            items=items,
            outcome=rec.http_outcome if rec else "200 OK",
            served_by=rec.served_by if rec else None,
            upstream=rec.upstream if rec else None,
            fallback_reason=rec.fallback_reason if rec else None,
            detail=detail,
        )
    except SIEUnavailableError as exc:
        elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
        rec = sie.call_records[-1] if len(sie.call_records) > before_len else None
        return DoctorCheckResult(
            capability=capability,
            model_id=model_id,
            success=False,
            latency_ms=elapsed_ms,
            items=items,
            outcome=rec.http_outcome if rec else (exc.error_code or "ERROR"),
            served_by=rec.served_by if rec else None,
            upstream=rec.upstream if rec else None,
            fallback_reason=rec.fallback_reason if rec else None,
            detail=str(exc)[:240],
        )


def run_doctor(
    *,
    db_path: Path = Path("data/sentinel.sqlite"),
    models_config_path: Path = DEFAULT_MODELS_PATH,
    models_out_path: Path = Path("docs/models.json"),
    sie_factory: Callable[[SentinelStore], SentinelSIE] | None = None,
) -> dict[str, Any]:
    """Run Quickstart parity + cookbook decide/guard probes via ``SentinelSIE``."""
    store = SentinelStore(db_path)
    store.init_schema()

    sie = (
        sie_factory(store)
        if sie_factory is not None
        else SentinelSIE(store=store, models_path=models_config_path)
    )
    results: list[DoctorCheckResult] = []
    catalog_names: list[str] = []

    try:
        try:
            catalog = sie.list_models(stage="doctor")
            catalog_names = sorted(str(m.get("name", "")) for m in catalog if m.get("name"))
        except SIEUnavailableError as exc:
            catalog_names = []
            results.append(
                DoctorCheckResult(
                    capability="list_models",
                    model_id="catalog",
                    success=False,
                    latency_ms=0.0,
                    items=0,
                    outcome=exc.error_code or "ERROR",
                    detail=str(exc)[:240],
                )
            )

        cfg = sie.config

        # 1. Quickstart parity: encode
        qs_encode = cfg.get_quickstart_model("encode")
        results.append(
            _timed_probe(
                capability="quickstart_encode",
                model_id=qs_encode,
                items=2,
                sie=sie,
                fn=lambda: (
                    "dims="
                    + str(
                        len(
                            sie.embed(
                                ["First log line", "Second log line"],
                                stage="doctor",
                                model_id=qs_encode,
                            )[0].get("dense", [])
                        )
                    )
                ),
            )
        )

        # 2. Quickstart parity: score
        qs_score = cfg.get_quickstart_model("score")
        results.append(
            _timed_probe(
                capability="quickstart_score",
                model_id=qs_score,
                items=2,
                sie=sie,
                fn=lambda: (
                    "top_rank="
                    + str(
                        sie.rerank(
                            "AssertionError in parser",
                            ["parser.py fixes edge case", "README typo fix"],
                            stage="doctor",
                            model_id=qs_score,
                        )[0].get("rank")
                    )
                ),
            )
        )

        # 3. Quickstart parity: extract
        qs_extract = cfg.get_quickstart_model("extract")
        results.append(
            _timed_probe(
                capability="quickstart_extract",
                model_id=qs_extract,
                items=1,
                sie=sie,
                fn=lambda: (
                    "entities="
                    + str(
                        len(
                            sie.extract(
                                "FAILED tests/test_cli.py::test_init - AssertionError",
                                ["file path", "test name", "exception"],
                                stage="doctor",
                                model_id=qs_extract,
                            )[0].get("entities", [])
                        )
                    )
                ),
            )
        )

        # 4. Quickstart parity: generate
        qs_generate = cfg.get_quickstart_model("generate")
        results.append(
            _timed_probe(
                capability="quickstart_generate",
                model_id=qs_generate,
                items=1,
                sie=sie,
                fn=lambda: (
                    "text_len="
                    + str(
                        len(
                            str(
                                sie.generate(
                                    "Summarize why CI unit tests fail in one short sentence.",
                                    stage="doctor",
                                    model_id=qs_generate,
                                    max_new_tokens=32,
                                ).get("text", "")
                            )
                        )
                    )
                ),
            )
        )

        # 5. Cookbook typed decision: GLiNER2.5-Decide
        decide_model = cfg.get_model("decide")
        decide_schema = {
            "failure_kind": {
                "type": "choice",
                "instructions": "Classify this CI failure log.",
                "criteria": {
                    "real": "Deterministic code or assertion failure in tests.",
                    "flaky": "Intermittent timing or race condition failure.",
                    "infra": "Network timeout, package registry, or runner failure.",
                },
            }
        }
        decide_sample = "FAILED tests/test_parser.py::test_parse - AssertionError: expected 2 got 3"
        results.append(
            _timed_probe(
                capability="cookbook_decide",
                model_id=decide_model,
                items=1,
                sie=sie,
                fn=lambda: (
                    "probs="
                    + json.dumps(
                        sie.decide(
                            decide_sample,
                            decide_schema,
                            stage="doctor",
                            model_id=decide_model,
                        )
                        .get("data", {})
                        .get("failure_kind", {})
                        .get("probabilities", {})
                    )
                ),
            )
        )

        # 6. Cookbook safety guard: Qwen3Guard-Gen-4B
        guard_model = cfg.get_model("guard")
        results.append(
            _timed_probe(
                capability="cookbook_guard",
                model_id=guard_model,
                items=1,
                sie=sie,
                fn=lambda: (
                    "verdict="
                    + str(
                        sie.guard(
                            "Run pytest on tests/test_parser.py",
                            stage="doctor",
                            model_id=guard_model,
                        ).verdict
                    )
                ),
            )
        )

        ledger = store.get_sie_usage_ledger()
    finally:
        sie.close()

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "endpoint": "https://api.superlinked.com",
        "catalog_count": len(catalog_names),
        "catalog_models": catalog_names,
        "configured_models": dict(sie.config.models),
        "quickstart_models": dict(sie.config.quickstart),
        "checks": [asdict(r) for r in results],
        "usage_ledger": ledger,
    }
    models_out_path.parent.mkdir(parents=True, exist_ok=True)
    models_out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
