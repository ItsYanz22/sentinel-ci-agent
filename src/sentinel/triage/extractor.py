"""Error-line, test-name, exception-type, and file-path extraction for CI failures."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sentinel.ingest.redact import frame_untrusted_log
from sentinel.sie import SentinelSIE, SIEUnavailableError

DEFAULT_TRIAGE_RULES_PATH = Path("config/triage_rules.yaml")

_PYTEST_FAILED_LINE_RE = re.compile(r"^FAILED\s+([^\s:]+)::([^\s-]+)(?:\s*-\s*(.+))?$")
_PYTEST_SECTION_RE = re.compile(r"^_{3,}\s+([A-Za-z0-9_.\[\]-]+)\s+_{3,}$")
_PYTEST_EXC_RE = re.compile(r"^E\s+([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning)?:\s*.+)$")
_FILE_LINE_RE = re.compile(r"([A-Za-z0-9_./\\-]+\.py):(\d+):")


@dataclass(frozen=True)
class ExtractedFailure:
    """Structured failure signals extracted from an untrusted CI log excerpt."""

    error_line: str
    test_name: str
    exception_type: str
    file_paths: list[str]
    entities: list[dict[str, Any]]
    summary_for_classifier: str
    extract_status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "error_line": self.error_line,
            "test_name": self.test_name,
            "exception_type": self.exception_type,
            "file_paths": self.file_paths,
            "entities": self.entities,
            "summary_for_classifier": self.summary_for_classifier,
            "extract_status": self.extract_status,
        }


def load_triage_rules(path: Path = DEFAULT_TRIAGE_RULES_PATH) -> dict[str, Any]:
    """Load triage rules YAML via ``yaml.safe_load``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid triage rules YAML in {path}")
    return raw


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def _extract_deterministic_signals(log_text: str) -> dict[str, Any]:
    workflow = ""
    commit_msg = ""
    job_line = ""
    failed_step = ""
    error_line = ""
    test_name = ""
    exception_type = ""
    file_paths: list[str] = []

    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Workflow:") and not workflow:
            workflow = line
        elif line.startswith("Commit msg:") and not commit_msg:
            commit_msg = line
        elif line.startswith("Job:") and not job_line:
            job_line = line
        elif line.startswith("Failed step") and not failed_step:
            failed_step = line

        if m_failed := _PYTEST_FAILED_LINE_RE.match(line):
            file_paths.append(m_failed.group(1))
            if not test_name:
                test_name = m_failed.group(2)
            if m_failed.group(3) and not error_line:
                error_line = m_failed.group(3).strip()
        elif m_sec := _PYTEST_SECTION_RE.match(line):
            if not test_name:
                test_name = m_sec.group(1)
        elif m_exc := _PYTEST_EXC_RE.match(line):
            exc_text = m_exc.group(1).strip()
            if not error_line:
                error_line = exc_text
            if not exception_type and ":" in exc_text:
                exception_type = exc_text.split(":", 1)[0].strip()
        elif ("Error:" in line or "WARNING:" in line or "##[error]" in line) and not error_line:
            error_line = line

        for file_match in _FILE_LINE_RE.finditer(line):
            fpath = file_match.group(1).replace("\\", "/")
            # Normalize runner prefix like /home/runner/work/pytest/pytest/
            if "/pytest/" in fpath:
                fpath = fpath.split("/pytest/", 1)[1]
            if fpath not in file_paths:
                file_paths.append(fpath)

    return {
        "workflow": workflow,
        "commit_msg": commit_msg,
        "job_line": job_line,
        "failed_step": failed_step,
        "error_line": error_line,
        "test_name": test_name,
        "exception_type": exception_type,
        "file_paths": file_paths,
    }


def extract_failure_signals(
    log_excerpt: str,
    *,
    sie: SentinelSIE | None = None,
    labels: Sequence[str] | None = None,
    max_input_words: int = 220,
    summary_max_words: int = 120,
) -> ExtractedFailure:
    """Extract error line, test name, exception type, and file paths via SIE + parsing."""
    det = _extract_deterministic_signals(log_excerpt)
    sie_entities: list[dict[str, Any]] = []
    extract_status = "ok"

    if sie is not None and log_excerpt.strip():
        extract_labels = list(labels or ("error line", "test name", "exception type", "file path"))
        framed = frame_untrusted_log(_truncate_words(log_excerpt, max_input_words))
        try:
            res = sie.extract(framed, extract_labels, stage="triage")
            if res and isinstance(res[0], dict):
                raw_ents = res[0].get("entities") or []
                for ent in raw_ents:
                    if isinstance(ent, dict):
                        sie_entities.append(
                            {
                                "label": str(ent.get("label") or ""),
                                "text": str(ent.get("text") or ""),
                                "score": float(ent.get("score") or 0.0),
                            }
                        )
        except SIEUnavailableError as exc:
            extract_status = f"unavailable:{exc.error_code or 'error'}"

    error_line = str(det["error_line"])
    test_name = str(det["test_name"])
    exception_type = str(det["exception_type"])
    file_paths: list[str] = list(det["file_paths"])

    for ent in sorted(sie_entities, key=lambda e: float(e["score"]), reverse=True):
        lbl = ent["label"].lower()
        txt = ent["text"].strip()
        if not txt:
            continue
        if lbl == "error line" and not error_line:
            error_line = txt
        elif lbl == "test name" and not test_name:
            test_name = txt
        elif lbl == "exception type" and not exception_type:
            exception_type = txt
        elif lbl == "file path" and txt not in file_paths:
            file_paths.append(txt)

    summary_parts = [
        p
        for p in (
            det["workflow"],
            det["job_line"],
            det["failed_step"],
            det["commit_msg"],
            f"Test: {test_name}" if test_name else "",
            f"Exception: {exception_type}" if exception_type else "",
            f"Error: {error_line}" if error_line else "",
            f"Files: {', '.join(file_paths[:4])}" if file_paths else "",
        )
        if p
    ]
    if not error_line:
        # Include tail lines if no explicit error line was parsed.
        tail = " | ".join(
            ln.strip()
            for ln in log_excerpt.splitlines()
            if ln.strip() and not ln.strip().startswith(("Workflow:", "Commit msg:", "Job:"))
        )
        if tail:
            summary_parts.append(f"Context: {tail}")

    summary = _truncate_words("\n".join(summary_parts), summary_max_words)
    return ExtractedFailure(
        error_line=error_line,
        test_name=test_name,
        exception_type=exception_type,
        file_paths=file_paths,
        entities=sie_entities,
        summary_for_classifier=summary,
        extract_status=extract_status,
    )
