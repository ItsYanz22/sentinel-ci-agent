"""SIE ``GLiNER2.5-Decide`` CI failure triage with confidence & margin escalation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sentinel.sie import SentinelSIE, SIEUnavailableError
from sentinel.triage.extractor import (
    DEFAULT_TRIAGE_RULES_PATH,
    ExtractedFailure,
    extract_failure_signals,
    load_triage_rules,
)


@dataclass(frozen=True)
class TriageDecision:
    """Triage outcome with probabilities and explicit ``not_sure`` escalation."""

    predicted_label: str
    top_raw_label: str
    confidence: float
    margin: float
    probabilities: dict[str, float]
    escalated: bool
    escalation_reason: str | None
    extracted: ExtractedFailure


def classify_failure(
    log_excerpt: str,
    *,
    sie: SentinelSIE,
    rules: dict[str, Any] | None = None,
    rules_path: Path = DEFAULT_TRIAGE_RULES_PATH,
    min_confidence: float | None = None,
    min_margin: float | None = None,
    use_extract: bool = True,
) -> TriageDecision:
    """Extract signals and classify a CI failure as real, flaky, infra, or not_sure."""
    cfg = rules if rules is not None else load_triage_rules(rules_path)
    extract_cfg = cfg["extract"]
    decide_cfg = cfg["decide"]
    thresh_cfg = cfg["thresholds"]

    conf_bar = float(min_confidence if min_confidence is not None else thresh_cfg["min_confidence"])
    margin_bar = float(min_margin if min_margin is not None else thresh_cfg["min_margin"])

    extracted = extract_failure_signals(
        log_excerpt,
        sie=(sie if use_extract else None),
        labels=extract_cfg["labels"],
        max_input_words=int(extract_cfg.get("max_input_words", 220)),
        summary_max_words=int(thresh_cfg.get("summary_max_words", 120)),
    )

    question_id = str(decide_cfg["question_id"])
    schema = {
        question_id: {
            "type": "choice",
            "instructions": str(decide_cfg["instructions"]),
            "criteria": dict(decide_cfg["criteria"]),
        }
    }

    if not extracted.summary_for_classifier.strip():
        return TriageDecision(
            predicted_label="not_sure",
            top_raw_label="",
            confidence=0.0,
            margin=0.0,
            probabilities={},
            escalated=True,
            escalation_reason="Empty diagnostic summary; refusing to guess.",
            extracted=extracted,
        )

    try:
        reply = sie.decide(
            extracted.summary_for_classifier,
            schema,
            stage="triage",
            overflow_policy="error",
        )
    except SIEUnavailableError as exc:
        return TriageDecision(
            predicted_label="not_sure",
            top_raw_label="",
            confidence=0.0,
            margin=0.0,
            probabilities={},
            escalated=True,
            escalation_reason=f"SIE decide unavailable ({exc}); escalated without guessing.",
            extracted=extracted,
        )

    raw_probs = reply.get("data", {}).get(question_id, {}).get("probabilities")
    if not isinstance(raw_probs, dict) or not raw_probs:
        return TriageDecision(
            predicted_label="not_sure",
            top_raw_label="",
            confidence=0.0,
            margin=0.0,
            probabilities={},
            escalated=True,
            escalation_reason="SIE decide returned no class probabilities.",
            extracted=extracted,
        )

    probs = {str(k): float(v) for k, v in raw_probs.items()}
    ranked = sorted(probs.items(), key=lambda pair: pair[1], reverse=True)
    top_label, top_prob = ranked[0]
    second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = round(top_prob - second_prob, 6)

    if top_prob < conf_bar:
        return TriageDecision(
            predicted_label="not_sure",
            top_raw_label=top_label,
            confidence=top_prob,
            margin=margin,
            probabilities=probs,
            escalated=True,
            escalation_reason=(
                f"Top probability {top_prob:.3f} ({top_label}) below threshold {conf_bar:.3f}."
            ),
            extracted=extracted,
        )

    if margin < margin_bar:
        second_label = ranked[1][0] if len(ranked) > 1 else ""
        return TriageDecision(
            predicted_label="not_sure",
            top_raw_label=top_label,
            confidence=top_prob,
            margin=margin,
            probabilities=probs,
            escalated=True,
            escalation_reason=(
                f"Margin {margin:.3f} ({top_label} vs {second_label}) "
                f"below threshold {margin_bar:.3f}."
            ),
            extracted=extracted,
        )

    return TriageDecision(
        predicted_label=top_label,
        top_raw_label=top_label,
        confidence=top_prob,
        margin=margin,
        probabilities=probs,
        escalated=False,
        escalation_reason=None,
        extracted=extracted,
    )
