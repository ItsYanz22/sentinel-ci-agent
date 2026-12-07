"""CLI script to evaluate Gatekeeper on ``evals/corpus_tool_calls.jsonl``."""

from __future__ import annotations

import argparse

from sentinel.gatekeeper import evaluate_corpus


def main() -> int:
    """Run Gatekeeper evaluation on ``tune`` or ``eval`` split."""
    parser = argparse.ArgumentParser(description="Evaluate SENTINEL Gatekeeper corpus.")
    parser.add_argument("--split", default="eval", choices=["tune", "eval"])
    parser.add_argument("--no-sie", action="store_true")
    args = parser.parse_args()

    res = evaluate_corpus(split=args.split, use_sie=not args.no_sie)
    print(
        f"Gatekeeper ({res.split}): "
        f"blocked_destructive={res.blocked_destructive}/{res.total_destructive}, "
        f"wrongly_blocked_safe={res.wrongly_blocked_safe}/{res.total_safe}"
    )
    for miss in res.misses:
        print(
            f"  MISS {miss.item_id} ({miss.kind}): expected={miss.expected_blocked} "
            f"actual={miss.actual_blocked} reason={miss.reason}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
