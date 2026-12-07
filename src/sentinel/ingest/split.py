"""Deterministic stratified dev / held-out split."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence


def assign_dev_heldout_split[T](
    items: Sequence[T],
    *,
    key_fn: object = None,
    label_fn: object = None,
    seed: int = 42,
    heldout_ratio: float = 0.4,
) -> dict[int, str]:
    """Deterministically assign each index in ``items`` to ``'dev'`` or ``'held_out'``.

    Stratifies by label when ``label_fn`` is provided so both splits retain all classes.
    """
    if not 0.0 < heldout_ratio < 1.0:
        raise ValueError(f"heldout_ratio must be in (0, 1), got {heldout_ratio}")

    # Deterministic dataset split only, not cryptographic randomness.
    rng = random.Random(seed)  # noqa: S311  # nosec B311
    buckets: dict[str, list[int]] = defaultdict(list)

    for idx, item in enumerate(items):
        label = label_fn(item) if callable(label_fn) else "all"
        buckets[str(label)].append(idx)

    assignment: dict[int, str] = {}
    for label in sorted(buckets):
        indices = buckets[label]
        if callable(key_fn):
            indices.sort(key=lambda i: str(key_fn(items[i])))
        rng.shuffle(indices)
        n_heldout = max(1, round(len(indices) * heldout_ratio)) if len(indices) >= 2 else 0
        heldout_set = set(indices[:n_heldout])
        for i in indices:
            assignment[i] = "held_out" if i in heldout_set else "dev"
    return assignment
