"""Choose a subset of the paper's 206-item LooGLE-v2 evaluation set that mirrors its mix of question kinds.

The paper's driver can take N items per kind, but the kinds are very uneven (36 items of one, 2 of
another), so an equal count per kind over-samples the rare ones and its average is not comparable
to the full set's. Here each kind contributes in proportion to its share, at least one item.

Within a kind the order is the driver's own seeded shuffle, so a larger fraction extends a smaller one.

  python3 train/cohort.py 0.25          # prints the item numbers, comma separated
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

MANIFEST = (Path(__file__).resolve().parent.parent
            / "harness-cg/environments/synthetic/loogle_v2/tools/eval_cohort.json")
SEED = 20261019   # the driver's default


def cohort_rows() -> list[dict]:
    return [r for r in json.loads(MANIFEST.read_text())["rows"] if r["pool"] == "eval"]


def shuffled_by_kind(rows: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """Each kind's items in the order the driver's --per-kind option would take them."""
    rng = random.Random(seed)
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        group = [r for r in rows if r["kind"] == kind]
        rng.shuffle(group)
        out[kind] = group
    return out


def proportional_subset(fraction: float, rows: list[dict] | None = None, seed: int = SEED) -> list[dict]:
    rows = cohort_rows() if rows is None else rows
    picked = []
    for group in shuffled_by_kind(rows, seed).values():
        n = max(1, math.floor(len(group) * fraction + 0.5))
        picked.extend(group[:n])
    return sorted(picked, key=lambda r: r["idx"])


if __name__ == "__main__":
    fraction = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
    subset = proportional_subset(fraction)
    print(",".join(str(r["idx"]) for r in subset))
    counts: dict[str, int] = {}
    for r in subset:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(f"{len(subset)} items: {counts}", file=sys.stderr)
