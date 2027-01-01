"""Summarize one LooGLE-v2 run, or compare two runs item by item.

  python3 train/report.py train/results/baseline-s54
  python3 train/report.py train/results/baseline-s54 train/results/sft-loogle-a-e3-s54
  python3 train/report.py --solved train/results/sft-a-e3-all train/results/q4-sft-a-e3-s54

A run folder is what the paper's driver writes: rows.jsonl (one line per item) and a trace per item.
--solved prints the numbers of the items that every listed run answered with a full score, comma
separated: the items to build chains from (train/modal_app.py::chains).
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

FAMILIES = {"fin": "finance", "code": "code", "game": "game"}
UNFINISHED = "did not finish before the run was stopped"


def load(run_dir: str) -> dict[int, dict]:
    """The run's items by number. An item the run was asked to do but never finished counts as a failure."""
    rows = [json.loads(line) for line in Path(run_dir, "rows.jsonl").read_text().splitlines() if line.strip()]
    by_idx = {r["idx"]: r for r in rows}
    config = Path(run_dir, "config.json")
    if config.exists():
        for item in json.loads(config.read_text()).get("cohort") or []:
            if item["idx"] not in by_idx:
                by_idx[item["idx"]] = {**item, "reward": 0.0, "final": None, "error": UNFINISHED, "call_meter": []}
    return by_idx


def family(row: dict) -> str:
    return FAMILIES.get(row["kind"].split("-")[0], row["kind"])


def tokens(row: dict) -> dict:
    """Tokens the model read and wrote for this item, split into the root's turns and the sub-calls."""
    out = {"root_in": 0, "root_out": 0, "sub_in": 0, "sub_out": 0, "root_calls": 0, "sub_calls": 0}
    for c in row.get("call_meter") or []:
        usage = c.get("usage") or {}
        who = "root" if c.get("root") else "sub"
        out[f"{who}_in"] += usage.get("prompt_tokens") or 0
        out[f"{who}_out"] += usage.get("completion_tokens") or 0
        out[f"{who}_calls"] += 1
    return out


def interval(p: float, n: int) -> float:
    """Half-width of a rough 95% interval for a mean score p over n items."""
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n) if n else 0.0


def summarize(rows: dict[int, dict]) -> dict:
    rs = list(rows.values())
    n = len(rs)
    score = statistics.mean(r["reward"] for r in rs)
    ran = [r for r in rs if r.get("error") != UNFINISHED] or rs      # effort numbers describe items that ran
    tk = [tokens(r) for r in ran]
    return {
        "items": n,
        "score": score,
        "plus_minus": interval(score, n),
        "answered": sum(1 for r in rs if r.get("final")) / n,
        "errors": sum(1 for r in rs if r.get("error")),
        "median_turns": statistics.median(r.get("iterations") or 0 for r in ran),
        "median_sub_calls": statistics.median(r.get("sub_calls") or 0 for r in ran),
        "median_seconds": statistics.median(r.get("seconds") or 0 for r in ran),
        "root_out_tokens_per_item": statistics.mean(t["root_out"] for t in tk),
        "root_in_tokens_per_item": statistics.mean(t["root_in"] for t in tk),
        "sub_in_tokens_per_item": statistics.mean(t["sub_in"] for t in tk),
        "sub_out_tokens_per_item": statistics.mean(t["sub_out"] for t in tk),
        "largest_single_prompt_tokens": max((max(((c.get("usage") or {}).get("prompt_tokens") or 0)
                                                 for c in (r.get("call_meter") or [{}])) for r in ran), default=0),
    }


def by_group(rows: dict[int, dict], key) -> dict[str, tuple[int, float]]:
    groups: dict[str, list[float]] = {}
    for r in rows.values():
        groups.setdefault(key(r), []).append(r["reward"])
    return {k: (len(v), statistics.mean(v)) for k, v in sorted(groups.items())}


def print_run(name: str, rows: dict[int, dict]) -> None:
    s = summarize(rows)
    print(f"\n{name}: {s['items']} items")
    print(f"  score            {100 * s['score']:.1f}  (± {100 * s['plus_minus']:.0f} at this sample size)")
    unfinished = sum(1 for r in rows.values() if r.get("error") == UNFINISHED)
    print(f"  gave an answer   {100 * s['answered']:.0f}%   errors: {s['errors']}"
          + (f" (of which {unfinished} cut off unfinished, counted as wrong)" if unfinished else ""))
    print(f"  median per item  {s['median_turns']:.0f} turns, {s['median_sub_calls']:.0f} sub-calls, "
          f"{s['median_seconds']:.0f} s")
    print(f"  tokens per item  root wrote {s['root_out_tokens_per_item']:.0f}, root read "
          f"{s['root_in_tokens_per_item']:.0f}, sub-calls read {s['sub_in_tokens_per_item']:.0f}, "
          f"sub-calls wrote {s['sub_out_tokens_per_item']:.0f}")
    print(f"  largest prompt   {s['largest_single_prompt_tokens']} tokens")
    print("  by family:", ", ".join(f"{k} {100 * m:.0f} (n={n})" for k, (n, m) in by_group(rows, family).items()))
    print("  by kind:  ", ", ".join(f"{k} {100 * m:.0f} (n={n})"
                                    for k, (n, m) in by_group(rows, lambda r: r["kind"]).items()))


def compare(a_name: str, a: dict[int, dict], b_name: str, b: dict[int, dict]) -> None:
    shared = sorted(set(a) & set(b))
    if not shared:
        print("\nthe two runs share no items")
        return
    da = statistics.mean(a[i]["reward"] for i in shared)
    db = statistics.mean(b[i]["reward"] for i in shared)
    better = sum(1 for i in shared if b[i]["reward"] > a[i]["reward"])
    worse = sum(1 for i in shared if b[i]["reward"] < a[i]["reward"])
    print(f"\non the {len(shared)} items both ran: {a_name} {100 * da:.1f} -> {b_name} {100 * db:.1f}")
    print(f"  {b_name} better on {better}, worse on {worse}, same on {len(shared) - better - worse}")
    # exact sign test on the items that changed: chance of a split at least this lopsided if neither were better
    n, k = better + worse, max(better, worse)
    if n:
        tail = sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n
        p_value = min(1.0, 2 * tail)
        print(f"  sign test on the {n} that changed: " + ("p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"))


def solved(runs: list[dict[int, dict]]) -> list[int]:
    """Items every one of the runs scored in full. An item a run did not include counts for that run:
    a run on a sample says nothing against the others."""
    seen = sorted(set().union(*runs))
    return [i for i in seen if all(r[i]["reward"] >= 0.999 for r in runs if i in r)]


def main(argv: list[str]) -> int:
    if not argv or argv == ["--solved"]:
        print(__doc__)
        return 1
    if argv[0] == "--solved":
        items = solved([load(d) for d in argv[1:]])
        print(",".join(map(str, items)))
        print(f"{len(items)} items", file=sys.stderr)
        return 0
    runs = [(Path(d).name, load(d)) for d in argv]
    for name, rows in runs:
        print_run(name, rows)
    if len(runs) == 2:
        compare(runs[0][0], runs[0][1], runs[1][0], runs[1][1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
