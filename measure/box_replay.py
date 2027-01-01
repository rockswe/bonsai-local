#!/usr/bin/env python3
"""Does the local loop behave exactly like the paper's harness?

Takes runs the harness recorded on Modal and replays them here: the model's recorded replies are
fed to the local loop one by one, its code runs in the box on the same document, and sub-calls get
their recorded answers. Every message the local loop builds for the model must equal, character
for character, the message the harness built. No model is needed.

The code that runs is what the trained model wrote during those recorded runs. It runs inside the
box only, after the box's guardrail test has passed.

Needs the exported items and transcripts (see train/modal_app.py::export_items):
  ~/.cache/pocket-rlm/loogle/items/<number>.json
  ~/.cache/pocket-rlm/loogle/traces/trace_<number>.json

Usage:
  python3 measure/box_replay.py            # every item that has both files
  python3 measure/box_replay.py 965 577
"""

import datetime
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bonsai import rlm  # noqa: E402

DATA = os.path.expanduser("~/.cache/pocket-rlm/loogle")


class Mismatch(Exception):
    pass


# In an error report the worker's own file name is random and its line numbers belong to the worker, not the model.
WORKER_FRAME = re.compile(r'File "/tmp/rlm_worker_\w+\.py", line \d+, in ')


def plain(messages: list[dict]) -> list[tuple[str, str]]:
    return [(m["role"], WORKER_FRAME.sub('File "<worker>", line N, in ',
                                         m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])))
            for m in messages]


def same_but_reordered(a: str, b: str) -> bool:
    """The same characters in a different order: what printing a Python set gives from one run to the next."""
    return a != b and len(a) == len(b) and sorted(a) == sorted(b)


def compare(want: list[tuple[str, str]], got: list[tuple[str, str]]) -> tuple[str | None, int]:
    """(what differs or None, how many messages differ only in the order of their content)."""
    reordered = 0
    for i, (w, g) in enumerate(zip(want, got)):
        if w == g:
            continue
        if w[0] == g[0] and same_but_reordered(w[1], g[1]):
            reordered += 1
            continue
        return f"message {i} ({w[0]} recorded, {g[0]} local) differs " + first_difference(w[1], g[1]), reordered
    if len(want) != len(got):
        return f"{len(want)} messages recorded, {len(got)} local", reordered
    return None, reordered


def first_difference(a: str, b: str) -> str:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return (f"at character {n} of {len(a)} (recorded) / {len(b)} (local)\n"
            f"      recorded: {a[max(0, n - 60):n + 100]!r}\n      local:    {b[max(0, n - 60):n + 100]!r}")


class Recorded:
    """Stands in for the model: returns what the model said in the recorded run, and checks what it is asked."""

    def __init__(self, trace: dict):
        self.steps = trace["trajectory"]
        self.turn = 0
        self.answers: dict[str, list[str]] = {}
        for call in trace.get("complete_sub_calls") or []:
            prompt = call["prompt_messages"][-1]["content"]
            self.answers.setdefault(prompt, []).append(call["response"].get("content") or "")
        self.unknown_sub_prompts = 0

    def root(self, messages: list[dict]) -> dict:
        if self.turn >= len(self.steps):
            raise Mismatch(f"the local loop asked for turn {self.turn + 1}, but the recorded run ended after "
                           f"{len(self.steps)}")
        step = self.steps[self.turn]
        why, _ = compare(plain(step["prompt"]), plain(messages))
        if why:
            raise Mismatch(f"turn {self.turn + 1}: {why}")
        self.turn += 1
        return {"text": step["completion"][-1]["content"]}

    def sub(self, prompt: str) -> dict:
        waiting = self.answers.get(prompt)
        if not waiting:
            self.unknown_sub_prompts += 1
            raise Mismatch(f"a sub-call the recorded run never made ({len(prompt)} chars): {prompt[:160]!r}")
        return {"text": waiting.pop(0)}


def replay(idx: int) -> dict:
    item = json.load(open(os.path.join(DATA, "items", f"{idx}.json")))
    trace = json.load(open(os.path.join(DATA, "traces", f"trace_{idx}.json")))
    model = Recorded(trace)
    started = time.monotonic()
    out = {"idx": idx, "source": item["loogle_source"], "task": item["loogle_task"], "turns": len(trace["trajectory"]),
           "sub_calls": len(trace.get("complete_sub_calls") or [])}
    try:
        result = rlm.run(item["root_prompt"], item["context"], model, max_turns=12)
    except Mismatch as e:
        return {**out, "identical": False, "why": str(e), "seconds": round(time.monotonic() - started, 1)}
    got = plain(result.history)
    why, reordered = compare(plain(trace["history"]), got)
    if result.error:
        why = f"the local loop stopped: {result.stop}: {result.error}"
    left = sum(len(v) for v in model.answers.values())
    if why is None and left:
        why = f"{left} recorded sub-calls were never asked for locally"
    return {**out, "identical": why is None, "why": why, "reordered_messages": reordered,
            "answer": result.answer, "stop": result.stop,
            "blocks_run": result.blocks_run, "messages": len(got), "chars_compared": sum(len(c) for _, c in got),
            "box": result.box, "seconds": round(time.monotonic() - started, 1)}


def main() -> int:
    wanted = [int(a) for a in sys.argv[1:]]
    if not wanted:
        have = {int(f[:-5]) for f in os.listdir(os.path.join(DATA, "items")) if f.endswith(".json")}
        have &= {int(f[6:-5]) for f in os.listdir(os.path.join(DATA, "traces")) if f.startswith("trace_")}
        wanted = sorted(have)
    rows = []
    for idx in wanted:
        r = replay(idx)
        rows.append(r)
        verdict = "DIFFERENT" if not r["identical"] else "identical" if not r.get("reordered_messages") else (
            f"identical, except that {r['reordered_messages']} message(s) list a Python set in another order")
        print(f"item {idx:5d}  {r['source']:8s} {r['turns']:2d} turns, {r['sub_calls']} sub-calls: {verdict}"
              + (f"  ({r.get('messages')} messages, {r.get('chars_compared', 0):,} characters, "
                 f"{r.get('blocks_run')} blocks run in the box, {r['seconds']} s)" if r["identical"] else ""), flush=True)
        if not r["identical"]:
            print("    " + str(r["why"]))
    same = sum(r["identical"] for r in rows)
    print(f"\n{same} of {len(rows)} recorded runs reproduced exactly")
    out_dir = os.path.join(ROOT, "measure", "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"box_replay-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", path)
    return 0 if same == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
