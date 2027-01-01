#!/usr/bin/env python3
"""A chain of benchmark questions on this Mac, each answered in a fresh run (the paper's hand-over).

Only the first question is visible to the model. Its code calls `unlock(answer)`; a right answer
(by the benchmark's own scoring, two attempts) releases the next question, and `handoff(package)`
starts a fresh run on it: a new box, a new conversation. See bonsai/chain.py.

Everything is local: the 4-bit model with the adapter in llama.cpp, the loop in bonsai/rlm.py, and
every block of model-written code in a locked-down box that is removed afterwards. It is paced and
temperature-limited like `bonsai ask` unless --fast is given.

Needs the exported benchmark items (train/modal_app.py::export_items) in
~/.cache/pocket-rlm/loogle/items/, Docker running, and the box's image (bin/bonsai --box-setup).

Usage:
  python3 measure/chain_check.py                     # three questions the adapter answers quickly on its own
  python3 measure/chain_check.py 965 1211 1013 969
  python3 measure/chain_check.py --mode hint         # for an adapter not trained on hand-over: the paper's
                                                     # protocol text tells the model what to do
  python3 measure/chain_check.py --plain             # without the adapter

What to look at: whether each run calls unlock and handoff as it should, and what a run reads when
it continues after the run below it has finished (the model server keeps one conversation in memory,
so that one is read again from the start).
"""

import argparse
import datetime
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "measure"))

DATA = os.path.expanduser("~/.cache/pocket-rlm/loogle")


def load_tasks(items: list[int], score, data: str | None = None) -> list:
    """The exported benchmark items as tasks of a chain, each checked by the benchmark's scoring."""
    from bonsai import chain

    tasks = []
    for idx in items:
        with open(os.path.join(data or DATA, "items", f"{idx}.json")) as f:
            item = json.load(f)
        tasks.append(chain.Task(question=item["root_prompt"], context=item["context"], name=str(idx),
                                score=lambda answer, item=item: score(item, answer)))
    return tasks


def level_row(level: dict) -> dict:
    """What one run of the chain did, in numbers."""
    from bonsai import ask

    r = level["result"]
    root = [c for c in r.calls if c.get("root")]
    return {"stage": level["stage"], "item": level["name"], "answer": r.answer, "stop": r.stop, "error": r.error,
            "turns": r.turns, "sub_calls": r.sub_calls, "blocks_run": r.blocks_run, "seconds": round(r.seconds, 1),
            "tokens": ask.tokens(r.calls),
            # per turn of this run's own conversation: tokens read new, and tokens taken from the cache
            "root_read_by_turn": [c.get("read_tokens") for c in root],
            "root_reused_by_turn": [c.get("reused_tokens") for c in root]}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", type=int, default=[965, 1211, 1013])
    ap.add_argument("--mode", choices=("plain", "hint"), default="plain",
                    help="plain: for an adapter trained on the hand-over examples; hint: the protocol is spelled out")
    ap.add_argument("--plain", action="store_true", help="use the model without the trained adapter")
    ap.add_argument("--turns", type=int, default=20, help="most turns each run gets")
    ap.add_argument("--minutes", type=float, default=45, help="time limit for the whole chain")
    ap.add_argument("--history", choices=("auto", "template", "keep-think"), default=None)
    ap.add_argument("--fast", action="store_true", help="no pacing: about three times quicker, and the machine gets hot")
    ap.add_argument("--max-temp", type=float, default=None, metavar="CELSIUS")
    ap.add_argument("--data", default=DATA, help="where the exported items are")
    args = ap.parse_args(argv)

    from box_check import paper_scorer
    from bonsai import ask, chain, config
    from bonsai.box import lockdown, selftest
    from bonsai.client import ServerError
    from bonsai.energy import EnergyMeter
    from bonsai.server import Server, ServerStartError, adapter_file
    from bonsai.terminal import Terminal
    from bonsai.throttle import Throttle

    term = Terminal(sys.stdout)
    try:
        tasks = load_tasks(args.items, paper_scorer(), args.data)
    except OSError as e:
        term.line(f"an item is not exported yet ({e}); see train/modal_app.py::export_items")
        return 1
    ok, why = lockdown.ready()
    if not ok:
        term.line(why)
        return 1
    cfg = config.load()
    settings, cooling = cfg["ask"], cfg["cooling"]
    if args.max_temp is not None:
        cooling["max_temp"] = args.max_temp
    taken = ask.model_taken(cfg)          # the chat, another run or a test: this run's server would be a second copy
    if taken:
        term.line(taken)
        return 1
    adapter = adapter_file(cfg)
    use_adapter = bool(adapter) and not args.plain
    try:
        layout, warning = ask.history_layout(args.history or settings["history"], adapter if use_adapter else None)
        selftest.ensure()
    except (ask.WrongLayout, selftest.GuardrailError, lockdown.DockerError) as e:
        term.line(str(e))
        return 1
    term.line(f"A chain of {len(tasks)} questions: items {', '.join(t.name for t in tasks)}. The box is locked down. "
              f"Loading the model {'with' if use_adapter else 'without'} the adapter ...")
    if warning:
        term.line(warning)

    server = Server(ask.server_config(cfg), name=ask.SERVER_NAME, adapter_on=use_adapter)
    meter = EnergyMeter()
    meter.start()
    display = ask.Display(term, meter)
    throttle = Throttle(None)
    gate = chain.Gate(tasks)
    result = None

    def event(kind: str, d: dict) -> None:
        if kind == "level":
            term.line(f"\n━━ question {d['stage']} of {d['of']} (item {d['name']}), in a fresh run " + "━" * 20)
        elif kind == "unlock":
            term.line(term.dim(f"   the gate, on {d['answer'][:60]!r}: {d['reply']}"))
        elif kind == "level_end":
            term.line(term.dim(f"   the run on question {d['stage']} ended: {d['stop']}"))
        elif kind != "tool":
            display.event(kind, d)

    try:
        server.ensure()
        if not args.fast:
            throttle = Throttle(server.pid, burst_s=cooling["burst_seconds"], rest_ratio=cooling["rest"],
                                meter=meter if getattr(meter, "available", False) else None,
                                max_temp=cooling["max_temp"], max_fan_rpm=cooling["max_fan_rpm"],
                                max_hold_s=cooling["max_hold_seconds"], say=lambda text: term.line(term.dim("\n   " + text)))
            throttle.start()
        model = ask.PacedModel(server.client, throttle, on_text=display.text, history=layout)
        runner = chain.Chain(gate, model, mode=args.mode, max_seconds=args.minutes * 60, on_event=event,
                             run_options={"max_turns": args.turns, "stop_on_repeats": 2,
                                          "code_block_feedback": bool(settings["code_block_feedback"])})
        result = runner.run()
    except (ServerStartError, ServerError, lockdown.DockerError, selftest.GuardrailError) as e:
        term.line(str(e))
        return 1
    finally:
        throttle.close()
        server.stop()
        meter.stop()
        try:
            lockdown.remove_strays()
        except lockdown.DockerError:
            pass

    rows = [level_row(lv) for lv in result.levels if lv["result"] is not None]
    stats = result.stats
    term.line()
    term.line(f"{stats['passed']} of {len(tasks)} questions passed the gate" + (" (stopped by hand)" if result.stop == "interrupted" else "")
              + f"; unlock was called {result.tool_calls['unlock']} times and handoff {result.tool_calls['handoff']} times; "
              f"{result.seconds:.0f} s in all")
    for row in rows:
        t = row["tokens"]
        term.line(term.dim(f"  question {row['stage']} (item {row['item']}): {row['stop']}, {row['turns']} turns, "
                           f"{row['sub_calls']} sub-calls, {t['written']} tokens written; of its own conversation it read "
                           f"{t['root_read']} tokens and took {t['root_reused']} from the cache"))
    out_dir = os.path.join(ROOT, "measure", "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"chain_check-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    with open(path, "w") as f:
        json.dump({"items": args.items, "mode": args.mode, "adapter": os.path.basename(adapter) if use_adapter else None,
                   "history_layout": layout, "paced": not args.fast, "stop": result.stop, "seconds": round(result.seconds, 1),
                   "tool_calls": result.tool_calls, "gate": stats, "gate_log": gate.log, "levels": rows}, f, indent=1)
    term.line(term.dim(f"saved {path}"))
    transcripts = os.path.join(args.data, "local-runs", f"chain-{os.path.basename(path)[len('chain_check-'):-len('.json')]}")
    os.makedirs(transcripts, exist_ok=True)
    for lv in result.levels:
        if lv["result"] is not None:
            with open(os.path.join(transcripts, f"question-{lv['stage']}-item-{lv['name']}.json"), "w") as f:
                json.dump({"history": lv["result"].history, "calls": lv["result"].calls, "sub_log": lv["result"].sub_log}, f)
    term.line(term.dim(f"full transcripts (not for the repository): {transcripts}"))
    return 130 if result.stop == "interrupted" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
