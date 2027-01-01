#!/usr/bin/env python3
"""The whole thing on this Mac: the trained model answers benchmark questions about long documents,
writing code that runs in the box.

For each question the local model (4-bit file plus the trained adapter, in llama.cpp) is the root
and the sub-model, the loop is bonsai/rlm.py, and every block of code the model writes runs in a
locked-down Docker container that is removed afterwards. Answers are scored with the paper's own
scoring function and set beside what the same model scored on Modal's GPUs.

The loop's settings are the ones of the Modal runs it is compared with: 12 turns, no message after
a reply without code, past replies written the way the adapter was trained with (its note file
says; the model's own template without one), the paper's text on the size of a sub-call, and no
request for a best answer at a limit. The last two can be switched to
what `bonsai ask` does (--sub-call-size real, --answer-at-limit). What differs is speed: the
model is paced and temperature-limited like `bonsai ask` (see bonsai/throttle.py) unless --fast is
given, and a question is given up after --minutes (the harness has no such limit).

Needs the exported benchmark items (train/modal_app.py::export_items) in
~/.cache/pocket-rlm/loogle/items/, Docker running, and the box's image (bin/bonsai --box-setup).

Usage:
  python3 measure/box_check.py 965 577 1722
  python3 measure/box_check.py --adapter ~/.cache/pocket-rlm/adapters/<file>.gguf --context 49152 965
  python3 measure/box_check.py --resume measure/results/box_check-<stamp>.json 965 577 1722
  python3 measure/box_check.py --answer-at-limit --sub-call-size real 965 577     # the loop as `bonsai ask` runs it
  python3 measure/watchdog.py -- python3 measure/box_check.py 965 577     # a long run nobody sits beside

Uses its own model server on its own port and a throwaway data folder; the chat app is not touched.
The result file is written after every question, so a stopped run loses nothing but the question
it was on, and --resume goes on from there. The same script runs on Modal, where the box is a
process of the rented container (train/modal_app.py::benchmark_items).
"""

import argparse
import asyncio
import datetime
import json
import os
import shutil
import sys
import tempfile
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "train"))

DATA = os.path.expanduser("~/.cache/pocket-rlm/loogle")
ADAPTER = os.path.expanduser("~/.cache/pocket-rlm/adapters/sft-loogle-a-epoch-3-lora-f16.gguf")
MODAL_RUN = os.path.join(ROOT, "train", "results", "q4-sft-a-e3-s54")
PORT = 8731
# What a result file made before these settings existed used; it does not name them.
SETTINGS_BEFORE = {"answer_at_limit": False, "sub_call_size": "paper", "history_layout": "template"}


def paper_scorer():
    """The benchmark's scoring function, loaded from the harness checkout without its heavy dependencies."""
    for name in ("verifiers", "datasets", "rlm_train"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["datasets"].Dataset = object
    sys.modules["datasets"].load_dataset = None
    sys.path.insert(0, os.path.join(ROOT, "harness-cg", "environments", "real", "loogle_v2"))
    from loogle_v2_real import env as loogle
    score = loogle._make_score(1e-3)
    return lambda info, answer: float(asyncio.run(score(info, {"rlm_final_answer": answer or ""})))


def load_item(idx: int) -> dict:
    with open(os.path.join(DATA, "items", f"{idx}.json")) as f:
        return json.load(f)


def tokens(calls: list[dict]) -> dict:
    out = {"root_in": 0, "root_out": 0, "sub_in": 0, "sub_out": 0, "read": 0, "largest_prompt": 0}
    for c in calls:
        who = "root" if c.get("root") else "sub"
        out[f"{who}_in"] += c.get("prompt_tokens") or 0
        out[f"{who}_out"] += c.get("reply_tokens") or 0
        out["read"] += c.get("read_tokens") or 0
        out["largest_prompt"] = max(out["largest_prompt"], c.get("prompt_tokens") or 0)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", type=int, default=[965, 577, 1722])
    ap.add_argument("--adapter", default=ADAPTER, help="the trained adapter in llama.cpp's format; 'none' for the plain model")
    ap.add_argument("--context", type=int, default=49152, help="tokens the server keeps room for, shared by two slots")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--minutes", type=float, default=30, help="give a question up after this long (0 = no limit)")
    ap.add_argument("--fast", action="store_true", help="no pacing: about three times quicker, and the machine gets hot")
    ap.add_argument("--max-temp", type=float, default=None, metavar="CELSIUS",
                    help="hold the model still while the CPU or GPU is hotter than this (default: from the config)")
    ap.add_argument("--resume", metavar="FILE", help="a result file of an earlier run: what it finished is not run again")
    ap.add_argument("--out", metavar="FILE", help="write the result file here; if it is there already, continue it "
                                                  "as --resume does")
    ap.add_argument("--answer-at-limit", action="store_true",
                    help="a question that stops at a limit with no answer is asked once for its best answer, as in "
                         "`bonsai ask`")
    ap.add_argument("--sub-call-size", choices=("paper", "real"), default="paper",
                    help="what the prompt says one sub-call can take: the paper's text, or what a slot of this "
                         "server really takes, as `bonsai ask` writes it")
    ap.add_argument("--model", default=None, help="the model file (default: the one in the built-in settings)")
    args = ap.parse_args(argv)

    from bonsai.box import lockdown, selftest
    ok, why = lockdown.ready()
    if not ok:
        print(why)
        return 1
    adapter = None if args.adapter == "none" else os.path.abspath(os.path.expanduser(args.adapter))
    if adapter and not os.path.exists(adapter):
        print(f"adapter file not found: {adapter}")
        return 1

    score = paper_scorer()
    import report
    modal = report.load(MODAL_RUN) if os.path.isdir(MODAL_RUN) else {}
    items = {}
    for idx in args.items:
        path = os.path.join(DATA, "items", f"{idx}.json")
        if not os.path.exists(path):
            print(f"item {idx} is not exported yet: see train/modal_app.py::export_items")
            return 1
        items[idx] = load_item(idx)
    agree = [i for i, row in modal.items() if os.path.exists(os.path.join(DATA, "items", f"{i}.json"))
             and "call_meter" in row]
    same = sum(1 for i in agree if abs(score(load_item(i), modal[i].get("final")) - modal[i]["reward"]) < 1e-9)
    print(f"scoring function check: it gives Modal's recorded score on {same} of {len(agree)} recorded answers")

    print("guardrail test before any model-written code runs:", flush=True)
    checks = selftest.run(thorough=False)
    for c in checks:
        print(f"  {'held  ' if c.ok else 'FAILED'}  {c.name}")
    if any(not c.ok for c in checks):
        print("the box is not locked down as expected; stopping here")
        return 1

    home_before = os.environ.get("BONSAI_HOME")
    home = tempfile.mkdtemp(prefix="bonsai-box-check-")
    os.environ["BONSAI_HOME"] = home

    def leave_home() -> None:                # the throwaway data folder goes, and the setting is put back as it was
        shutil.rmtree(home, ignore_errors=True)
        if home_before is None:
            os.environ.pop("BONSAI_HOME", None)
        else:
            os.environ["BONSAI_HOME"] = home_before

    from bonsai import ask, config, rlm
    from bonsai.energy import EnergyMeter
    from bonsai.server import Server, ServerStartError, held_elsewhere, model_servers
    from bonsai.throttle import Throttle

    overrides = {"server": {"port": PORT, "context": args.context, "sleep_idle_seconds": -1, "extra_args": ["-np", "2"]},
                 "chat": {"measure_energy": False}, "model": {"adapter": adapter or ""}}
    if args.model:
        overrides["model"]["path"] = args.model
    cfg = config.load(overrides)
    cooling = cfg["cooling"]
    if args.max_temp is not None:
        cooling["max_temp"] = args.max_temp
    try:                                         # past replies are written the way the adapter was trained with
        layout = ask.history_layout("auto", adapter)[0]
    except ask.WrongLayout as e:
        print(e)
        leave_home()
        return 1
    settings = {"adapter": os.path.basename(adapter) if adapter else None, "model": os.path.basename(cfg["model"]["path"]),
                "context": args.context, "max_turns": args.max_turns, "minutes": args.minutes, "paced": not args.fast,
                "answer_at_limit": args.answer_at_limit, "sub_call_size": args.sub_call_size, "history_layout": layout}

    stamp = f"{datetime.datetime.now():%Y%m%d-%H%M%S}"
    out_dir = os.path.join(ROOT, "measure", "results")
    continued = args.resume or (args.out if args.out and os.path.exists(args.out) else None)
    path = continued or args.out or os.path.join(out_dir, f"box_check-{stamp}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if continued or args.out:
        # the transcripts of one result file stay in one folder, named after the file
        name = os.path.splitext(os.path.basename(path))[0]
        stamp = name[len("box_check-"):] if name.startswith("box_check-") and len(name) > len("box_check-") else name
    rows = []
    if continued:
        with open(continued) as f:
            earlier = json.load(f)
        # one file, one group of settings (how fast the model was let run does not change what it writes)
        differ = [k for k in ("adapter", "model", "context", "max_turns", "minutes", "answer_at_limit", "sub_call_size",
                              "history_layout")
                  if earlier.get(k, SETTINGS_BEFORE.get(k)) != settings[k]
                  and not (k == "minutes" and "minutes" not in earlier)]
        if differ:
            print(f"that file was made with other settings ({', '.join(differ)}); start a new file for these")
            leave_home()
            return 1
        # a question that was cut short by hand or lost the model server says nothing about the model: it is run again
        rows = [r for r in earlier["rows"] if r.get("stop") not in ("interrupted", "model error")]
    done = {r["idx"] for r in rows}
    todo = {idx: item for idx, item in items.items() if idx not in done}
    if done:
        print(f"{len(done)} question(s) already in {os.path.basename(path)}; {len(todo)} to run")
    runs_dir = os.path.join(DATA, "local-runs", stamp)
    os.makedirs(runs_dir, exist_ok=True)

    def save() -> None:
        with open(path, "w") as f:
            json.dump({**settings, "cooling": dict(cooling) if not args.fast else None, "docker": docker_versions,
                       "image": lockdown.IMAGE, "rows": rows}, f, indent=1)

    held = model_servers() if todo else []
    if held:                                     # its own server would be a second copy of the model next to that one
        print(held_elsewhere(held))
        leave_home()
        return 1
    docker_versions = lockdown.versions()
    server = Server(cfg, adapter_on=bool(adapter))
    meter = EnergyMeter()
    meter.start()
    throttle = Throttle(None)
    stopped = False
    try:
        if todo:
            print(f"\nloading the model{' with the adapter' if adapter else ''} ...", flush=True)
            server.ensure()
            props = server.client.props()
            slot_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
            print(f"model server ready: {props.get('total_slots')} slots of {slot_ctx} tokens each")
            if adapter:
                seen = [(os.path.basename(str(a.get("path", ""))), a.get("scale")) for a in server.client.adapters()]
                print("adapter:", seen)
                if [name for name, scale in seen if (scale or 0) > 0] != [os.path.basename(adapter)]:
                    print("the model server does not report the adapter as switched on; stopping here")
                    return 1
            if not args.fast:
                watching = meter if getattr(meter, "available", False) else None
                throttle = Throttle(server.pid, burst_s=cooling["burst_seconds"], rest_ratio=cooling["rest"], meter=watching,
                                    max_temp=cooling["max_temp"], max_fan_rpm=cooling["max_fan_rpm"],
                                    max_hold_s=cooling["max_hold_seconds"],
                                    say=lambda text: print("           " + text, flush=True))
                throttle.start()
                limit = f", held still above {cooling['max_temp']:g} °C" if cooling["max_temp"] and watching else ""
                print(f"paced: {cooling['burst_seconds']:g} s of work, then {cooling['rest']:g} s of rest for each second "
                      f"worked{limit}")
            else:
                print("NOT paced (--fast): the machine will get hot")
        model = ask.PacedModel(server.client, throttle, history=layout) if todo else None

        for idx, item in todo.items():
            print(f"\nitem {idx}: {item['loogle_source']} / {item['loogle_task']}, document of "
                  f"{len(item['context']):,} characters", flush=True)

            def progress(kind: str, d: dict) -> None:
                if kind == "reply":
                    print(f"  turn {d['turn']:2d}: the model wrote {d.get('reply_tokens') or 0} tokens in "
                          f"{(d.get('wall_ms') or 0) / 1000:.0f} s (read {d.get('read_tokens') or 0} of "
                          f"{d.get('prompt_tokens') or 0} prompt tokens)", flush=True)
                elif kind == "sub":
                    print(f"           sub-call: {d.get('prompt_tokens') or 0} tokens in, {d.get('reply_tokens') or 0} "
                          f"out, {(d.get('wall_ms') or 0) / 1000:.0f} s", flush=True)
                elif kind == "limit":
                    print(f"           stopped at the {d['stop']}: one more request, for the best answer so far",
                          flush=True)
                elif kind == "output":
                    first = (d["text"].strip().splitlines() or [""])[-1][:110] if d["blocks"] else "(no code block)"
                    print(f"           ran {d['blocks']} block(s) in the box; output ends: {first}", flush=True)

            mark = meter.mark()
            rested, holds, throttle.hottest = throttle.rested_s, throttle.holds, 0.0
            result = rlm.run(item["root_prompt"], item["context"], model, max_turns=args.max_turns,
                             max_seconds=args.minutes * 60 if args.minutes else None, on_event=progress,
                             sub_call_tokens=model.sub_call_room() if args.sub_call_size == "real" else None,
                             answer_at_limit=args.answer_at_limit)
            if result.stop == "interrupted":
                print("\nstopped by Ctrl-C")
                stopped = True
                break
            power = meter.window(mark, meter.mark())
            reward = score(item, result.answer)
            row = {"idx": idx, "source": item["loogle_source"], "task": item["loogle_task"], "reward": reward,
                   "answer": result.answer, "at_limit": result.at_limit, "gold": item["gold_answer"],
                   "stop": result.stop, "error": result.error,
                   "turns": result.turns, "sub_calls": result.sub_calls, "blocks_run": result.blocks_run,
                   "seconds": round(result.seconds, 1), "rested_seconds": round(throttle.rested_s - rested, 1),
                   "heat_holds": throttle.holds - holds, "hottest_c": round(throttle.hottest, 1) or None,
                   "tokens": tokens(result.calls), "power": power, "box": result.box}
            if idx in modal:
                m = modal[idx]
                row["modal"] = {"reward": m["reward"], "turns": m.get("iterations"), "sub_calls": m.get("sub_calls"),
                                "seconds": m.get("seconds"), "answer": m.get("final")}
            rows.append(row)
            save()
            with open(os.path.join(runs_dir, f"{idx}.json"), "w") as f:
                json.dump({"row": row, "history": result.history, "sub_log": result.sub_log, "calls": result.calls}, f)
            was = f"; on Modal: score {row['modal']['reward']:g} in {row['modal']['turns']} turns" if "modal" in row else ""
            heat = f", hottest {row['hottest_c']:g} °C" if row["hottest_c"] else ""
            print(f"  -> {'answered' if result.answer is not None else 'no answer'} ({result.stop}"
                  f"{': ' + str(result.error)[:200] if result.error else ''}): {str(result.answer)[:100]!r}, expected "
                  f"{item['gold_answer'][:60]!r}, score {reward:g}, {result.turns} turns, {result.sub_calls} sub-calls, "
                  f"{result.seconds:.0f} s of which {row['rested_seconds']:.0f} s resting{heat}{was}", flush=True)
    except ServerStartError as e:
        print(str(e))
        return 1
    except KeyboardInterrupt:
        print("\nstopped by Ctrl-C")
        stopped = True
    finally:
        throttle.close()
        server.stop()
        meter.stop()
        leave_home()
        left = lockdown.remove_strays()
        if left:
            print(f"removed {left} box(es) that were still running")

    if rows:
        save()
        print("\n" + summary_line(rows))
        print("saved", path, "\nfull transcripts (not for the repository):", runs_dir)
    if stopped:
        print("stopped; what was finished is saved, and --resume continues it")
    return 130 if stopped else 0


def summary_line(rows: list[dict]) -> str:
    """The score over the questions run, beside Modal's on the same ones, and what a question cost here."""
    n = len(rows)
    worked = [r["seconds"] - (r.get("rested_seconds") or 0) for r in rows]
    line = f"{n} question(s) through this loop: score {sum(r['reward'] for r in rows) / n * 100:.0f}"
    if all("modal" in r for r in rows):
        line += (" (the same questions through the paper's harness on Modal: "
                 f"{sum(r['modal']['reward'] for r in rows) / n * 100:.0f})")
    line += (f", {sum(1 for r in rows if r['answer'] is not None)} answered, "
             f"{sum(r['seconds'] for r in rows) / n:.0f} s per question of which {sum(worked) / n:.0f} s at work")
    asked = [r for r in rows if r.get("at_limit")]
    if asked:
        line += (f", {len(asked)} of the answers given only when asked at a limit "
                 f"({sum(1 for r in asked if r['reward'] > 0)} of them scored)")
    out_of_time = sum(1 for r in rows if r["stop"] == "time limit" and r["answer"] is None)
    if out_of_time:
        line += f", {out_of_time} given up at the time limit"
    return line


if __name__ == "__main__":
    sys.exit(main())
