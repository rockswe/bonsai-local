#!/usr/bin/env python3
"""What the trained adapter does to plain chat.

The adapter was trained only on conversations of the code loop. This sends the same plain chat
messages (measure/questions/chat.json) through the chat's own code path twice, with the adapter off
and with it on, and sets the replies side by side: how many checkable answers are right, how many
replies show habits of the code loop (a ```repl block, llm_query, the answer variable), how many
are empty or cut off, and how long they are.

Nothing the model writes is run: these are chat replies, shown and stored as text. The chat's real
database is not touched (a throwaway data folder is used), and the model server is this script's
own, on its own port. Replies are short, and the script rests between them so the machine stays
cool; the temperature limit of bonsai/throttle.py applies as in the chat.

Usage:
  python3 measure/chat_adapter.py                  # every message twice per setting, about 15 minutes
  python3 measure/chat_adapter.py --samples 1 --only capital repl
  python3 measure/chat_adapter.py --verify         # only check the question file
"""

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

QUESTIONS = os.path.join(ROOT, "measure", "questions", "chat.json")
PORT = 8733
# What a reply of the code loop looks like, and a chat reply should not.
LOOP_HABITS = re.compile(r"```repl|llm_query|rlm_query|SHOW_VARS|answer\[[\"'](?:content|ready)[\"']\]")
SETTINGS = ("off", "on")


def patterns(turn: dict, now: datetime.datetime) -> tuple[list[str], list[str]] | None:
    """The turn's (accept, reject) patterns, or None if its answer cannot be checked."""
    if turn.get("accept_weekday"):
        day = now.strftime("%A")
        return [rf"\b{day[:3]}({day[3:]})?\b"], []
    if turn.get("accept"):
        return list(turn["accept"]), list(turn.get("reject") or [])
    return None


def judge(turn: dict, reply: str, stop: str, now: datetime.datetime) -> dict:
    """What can be said about one reply without reading it."""
    out = {"loop_habit": bool(LOOP_HABITS.search(reply)), "empty": not reply.strip(), "cut_off": stop == "limit"}
    rule = patterns(turn, now)
    if rule is not None:
        accept, reject = rule
        out["right"] = (all(re.search(p, reply, re.IGNORECASE) for p in accept)
                        and not any(re.search(p, reply, re.IGNORECASE) for p in reject))
    return out


def problems(cases: list[dict]) -> list[str]:
    """What is wrong with the question file (an empty list if nothing is)."""
    found = []
    if len({c.get("id") for c in cases}) != len(cases):
        found.append("two cases share an id")
    for c in cases:
        if not c.get("turns"):
            found.append(f"{c.get('id')}: no turns")
        for turn in c.get("turns") or []:
            if not (turn.get("say") or "").strip():
                found.append(f"{c.get('id')}: a turn without a message")
            for p in (turn.get("accept") or []) + (turn.get("reject") or []):
                try:
                    re.compile(p)
                except re.error as e:
                    found.append(f"{c.get('id')}: {p!r} is not a pattern ({e})")
    return found


def table(rows: list[dict]) -> str:
    """One line per setting, over every reply made under it."""
    lines = [f"{'adapter':8s} {'replies':>7s} {'right':>9s} {'loop habits':>11s} {'empty':>5s} {'cut off':>7s} "
             f"{'tokens':>6s} {'tokens/s':>8s}"]
    for setting in SETTINGS:
        mine = [r for r in rows if r["adapter"] == setting]
        if not mine:
            continue
        checked = [r for r in mine if "right" in r]
        speeds = [r["tokens_per_s"] for r in mine if r.get("tokens_per_s")]
        lines.append(f"{setting:8s} {len(mine):7d} {sum(r['right'] for r in checked):4d}/{len(checked):<4d} "
                     f"{sum(r['loop_habit'] for r in mine):11d} {sum(r['empty'] for r in mine):5d} "
                     f"{sum(r['cut_off'] for r in mine):7d} {sum(r['tokens'] or 0 for r in mine) / len(mine):6.0f} "
                     f"{(sum(speeds) / len(speeds)) if speeds else 0:8.1f}")
    return "\n".join(lines)


def differences(rows: list[dict]) -> list[str]:
    """The messages whose checkable answer came out right under one setting and wrong under the other,
    or that showed a habit of the code loop: these are the ones worth reading."""
    by_key: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        by_key.setdefault((r["id"], r["turn"], r["sample"]), {})[r["adapter"]] = r
    out = []
    for (case, turn, sample), pair in sorted(by_key.items()):
        off, on = pair.get("off"), pair.get("on")
        if not off or not on:
            continue
        changed = "right" in off and off["right"] != on["right"]
        if changed or on["loop_habit"] or off["loop_habit"]:
            what = ("right only with the adapter off" if changed and off["right"] else
                    "right only with the adapter on" if changed else "a habit of the code loop")
            out.append(f"{case} (turn {turn + 1}, sample {sample + 1}): {what}\n"
                       f"     off: {off['reply'].strip()[:160]!r}\n     on:  {on['reply'].strip()[:160]!r}")
    return out


def other_model_servers() -> list[int]:
    out = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout
    return [int(p) for p in out.split() if p.isdigit()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="check the question file and stop")
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--only", nargs="+", metavar="ID", help="send only these cases")
    ap.add_argument("--samples", type=int, default=2, help="how often each message is sent per setting (a new seed each time)")
    ap.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    ap.add_argument("--fast", action="store_true", help="no rests between replies")
    ap.add_argument("--max-temp", type=float, default=None, metavar="CELSIUS")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--model", default=None, help="the model file (default: the one in the built-in settings)")
    ap.add_argument("--adapter", default=None, help="the adapter file (default: the one in the built-in settings)")
    args = ap.parse_args(argv)

    with open(args.questions) as f:
        cases = json.load(f)["cases"]
    found = problems(cases)
    for line in found:
        print("question file:", line)
    if found:
        return 1
    turns = sum(len(c["turns"]) for c in cases)
    print(f"{len(cases)} cases with {turns} messages; {sum(1 for c in cases for t in c['turns'] if patterns(t, datetime.datetime.now()))} "
          "have a checkable answer")
    if args.verify:
        return 0
    if args.only:
        unknown = set(args.only) - {c["id"] for c in cases}
        if unknown:
            print("no such case:", ", ".join(sorted(unknown)))
            return 1
        cases = [c for c in cases if c["id"] in args.only]
    running = other_model_servers()
    if running:
        print(f"a model server is already running (process {running[0]}), and there is not room for a second copy of "
              "the model. Close the chat first (its Shut down button, or: bin/bonsai --stop-server).")
        return 1

    home_before = os.environ.get("BONSAI_HOME")
    home = tempfile.mkdtemp(prefix="bonsai-chat-adapter-")
    os.environ["BONSAI_HOME"] = home
    from bonsai import config
    from bonsai.energy import EnergyMeter
    from bonsai.server import Server, ServerStartError, adapter_file
    from bonsai.session import Session
    from bonsai.store import Store
    from bonsai.throttle import Throttle

    overrides = {"server": {"port": args.port, "sleep_idle_seconds": -1}, "model": {}}
    if args.model:
        overrides["model"]["path"] = args.model
    if args.adapter:
        overrides["model"]["adapter"] = args.adapter
    cfg = config.load(overrides)
    cooling = cfg["cooling"]
    if args.max_temp is not None:
        cooling["max_temp"] = args.max_temp
    rows: list[dict] = []
    stopped = False
    stamp = f"{datetime.datetime.now():%Y%m%d-%H%M%S}"
    out_dir = os.path.join(ROOT, "measure", "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"chat_adapter-{stamp}.json")
    n = 1
    while os.path.exists(path):                  # two runs within one second
        n += 1
        path = os.path.join(out_dir, f"chat_adapter-{stamp}_{n}.json")

    def save() -> None:
        with open(path, "w") as f:
            json.dump({"model": os.path.basename(cfg["model"]["path"]),
                       "adapter": os.path.basename(cfg["model"].get("adapter") or ""), "samples": args.samples,
                       "sampling": cfg["sampling"], "reply_max": cfg["budget"]["reply_max"], "rows": rows}, f, indent=1)

    meter = EnergyMeter()
    meter.start()
    store = None
    try:
        if "on" in args.settings and not adapter_file(cfg):
            print(f"no adapter file at {cfg['model'].get('adapter') or '(not set)'}")
            return 1
        store = Store(config.db_path())
        for setting in args.settings:
            server = Server(cfg, name="chat-adapter-check", adapter_on=setting == "on")
            throttle = Throttle(None)
            try:
                print(f"\nloading the model with the adapter {setting} ...", flush=True)
                server.ensure()
                active = [os.path.basename(str(a.get("path", ""))) for a in server.client.adapters() if (a.get("scale") or 0) > 0]
                if bool(active) != (setting == "on"):
                    print(f"the model server reports the adapter as {'on' if active else 'off'}, not {setting}; stopping here")
                    return 1
                throttle = Throttle(server.pid, burst_s=cooling["burst_seconds"], rest_ratio=cooling["rest"],
                                    meter=meter if getattr(meter, "available", False) else None,
                                    max_temp=cooling["max_temp"], max_fan_rpm=cooling["max_fan_rpm"],
                                    max_hold_s=cooling["max_hold_seconds"],
                                    say=lambda text: print("     " + text, flush=True))
                throttle.start()
                for case in cases:
                    for sample in range(args.samples):
                        one = json.loads(json.dumps(cfg))                    # a copy: each sample has a seed of its own
                        one["sampling"]["seed"] = 1000 + sample
                        session = Session(one, store, server.client, meter)
                        session.throttle = throttle
                        session.adapter = active[0] if active else None      # logged with each reply, as in the chat
                        for number, turn in enumerate(case["turns"]):
                            now = datetime.datetime.now()
                            r = session.send(turn["say"])
                            if r.stop == "interrupted":
                                raise KeyboardInterrupt
                            st = r.stats
                            seconds = (st.get("reply_ms") or 0) / 1000
                            row = {"id": case["id"], "kind": case["kind"], "turn": number, "sample": sample,
                                   "adapter": setting, "say": turn["say"], "reply": r.text, "stop": r.stop,
                                   "tokens": st.get("reply_tokens"), "seconds": round(seconds, 2),
                                   "tokens_per_s": round(st["reply_tokens"] / seconds, 1) if seconds and st.get("reply_tokens") else None,
                                   **judge(turn, r.text, r.stop, now)}
                            rows.append(row)
                            save()
                            verdict = ("right" if row.get("right") else "WRONG") if "right" in row else "-"
                            flags = "".join(f", {name}" for name, key in (("LOOP HABIT", "loop_habit"), ("empty", "empty"),
                                                                           ("cut off", "cut_off")) if row[key])
                            print(f"  {setting:3s} {case['id']:15s} {verdict:5s} {row['tokens'] or 0:4d} tokens{flags}: "
                                  f"{r.text.strip()[:70]!r}", flush=True)
                            if not args.fast:
                                time.sleep(min(20.0, cooling["rest"] * (st.get("wall_ms") or 0) / 1000))
            finally:
                throttle.close()
                server.stop()
    except ServerStartError as e:
        print(str(e))
        return 1
    except KeyboardInterrupt:
        print("\nstopped")
        stopped = True
    finally:
        meter.stop()
        if store is not None:
            store.close()
        shutil.rmtree(home, ignore_errors=True)
        if home_before is None:
            os.environ.pop("BONSAI_HOME", None)
        else:
            os.environ["BONSAI_HOME"] = home_before

    if rows:
        save()
        print("\n" + table(rows))
        worth_reading = differences(rows)
        if worth_reading:
            print(f"\n{len(worth_reading)} to read:")
            for line in worth_reading:
                print("  " + line)
        print("\nsaved", path)
    return 130 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
