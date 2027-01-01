#!/usr/bin/env python3
"""How much of its own conversation does the model read again each turn, in the two prompt layouts?

Takes runs the trained model made on Modal (the recorded conversations, turn by turn) and feeds
their prompts to the model server on this Mac the way a live run would, once in each layout:

  template     the model's own chat template writes the conversation. It leaves the empty think
               block out of past replies, so each new prompt differs from what the server holds at
               the start of the newest reply.
  keep-think   bonsai/prompt.py writes it. Past replies stay exactly as generated, so a new prompt
               only adds text at the end.

Nothing is generated: after each prompt the recorded reply is read in as well, which leaves the
server holding what it would hold after writing that reply itself. The numbers are the server's
own count of tokens it had to read for each prompt and tokens it took from its cache. Reading a
prompt in without wanting a reply costs a few tokens of re-reading on the next request (see
bonsai/client.py::warm), in both layouts alike.

So that one layout cannot borrow from the other, the model server is started afresh for each
layout and its store of set-aside prompts (--cache-ram) is switched off. The first prompt of a
conversation is the same text in both layouts and must cost the same to read; the script says so
if it does not.

Needs the model file and the recorded runs (~/.cache/pocket-rlm/loogle/traces/). No box, no
Docker, and no code is run. The model reads for about a minute per conversation; it is paced like
`bonsai ask` unless --fast is given.

Usage:
  python3 measure/ask_cache.py                 # three short recorded runs
  python3 measure/ask_cache.py 577 559 1107
  python3 measure/ask_cache.py --adapter       # with the trained adapter loaded (the counts do not depend on it)
"""

import argparse
import datetime
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA = os.path.expanduser("~/.cache/pocket-rlm/loogle")
PORT = 8732
LAYOUTS = ("template", "keep-think")


def recorded_turns(idx: int, data: str | None = None) -> list[tuple[list[dict], str]]:
    """(the messages the model was shown, what it replied) for each turn of a recorded run."""
    with open(os.path.join(data or DATA, "traces", f"trace_{idx}.json")) as f:
        trace = json.load(f)
    turns = []
    for step in trace["trajectory"]:
        messages = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])}
                    for m in step["prompt"]]
        turns.append((messages, step["completion"][-1]["content"] or ""))
    return turns


def replay(client, turns: list[tuple[list[dict], str]], layout: str, working=None) -> list[dict]:
    """Feed one conversation's prompts to the server in a layout. One row per turn."""
    from contextlib import nullcontext

    from bonsai import prompt

    working = working or nullcontext
    client.warm("Something else entirely.", slot=0)      # start from a slot that holds none of the conversation
    rows = []
    for messages, reply in turns:
        text = prompt.conversation(messages) if layout == "keep-think" else client.apply_template(messages, thinking=False)
        with working():
            read = client.warm(text, slot=0)
            client.warm(text + reply, slot=0)         # the server now holds what it would after writing this reply
        rows.append({"prompt_tokens": read.get("prompt_tokens"), "read_tokens": read.get("read_tokens"),
                     "reused_tokens": read.get("reused_tokens"), "read_ms": read.get("read_ms"),
                     "reply_tokens": client.count(reply)})
    return rows


def summary(rows: list[dict]) -> dict:
    """Totals over one conversation: what was read, and how much of that was the newest reply once more."""
    read = sum(r["read_tokens"] or 0 for r in rows)
    # with nothing read twice, a turn reads what the prompt gained since the turn before, less the reply the server wrote itself
    new = [(rows[0]["prompt_tokens"] or 0)] + [max(0, (b["prompt_tokens"] or 0) - (a["prompt_tokens"] or 0) - a["reply_tokens"])
                                               for a, b in zip(rows, rows[1:])]
    return {"turns": len(rows), "last_prompt_tokens": rows[-1]["prompt_tokens"], "tokens_read": read,
            "tokens_new": sum(new), "tokens_read_again": max(0, read - sum(new)),
            "first_prompt_read": rows[0]["read_tokens"] or 0,
            "replies_tokens": sum(r["reply_tokens"] for r in rows[:-1]),
            "seconds_reading": round(sum(r["read_ms"] or 0 for r in rows) / 1000, 1)}


def borrowed(row: dict, slack: int = 16) -> bool:
    """True if the first prompt, which is the same text in both layouts, did not cost the same to read in both:
    a sign that the server took part of one layout's prompt from what it had kept of the other's."""
    return abs(row["template"]["first_prompt_read"] - row["keep-think"]["first_prompt_read"]) > slack


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", type=int, default=[965, 1211, 577])
    ap.add_argument("--adapter", action="store_true", help="load the trained adapter named in the config")
    ap.add_argument("--fast", action="store_true", help="no pacing")
    ap.add_argument("--data", default=DATA, help="where the recorded runs are")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args(argv)

    from bonsai import ask, config
    from bonsai.energy import EnergyMeter
    from bonsai.server import Server, ServerStartError
    from bonsai.throttle import Throttle

    conversations = {}
    for idx in args.items:
        try:
            conversations[idx] = recorded_turns(idx, args.data)
        except OSError:
            print(f"no recorded run for item {idx} in {args.data}/traces")
            return 1
    cfg = config.load()
    taken = ask.model_taken(cfg)          # the chat, a run or another test: this one's server would be a second copy
    if taken:
        print(taken)
        return 1
    cfg["ask"]["port"] = args.port
    cfg["server"]["cache_ram_mb"] = 0                           # no store of set-aside prompts to borrow from
    home = tempfile.mkdtemp(prefix="bonsai-cache-check-")       # this server's log and process-id file
    home_before = os.environ.get("BONSAI_HOME")
    os.environ["BONSAI_HOME"] = home
    cooling = cfg["cooling"]
    meter = EnergyMeter()
    meter.start()
    results = {idx: {"idx": idx} for idx in conversations}
    stopped = False
    try:
        for layout in LAYOUTS:
            if stopped:
                break
            # a server of its own for each layout: nothing one layout read is there when the other starts
            server = Server(ask.server_config(cfg), name="cache-check-server", adapter_on=args.adapter)
            throttle = Throttle(None)
            try:
                print(f"loading the model for the {layout} layout ...", flush=True)
                server.ensure()
                if not args.fast:                               # paced and temperature-limited, as `bonsai ask` is
                    throttle = Throttle(server.pid, burst_s=cooling["burst_seconds"], rest_ratio=cooling["rest"],
                                        meter=meter if getattr(meter, "available", False) else None,
                                        max_temp=cooling["max_temp"], max_fan_rpm=cooling["max_fan_rpm"],
                                        max_hold_s=cooling["max_hold_seconds"],
                                        say=lambda text: print("   " + text, flush=True))
                    throttle.start()
                for idx, turns in conversations.items():
                    got = summary(replay(server.client, turns, layout, throttle.working))
                    results[idx][layout] = got
                    print(f"   item {idx}: {got['turns']} turns, read {got['tokens_read']} tokens, "
                          f"{got['tokens_read_again']} of them a second time, {got['seconds_reading']} s", flush=True)
            except KeyboardInterrupt:
                print("\nstopped")
                stopped = True
            finally:
                throttle.close()
                server.stop()
    except ServerStartError as e:
        print(str(e))
        return 1
    finally:
        meter.stop()
        shutil.rmtree(home, ignore_errors=True)
        if home_before is None:
            os.environ.pop("BONSAI_HOME", None)
        else:
            os.environ["BONSAI_HOME"] = home_before

    rows = [r for r in results.values() if all(layout in r for layout in LAYOUTS)]
    if not rows:
        return 130 if stopped else 1
    print()
    for row in rows:
        a, b = row["template"], row["keep-think"]
        print(f"item {row['idx']}: {a['turns']} turns, last prompt {a['last_prompt_tokens']} tokens, replies "
              f"{a['replies_tokens']} tokens\n"
              f"   template:   read {a['tokens_read']:6d} tokens, {a['tokens_read_again']:5d} of them a second time, "
              f"{a['seconds_reading']} s\n"
              f"   keep-think: read {b['tokens_read']:6d} tokens, {b['tokens_read_again']:5d} of them a second time, "
              f"{b['seconds_reading']} s")
        if borrowed(row):
            print(f"   CAUTION: the first prompt cost {a['first_prompt_read']} tokens in one layout and "
                  f"{b['first_prompt_read']} in the other. It is the same text, so the server reused something it "
                  "should not have had; do not trust this item's numbers.")
    out_dir = os.path.join(ROOT, "measure", "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"ask_cache-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    with open(path, "w") as f:
        json.dump({"model": os.path.basename(cfg["model"]["path"]), "adapter": args.adapter, "paced": not args.fast,
                   "rows": rows}, f, indent=1)
    total = {layout: sum(r[layout]["tokens_read"] for r in rows) for layout in LAYOUTS}
    print(f"\nall {len(rows)} conversations: {total['template']} tokens read with the model's template, "
          f"{total['keep-think']} with replies kept as generated")
    print("saved", path)
    return 130 if stopped else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
