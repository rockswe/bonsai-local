#!/usr/bin/env python3
"""End-to-end check of chat mode against the real model.

Runs scripted conversations through the same Session the terminal uses and checks the design's
promises: the prompt stays bounded, normal turns only read what is new, trims are re-read in the
background, nothing is lost from the store. Uses a throwaway data folder, so the real chat
database is not touched. Starts a model server of its own, and does not start while another one
is running, the chat's among them: two copies of the model do not fit in memory.

Usage (from the project folder):
  python3 measure/chat_check.py                  # everything, about 5 minutes
  python3 measure/chat_check.py --only stop,think

Sections: long (18-turn conversation with trims), stop (interrupting a reply), think (one
message with thinking on), ab (the two ways of writing past replies into the prompt).
"""

import argparse
import datetime
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

SECTIONS = ("long", "stop", "think", "ab")
QUESTIONS = [
    "For later: my staging server listens on port 8443. Just say noted.",
    "In one sentence, what is a mutex?",
    "In one sentence, what is a semaphore?",
    "Name three sorting algorithms, comma separated.",
    "In one sentence, why do sourdough starters smell sour?",
    "What is 12 times 12? Number only.",
    "In one sentence, what does DNS do?",
    "Give one tip for learning guitar, one sentence.",
    "In one sentence, what is a race condition?",
    "Name two planets with rings.",
    "In one sentence, what is a hash table?",
    "What is the capital of Portugal? One word.",
    "In one sentence, what is a deadlock?",
    "Give one tip for better sleep, one sentence.",
    "In one sentence, what is TCP?",
    "Name three primary colours, comma separated.",
    "In one sentence, what is recursion?",
    "What is 9 squared? Number only.",
]
CODE_WORDS = ["lantern", "harbour", "cobalt", "thimble", "saffron", "glacier", "pepper", "violin"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(SECTIONS), help="comma-separated sections to run")
    ap.add_argument("--keep", action="store_true", help="keep the throwaway data folder for inspection")
    args = ap.parse_args()
    sections = [x.strip() for x in args.only.split(",") if x.strip()]
    unknown = set(sections) - set(SECTIONS)
    if unknown:
        ap.error(f"unknown sections: {sorted(unknown)}")

    home = tempfile.mkdtemp(prefix="bonsai-check-")
    os.environ["BONSAI_HOME"] = home
    from bonsai import config
    from bonsai.energy import EnergyMeter
    from bonsai.server import Server, held_elsewhere, model_servers
    from bonsai.session import Session
    from bonsai.store import Store

    held = model_servers()
    if held:              # the chat's server too: a check run on it would share it with the chat, or replace it
        print(held_elsewhere(held))
        return 1
    # a small window so trims happen within a few turns; temperature 0 so replies repeat
    overrides = {"budget": {"window_high": 500, "window_low": 250, "reply_max": 90},
                 "sampling": {"temperature": 0.0}}
    cfg = config.load(overrides)
    server = Server(cfg)
    failures = []
    report = {"when": datetime.datetime.now().isoformat(timespec="seconds"), "sections": sections,
              "budget": cfg["budget"]}

    def check(name, ok, detail=""):
        print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""), flush=True)
        if not ok:
            failures.append(name)

    t0 = time.monotonic()
    started = server.ensure()
    print(f"server {'started here' if started else 'was already running'} in {time.monotonic() - t0:.1f} s; "
          f"data in {home}", flush=True)
    meter = EnergyMeter()
    meter.start()
    store = Store(config.db_path())
    try:
        s = Session(cfg, store, server.client, meter)

        if "long" in sections:
            print("\n== long: eighteen turns with a small window (trims at 500 tokens, down to 250) ==", flush=True)
            rows = []
            for i, q in enumerate(QUESTIONS, 1):
                before = store.window(s.conversation_id)
                r = s.send(q)
                st = r.stats
                user_tokens = store.db.execute(
                    "select m.tokens from messages m join turns t on t.user_message_id = m.id where t.id = ?",
                    (r.turn_id,)).fetchone()[0]
                expected = s.system_tokens + sum(m.tokens for m in before) + user_tokens + s.generation_tokens[False]
                after_trim = bool(rows and rows[-1]["trimmed"])
                rows.append({"turn": i, "prompt": st["prompt_tokens"], "expected": expected, "read": st["read_tokens"],
                             "reused": st["reused_tokens"], "first_token_ms": round(st["first_token_ms"] or 0),
                             "reply_tokens": st["reply_tokens"], "new_tokens": user_tokens + s.generation_tokens[False],
                             "trimmed": r.trimmed, "after_trim": after_trim, "energy_j": st.get("energy_j"),
                             "window_after": st["window_tokens"], "stop": r.stop})
                energy = f"{round(st['energy_j'])} J" if st.get("energy_j") is not None else "-"
                print(f"  turn {i:2d}: prompt {st['prompt_tokens']:5d} (expected {expected:5d}) | read {st['read_tokens']:4d} | "
                      f"first token {rows[-1]['first_token_ms']:5d} ms | reply {st['reply_tokens']:3d} tok | {energy:>6s}"
                      + (" | trimmed" if r.trimmed else "") + (" | (after trim)" if after_trim else ""), flush=True)
                if r.trimmed:
                    s.wait()  # let the background re-read finish, as it would while the user reads
            report["long"] = rows
            normal = [x for x in rows if x["turn"] > 1]
            check("token accounting is exact on every turn", all(x["prompt"] == x["expected"] for x in rows),
                  f"largest gap {max(abs(x['prompt'] - x['expected']) for x in rows)}")
            bound = s.system_tokens + cfg["budget"]["window_high"] + 250
            check("prompt stays bounded", max(x["prompt"] for x in rows) <= bound,
                  f"max {max(x['prompt'] for x in rows)}, bound {bound}")
            check("normal turns read only what is new", all(x["read"] <= x["new_tokens"] + 8 for x in normal),
                  f"worst extra {max(x['read'] - x['new_tokens'] for x in normal)} tokens")
            check("first token under 1 s on normal turns", all(x["first_token_ms"] < 1000 for x in normal),
                  f"slowest {max(x['first_token_ms'] for x in normal)} ms")
            trims = [x for x in rows if x["trimmed"]]
            check("the window was trimmed at least twice", len(trims) >= 2, f"{len(trims)} trims")
            rewarm = store.db.execute(
                "select count(*), min(rewarm_tokens), max(rewarm_ms) from turns where trimmed = 1").fetchone()
            check("each trim was re-read in the background and logged",
                  rewarm[0] == len(trims) and rewarm[1] is not None,
                  f"{rewarm[0]} logged, slowest {rewarm[2] and round(rewarm[2])} ms")
            check("nothing was deleted from the store", store.message_count(s.conversation_id) == 2 * len(QUESTIONS),
                  f"{store.message_count(s.conversation_id)} messages, {len(store.window(s.conversation_id))} in the window")
            in_window = {m.id for m in store.window(s.conversation_id)}
            hit = store.db.execute(
                "select rowid from messages_fts where messages_fts match ?", ('"staging" AND "8443"',)).fetchall()
            check("a trimmed message is still findable by search", bool(hit) and hit[0][0] not in in_window)

        if "stop" in sections:
            print("\n== stop: stopping a reply part-way ==", flush=True)
            seen = []

            def stop_after_five(piece):
                seen.append(piece)
                if len(seen) >= 5:
                    raise KeyboardInterrupt

            r = s.send("Write a long paragraph about the history of bicycles.", on_text=stop_after_five)
            check("the reply is marked stopped and the part received is kept",
                  r.stop == "interrupted" and r.cut_off and r.text == "".join(seen), f"{len(seen)} pieces kept")
            time.sleep(1.0)
            slots = json.loads(urllib.request.urlopen(server.client.base_url + "/slots", timeout=10).read())
            check("the server stopped generating", not slots[0].get("is_processing"))
            r = s.send("What is 2 plus 2? Number only.")
            check("the conversation continues after a stop", "4" in r.text, repr(r.text.strip()[:40]))

        if "think" in sections:
            print("\n== think: one message with thinking on ==", flush=True)
            s2 = Session(cfg, store, server.client, meter)
            reasoning, answer = [], []
            t1 = time.monotonic()
            r = s2.send("What is 17 plus 26?", think=True, on_reasoning=reasoning.append, on_text=answer.append)
            took = time.monotonic() - t1
            check("reasoning and answer arrive separately",
                  bool("".join(reasoning).strip()) and bool(r.text.strip()) and "".join(answer) == r.text,
                  f"{r.stats['reply_tokens']} tokens in {took:.0f} s, answer {r.text.strip()[:60]!r}")
            check("the answer is right", "43" in r.text)
            last = store.window(s2.conversation_id)[-1]
            check("only the answer is stored", last.role == "assistant" and last.content == r.text
                  and "</think>" not in last.content)
            r2 = s2.send("Add 10 to that. Number only.")
            check("the next turn works after a thinking turn", "53" in r2.text, repr(r2.text.strip()[:40]))
            report["think"] = {"tokens": r.stats["reply_tokens"], "seconds": round(took, 1),
                               "energy_j": r.stats.get("energy_j"), "answer": r.text.strip()[:200]}

        if "ab" in sections:
            print("\n== ab: does keeping the empty think block in past replies change recall? ==", flush=True)
            ab = {}
            for keep in (True, False):
                c = config.load(overrides)
                c["chat"]["keep_think_block"] = keep
                right, reads = 0, []
                for word in CODE_WORDS:
                    ss = Session(c, store, server.client, None)
                    ss.send(f"Reply with exactly this sentence and nothing else: The code word is {word}.")
                    ss.send("Explain in about sixty words what a hash table is.")
                    r = ss.send("What was the code word in your first reply? Answer with the word only.")
                    right += int(word in r.text.lower())
                    reads.append(r.stats["read_tokens"])
                median = sorted(reads)[len(reads) // 2]
                ab["kept" if keep else "dropped"] = {"right": right, "of": len(CODE_WORDS), "read_tokens": reads}
                print(f"  think block {'kept   ' if keep else 'dropped'}: {right}/{len(CODE_WORDS)} recalled | "
                      f"tokens read on the last turn: median {median}", flush=True)
            report["ab"] = ab
            check("recall is the same either way", ab["kept"]["right"] == ab["dropped"]["right"] == len(CODE_WORDS),
                  f"kept {ab['kept']['right']}, dropped {ab['dropped']['right']}")
            check("keeping it means fewer tokens re-read",
                  sorted(ab["kept"]["read_tokens"])[4] < sorted(ab["dropped"]["read_tokens"])[4])
    finally:
        meter.stop()
        store.close()
        server.stop()

    report["failures"] = failures
    out_dir = os.path.normpath(os.path.join(ROOT, "measure", "results"))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "chat_check-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    if not args.keep:
        shutil.rmtree(home, ignore_errors=True)
    print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}  (details: {out})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
