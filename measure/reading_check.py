#!/usr/bin/env python3
"""Is a reading that was kept on disk as good as one the model never lost? Asked of the real model.

bonsai can keep what the model has read of a conversation in a file and take it back after the model
was unloaded, in place of reading the conversation again (bonsai/readings.py). Everything around
that is tested with a stand-in (tests/test_readings.py). What a stand-in cannot say is whether
llama-server's file holds all that this model needs: Qwen3.5 keeps a running state beside its
per-token memory, and a file that lost it would give replies that are wrong and look right. This
asks the model itself, with the temperature at 0 so that it would write the same thing twice:

  1. The same prompt read twice from nothing gives the same reply. (If it does not, nothing below
     can be told from the words, and the check says so.)
  2. A slot that ended a reply is written to a file. The model is started again, takes the file
     back, and is asked the next turn: it writes what the slot that was never lost wrote, word for
     word and with the same probabilities, and reads only the new message.
  3. The same next turn after reading everything again from the text, for the time it takes.
  4. A slot that ended in a prompt read ahead (no reply after it) is written and taken back, and the
     next turn reads only what is new after it too. bonsai keeps such slots since the first run of
     this check, 2026-12-13, which read 43 tokens there; before it they were left out on a guess.
  5. A model let go while idle is woken by taking the file back.

    python3 measure/reading_check.py              # about two minutes with the model, flat out
    python3 measure/reading_check.py --standin    # the script itself, with a stand-in: no model

It starts a model server of its own on a throwaway data folder, and does not start while another
one is running. The result is saved to measure/results/reading_check-<time>.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "measure"))

import speed  # noqa: E402  - its invented text, and its look at the power source

WHEN = datetime.datetime(2026, 12, 13, 10, 0, 0)       # the time written into the messages: fixed, so the prompts repeat


def complete(client, prompt: str, tokens: int) -> dict:
    """A reply at temperature 0, with the probabilities of each token if the server gives them."""
    body = {"prompt": prompt, "n_predict": tokens, "cache_prompt": True, "stream": True, "temperature": 0.0, "seed": 7,
            "n_probs": 5}
    started = time.monotonic()
    first, parts, probs, final = None, [], [], {}
    with client._open("/completion", body) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            obj = json.loads(line[5:])
            if obj.get("content"):
                first = first if first is not None else time.monotonic()
                parts.append(obj["content"])
            probs.extend(obj.get("completion_probabilities") or [])
            if obj.get("stop"):
                final = obj
    timings = final.get("timings") or {}
    return {"text": "".join(parts), "probs": probs, "read_tokens": timings.get("prompt_n"), "reused_tokens": timings.get("cache_n"),
            "read_s": (timings.get("prompt_ms") or 0) / 1000, "first_word_s": (first - started) if first else None,
            "wall_s": time.monotonic() - started}


def numbers(found, out: list) -> list:
    """Every number in what the server said of the probabilities, in order."""
    if isinstance(found, bool):
        return out
    if isinstance(found, (int, float)):
        out.append(float(found))
    elif isinstance(found, dict):
        for key in sorted(found):
            numbers(found[key], out)
    elif isinstance(found, list):
        for item in found:
            numbers(item, out)
    return out


def furthest(a: list, b: list) -> float | None:
    """The largest difference between two replies' probabilities, or None if they cannot be set side by side."""
    x, y = numbers(a, []), numbers(b, [])
    if not x or len(x) != len(y):
        return None
    return max(abs(p - q) for p, q in zip(x, y))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--standin", action="store_true", help="a stand-in for the model: checks this script, says nothing of the model")
    ap.add_argument("--sentences", type=int, default=60, help="the length of the first message (60: about 2,500 tokens)")
    ap.add_argument("--on-battery", action="store_true", help="run with the real model although the machine is on battery")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(argv)

    from bonsai import config, prompt, readings
    real = config.load(write_default=False)
    if not args.standin:
        from bonsai.server import held_elsewhere, model_servers
        held = model_servers()
        if held:
            print(held_elsewhere(held))
            return 1
        if speed.on_mains() is False and not args.on_battery:
            print("This Mac is on battery. A check with the real model runs on mains power; --on-battery runs it anyway.")
            return 1

    home = tempfile.mkdtemp(prefix="bonsai-reading-")
    before = os.environ.get("BONSAI_HOME")
    os.environ["BONSAI_HOME"] = home
    results: list[dict] = []
    found: dict = {}
    server = model = None

    def check(name: str, ok: bool | None, detail: str = "") -> None:
        results.append({"name": name, "ok": ok, "detail": detail})
        print(f"  {'ok  ' if ok else 'note' if ok is None else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""), flush=True)

    try:
        cfg = config.load({"model": dict(real["model"]), "server": dict(real["server"])})
        folder = readings.Readings().ready()
        cfg["server"]["slot_save_path"] = str(folder)
        if args.standin:
            import standin as stand
            cfg["model"]["path"] = str(Path(home) / "Standin_Model-9B-Q4_K_M.gguf")
            Path(cfg["model"]["path"]).write_bytes(b"\0" * 1000)
            cfg["model"]["adapter"] = cfg["model"]["abliterated"] = ""
            model = stand.Model(cfg["model"]["path"], context=cfg["server"]["context"], speed=600, reading=4000)
            model.up, model.slot_save_path = False, str(folder)
            server = stand.StandinServer(cfg, model, load_seconds=0.1)
        else:
            from bonsai.server import Server
            server = Server(cfg)
        client = server.client

        def again() -> float:
            """The model goes and comes back: the server holds nothing. Returns the seconds the loading took."""
            server.stop()
            started = time.monotonic()
            server.ensure()
            return time.monotonic() - started

        first = (prompt.system_piece() + prompt.user_piece(speed.FIRST.format(text=speed.long_text(args.sentences)), WHEN)
                 + prompt.generation_prompt(False))

        print("== the same prompt, read twice from nothing ==", flush=True)
        server.ensure()
        one = complete(client, first, 64)
        again()
        two = complete(client, first, 64)
        repeats = one["text"] == two["text"]
        check("the model writes the same reply twice", repeats if repeats else None,
              f"{one['read_tokens']:,} tokens read at {one['read_tokens'] / max(one['read_s'], 1e-9):,.0f} a second"
              + ("" if repeats else "; the replies differ, so the words below prove nothing either way"))
        found.update(first_read_tokens=one["read_tokens"], read_tps=one["read_tokens"] / max(one["read_s"], 1e-9), repeats=repeats)

        print("== a slot that ended a reply: written, taken back, and asked the next turn ==", flush=True)
        wrote = client.save_slot("reply.bin")
        size = (folder / "reply.bin").stat().st_size
        check("the slot is written to a file", bool(wrote.get("tokens")),
              f"{wrote.get('tokens'):,} tokens, {size / 1e6:,.1f} MB, {(wrote.get('ms') or 0) / 1000:.2f} s: "
              f"{size / 1e6 / max(wrote.get('tokens') or 1, 1) * 1000:,.1f} MB per 1,000 tokens")
        found.update(kept_tokens=wrote.get("tokens"), kept_mb=size / 1e6, keep_s=(wrote.get("ms") or 0) / 1000)
        # the next turn, as the chat writes it: the reply exactly as it was generated, then the new message
        second = (first + two["text"] + f"{prompt.IM_END}\n" + prompt.user_piece(speed.SECOND, WHEN) + prompt.generation_prompt(False))
        never_lost = complete(client, second, 48)

        loading = again()
        started = time.monotonic()
        back = client.restore_slot("reply.bin")
        taking = time.monotonic() - started
        taken = complete(client, second, 48)
        check("taken back, the model writes what the slot that was never lost wrote",
              taken["text"] == never_lost["text"] if repeats or taken["text"] == never_lost["text"] else None,
              repr(taken["text"][:60]) if taken["text"] == never_lost["text"] else f"{never_lost['text'][:80]!r} against {taken['text'][:80]!r}")
        far = furthest(never_lost["probs"], taken["probs"])
        check("...with the same probabilities", None if far is None else far <= 0.02,
              "the server gave none to compare" if far is None else f"the largest difference is {far:.5f}")
        check("...and reads only the new message", (taken["read_tokens"] or 0) <= (never_lost["read_tokens"] or 0) + 8,
              f"{taken['read_tokens']:,} tokens read, {taken['reused_tokens']:,} taken from the file; {never_lost['read_tokens']:,} read by the slot never lost")
        found.update(restore_s=taking, restored_tokens=back.get("tokens"), reload_s=loading,
                     back_kept_s=loading + taking + (taken["first_word_s"] or 0), taken_read_tokens=taken["read_tokens"],
                     probabilities_furthest=far)

        print("== the same turn after reading everything again ==", flush=True)
        loading = again()
        reread = complete(client, second, 48)
        check("read again from the text, the model writes the same", reread["text"] == never_lost["text"] if repeats else None,
              f"{reread['read_tokens']:,} tokens read")
        found.update(back_reread_s=loading + (reread["first_word_s"] or 0), reread_tokens=reread["read_tokens"])
        check("coming back is faster with the reading kept", found["back_kept_s"] < found["back_reread_s"],
              f"{found['back_kept_s']:.2f} s to the first word with it, {found['back_reread_s']:.2f} s without")

        print("== a slot that ended in a prompt read ahead ==", flush=True)
        again()
        ahead = first + two["text"] + f"{prompt.IM_END}\n"           # what the chat reads ahead when a conversation is opened
        client.warm(ahead)
        client.save_slot("ahead.bin")
        again()
        client.restore_slot("ahead.bin")
        after = complete(client, second, 48)
        worth = (after["read_tokens"] or 0) <= (never_lost["read_tokens"] or 0) + 16
        check("taken back, the next turn reads only what is new after it too", worth,
              f"{after['read_tokens']:,} tokens read" + ("" if worth else ": the conversation again, so such a slot is not worth "
                                                          "keeping, and bonsai/session.py should leave it out"))
        check("...and it writes the same", after["text"] == never_lost["text"] if repeats else None)
        found.update(ahead_read_tokens=after["read_tokens"], ahead_worth_keeping=worth)

        print("== a model let go while idle ==", flush=True)
        server.stop()
        cfg["server"]["sleep_idle_seconds"] = 4
        server.ensure()
        if args.standin:
            model.asleep = True
        deadline = time.monotonic() + 30
        while not client.sleeping() and time.monotonic() < deadline:
            time.sleep(0.5)
        check("the server lets the model go after four idle seconds", client.sleeping())
        started = time.monotonic()
        client.restore_slot("reply.bin")
        woken = complete(client, second, 48)
        found.update(back_idle_s=time.monotonic() - started - woken["wall_s"] + (woken["first_word_s"] or 0),
                     idle_read_tokens=woken["read_tokens"])
        check("taking the reading back wakes it, and it reads only the new message",
              not client.sleeping() and (woken["read_tokens"] or 0) <= (never_lost["read_tokens"] or 0) + 8,
              f"{woken['read_tokens']:,} tokens read, {found['back_idle_s']:.2f} s to the first word")
        check("...and writes the same", woken["text"] == never_lost["text"] if repeats else None)
    finally:
        if server is not None:
            server.stop()
        if model is not None:
            model.close()
        if before is None:
            os.environ.pop("BONSAI_HOME", None)
        else:
            os.environ["BONSAI_HOME"] = before
        shutil.rmtree(home, ignore_errors=True)

    failed = [r["name"] for r in results if r["ok"] is False]
    print()
    print("ALL CHECKS PASSED" if not failed else "FAILED: " + "; ".join(failed))
    if not args.no_save:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out = ROOT / "measure" / "results" / f"reading_check-{stamp}{'-standin' if args.standin else ''}.json"
        out.write_text(json.dumps({"when": stamp, "standin": args.standin, "model": os.path.basename(real["model"]["path"]),
                                   "revision": speed.revision(ROOT), "found": found, "checks": results}, indent=1))
        print(f"saved to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
