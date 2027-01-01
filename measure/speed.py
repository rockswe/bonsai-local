#!/usr/bin/env python3
"""How fast the chat is on this machine, part by part, and whether a change made a part faster.

One pass goes through what a person waits for in the chat and times each part by itself: loading the
model, reading a long first message, writing the reply, an ordinary next turn, and coming back to
the conversation after the model was unloaded. It uses the same Session and the same model server
the chat uses, on a throwaway data folder, with the owner's own settings for the model and the
server, the temperature at 0 and a fixed seed so that the replies repeat.

    python3 measure/speed.py                            # one pass: every part once, about a minute with the model
    python3 measure/speed.py --b chat.keep_reading=on   # a comparison: as it is (A), with the change (B), as it is again (A)
    python3 measure/speed.py --a server.drafting=none --b server.drafting=draft-mtp
    python3 measure/speed.py --b-tree ../bonsai-before  # B is another checkout of the code: a branch, an older commit
    python3 measure/speed.py --b ... --rounds 2         # A B A B A, when one round leaves it open
    python3 measure/speed.py --standin --b chat.keep_reading=on    # with a stand-in for the model: this script itself, checked

A comparison never measures A once. A machine does not run at one speed: it warms up, and something
else wants the processor. So the starting point is measured before the change and again after it,
and the gap between those two is what this machine varies by with nothing changed. A part counts as
faster or slower only if B differs from A by more than that gap and by more than 5%; otherwise the
verdict is that no difference can be told. (The rule is rustico's, whose laptop ran one setting at
17 to 31 tokens a second: https://emanuelepaiano.github.io/rustico/en/index.html.) Between passes the
machine is left to cool to where the first pass began, for two minutes at most.

A setting is `section.key=value` as in the config file, and can be given more than once. `--a` adds
settings to both A passes as well, to compare two settings that both differ from the file.

It loads the model, so it does not start while another model server is running, and with the real
model it runs on mains power unless told otherwise (--on-battery). Results are saved to
measure/results/speed-<time>.json. For a run nobody sits beside: python3 measure/watchdog.py -- python3 measure/speed.py ...
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "measure"))

# ---------------------------------------------------------------------- the parts
#
# name: (what it is, unit, which way is better, digits shown, the least difference that counts). "count"
# parts are tokens, which do not vary with heat: there any difference is a difference. For the rest, a
# difference smaller than the last number is not called one whatever its share: 0.02 s against 0.03 s
# is half as much again and nothing anybody waits for.

PARTS = {
    "load_s":              ("Loading the model", "s", "lower", 2, 0.1),
    "read_tps":            ("Reading a long first message", "tokens/s", "higher", 0, 2),
    "write_tps":           ("Writing the reply", "tokens/s", "higher", 1, 0.3),
    "turn_first_token_s":  ("An ordinary next turn: until the first word", "s", "lower", 2, 0.1),
    "turn_read_tokens":    ("...and the tokens read for it", "tokens", "count", 0, 0),
    "keep_s":              ("Writing what was read to disk", "s", "lower", 2, 0.1),
    "keep_mb":             ("...and its size", "MB", "lower", 1, 1),
    "back_s":              ("Coming back after an unload: until the first word", "s", "lower", 2, 0.1),
    "back_reload_s":       ("...of which loading the model again", "s", "lower", 2, 0.1),
    "back_restore_s":      ("...of which taking the reading back", "s", "lower", 2, 0.1),
    "back_first_token_s":  ("...of which reading and the first word", "s", "lower", 2, 0.1),
    "back_read_tokens":    ("...and the tokens read for it", "tokens", "count", 0, 0),
    "reply_energy_j":      ("Energy for the first reply", "J", "lower", 0, 5),
}
AT_LEAST = 0.05          # a difference under this share is not called one, however steady the machine

# An invented text for the long first message: a few thousand tokens that no model has read before.
PLACES = ("the harbour office", "the upper reservoir", "the signal cabin", "the salt store", "the ferry landing",
          "the weighing shed", "the pilot's house", "the lime kiln", "the rope walk", "the tide gauge")
PEOPLE = ("Ilse Varga", "Tomas Reuel", "Maren Oyelaran", "Jun Castellane", "Petra Ndiaye", "Osk Halloran")
THINGS = ("the ledger of arrivals", "a crate of lamp glass", "the spare anchor chain", "a sealed letter for the customs clerk",
          "the brass theodolite", "three sacks of seed barley", "the winter timetable", "a map with the shoals marked in red")


def long_text(sentences: int = 60) -> str:
    """The same text every time, so that passes can be compared: a report of small invented events."""
    out = []
    for n in range(sentences):
        who, where, what = PEOPLE[n % len(PEOPLE)], PLACES[(n * 3) % len(PLACES)], THINGS[(n * 5) % len(THINGS)]
        hour, minute = 6 + (n * 7) % 13, (n * 11) % 60
        out.append(f"At {hour}:{minute:02d} on day {1 + n // 9} {who} carried {what} from {where} to "
                   f"{PLACES[(n * 3 + 4) % len(PLACES)]} and signed for it as entry {1000 + n * 13}.")
    return " ".join(out)


FIRST = "Here is the log of a small port.\n\n{text}\n\nTell the story of that log again in about 150 words."
SECOND = "In one sentence: who appears in it most often?"
THIRD = "In one sentence: where does most of it happen?"


# ---------------------------------------------------------------------- one pass

def settings_of(pairs: list[str]) -> dict:
    """['server.drafting=none', 'budget.reply_max=300'] as the config's own sections."""
    out: dict = {}
    for pair in pairs:
        name, eq, value = pair.partition("=")
        section, dot, key = name.strip().partition(".")
        if not (eq and dot and section and key):
            raise SystemExit(f"a setting is section.key=value, as in the config file; got: {pair}")
        try:
            parsed = tomllib.loads(f"v = {value}")["v"]
        except tomllib.TOMLDecodeError:
            parsed = value                         # a bare word is a text: drafting=none
        out.setdefault(section, {})[key] = parsed
    return out


def one_pass(pairs: list[str], standin: bool, sentences: int) -> dict:
    """Every part once. Returns {"parts": {name: number}, "about": {...}}; a part that was not there is left out."""
    from bonsai import config

    real = config.load(write_default=False)        # the owner's settings: which model, and how its server is started
    home = tempfile.mkdtemp(prefix="bonsai-speed-")
    before = os.environ.get("BONSAI_HOME")
    os.environ["BONSAI_HOME"] = home
    server = store = meter = model = session = None
    import bonsai.session as chat
    clock = chat.datetime
    try:
        from bonsai import readings
        # The chat writes the time into every message, and a prompt that differs by a minute gets another
        # reply: in the first comparison with the real model, 2026-12-13, B wrote 214 tokens where both A
        # passes wrote 189, and its energy was called worse for it. So inside a pass the clock stands still.
        chat.datetime = _Clock
        from bonsai.energy import EnergyMeter
        from bonsai.session import Session
        from bonsai.store import Store

        overrides = {name: dict(real[name]) for name in ("model", "server", "chat", "sampling", "cooling")}
        # no trim inside a pass, replies of one length at most, and replies that repeat from pass to pass
        overrides["budget"] = {"window_high": 6000, "window_low": 3000, "reply_max": 256}
        overrides["sampling"] = {**overrides["sampling"], "temperature": 0.0, "seed": 7}
        overrides["chat"]["measure_energy"] = False
        for section, values in settings_of(pairs).items():
            overrides.setdefault(section, {}).update(values)
        cfg = config.load(overrides)
        kept = readings.Readings(max_mb=float(cfg["chat"].get("readings_max_mb") or 0))
        cfg["server"]["slot_save_path"] = str(kept.ready())

        if standin:
            import standin as stand
            Path(cfg["model"]["path"]).parent.mkdir(parents=True, exist_ok=True)
            cfg["model"]["path"] = str(Path(home) / "Standin_Model-9B-Q4_K_M.gguf")
            Path(cfg["model"]["path"]).write_bytes(b"\0" * 1000)
            cfg["model"]["adapter"] = cfg["model"]["abliterated"] = ""
            # it reads and writes at steady speeds of its own; `server.drafting=none` makes it write at half speed,
            # so that a comparison has something to find
            model = stand.Model(cfg["model"]["path"], context=cfg["server"]["context"],
                                speed=400 if cfg["server"].get("drafting") not in (None, "none") else 200, reading=3000)
            model.up, model.slot_save_path = False, cfg["server"]["slot_save_path"]
            server = stand.StandinServer(cfg, model, load_seconds=0.2)
        else:
            from bonsai.server import Server
            server = Server(cfg)
            meter = EnergyMeter()
            if not meter.start():
                meter = None

        parts: dict = {}
        about: dict = {"settings": pairs, "temp_start": _temp(meter, wait=5.0)}

        started = time.monotonic()
        server.ensure()
        parts["load_s"] = time.monotonic() - started

        store = Store(config.db_path())
        session = Session(cfg, store, server.client, meter)
        session.readings = kept
        session.made_under = lambda: readings.stamp(cfg, server.model_path(), server.adapter())
        session.keep_after = 10 ** 9               # nothing is written by itself inside a pass: the pass says when

        first = session.send(FIRST.format(text=long_text(sentences)))
        s = first.stats
        about.update(first_read_tokens=s.get("read_tokens"), first_reply_tokens=s.get("reply_tokens"), first_stop=first.stop,
                     prefix_sha256=readings.digest(session.prefix()))        # the same in every pass, or the passes did different work
        if s.get("read_tokens") and s.get("read_ms"):
            parts["read_tps"] = s["read_tokens"] / (s["read_ms"] / 1000)
        if s.get("reply_tokens") and s.get("reply_ms"):
            parts["write_tps"] = s["reply_tokens"] / (s["reply_ms"] / 1000)
        if s.get("energy_j") is not None:
            parts["reply_energy_j"] = s["energy_j"]

        second = session.send(SECOND)
        if first.trimmed or second.trimmed:
            raise SystemExit("the window was trimmed inside the pass, which reads it again in the background and spoils "
                             "the timings: use fewer --sentences")
        if second.stats.get("first_token_ms") is not None:
            parts["turn_first_token_s"] = second.stats["first_token_ms"] / 1000
        if second.stats.get("read_tokens") is not None:
            parts["turn_read_tokens"] = second.stats["read_tokens"]

        started = time.monotonic()
        note = session.keep()                      # None unless readings are kept ([chat] keep_reading = "on")
        if note:
            parts["keep_s"] = time.monotonic() - started
            parts["keep_mb"] = (note.get("bytes") or 0) / 1e6
            about["kept_tokens"] = note.get("tokens")

        # The model goes, as when it is unloaded for a run or by hand, and the owner comes back to the conversation.
        server.stop()
        started = time.monotonic()
        server.ensure()
        parts["back_reload_s"] = time.monotonic() - started
        session.lost()
        started = time.monotonic()
        back = session.restore()
        parts["back_restore_s"] = time.monotonic() - started
        about["restored_tokens"] = back.get("tokens") if back else None
        third = session.send(THIRD)
        if third.stats.get("first_token_ms") is not None:
            parts["back_first_token_s"] = third.stats["first_token_ms"] / 1000
            parts["back_s"] = parts["back_reload_s"] + parts["back_restore_s"] + parts["back_first_token_s"]
        if third.stats.get("read_tokens") is not None:
            parts["back_read_tokens"] = third.stats["read_tokens"]

        about["temp_end"] = _temp(meter)
        about["replies"] = [first.text[:200], second.text[:200], third.text[:200]]
        return {"parts": parts, "about": about}
    finally:
        if session is not None:
            session.wait()
            session._quiet()
        if store is not None:
            store.close()
        if server is not None:
            server.stop()
        if meter is not None:
            meter.stop()
        if model is not None:
            model.close()
        chat.datetime = clock
        if before is None:
            os.environ.pop("BONSAI_HOME", None)
        else:
            os.environ["BONSAI_HOME"] = before
        shutil.rmtree(home, ignore_errors=True)


class _Clock(datetime.datetime):
    """The time every message of a pass is written with."""

    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 13, 10, 0, 0)


def _temp(meter, wait: float = 0.0) -> float | None:
    """The hotter of the processor and the graphics, if macmon is there to say. A meter that was just
    started has nothing to say for a second or two: `wait` is how long to give it."""
    deadline = time.monotonic() + wait
    reading = meter.latest() if meter else None
    while meter and not reading and time.monotonic() < deadline:
        time.sleep(0.2)
        reading = meter.latest()
    if not reading:
        return None
    temps = [t for t in (reading.get("cpu_temp"), reading.get("gpu_temp")) if isinstance(t, (int, float))]
    return round(max(temps), 1) if temps else None


# ---------------------------------------------------------------------- a comparison

def verdict(name: str, a: list[float], b: list[float]) -> dict:
    """What can be said of one part: A's passes, B's passes, how much A varies by itself, and the outcome."""
    kind = PARTS[name][2]
    mean_a, mean_b = statistics.mean(a), statistics.mean(b)
    out = {"a": a, "b": b, "mean_a": mean_a, "mean_b": mean_b}
    if kind == "count":
        out["verdict"] = "the same" if mean_a == mean_b else "fewer" if mean_b < mean_a else "more"
        out["better"] = None if mean_a == mean_b else mean_b < mean_a
        return out
    if mean_a == 0:
        out["verdict"], out["better"] = "nothing to compare with", None
        return out
    noise = (max(a) - min(a)) / mean_a if len(a) > 1 else None
    change = (mean_b - mean_a) / mean_a
    out.update(noise=noise, change=change)
    if noise is None:
        out["verdict"], out["better"] = "A was measured once: no verdict", None
    elif abs(change) <= max(AT_LEAST, noise) or abs(mean_b - mean_a) <= PARTS[name][4]:
        out["verdict"], out["better"] = "no difference that can be told", None
    else:
        better = (change > 0) == (kind == "higher")
        words = ("less", "more") if PARTS[name][1] in ("J", "MB") else ("faster", "slower")
        out["verdict"], out["better"] = words[0 if better else 1], better
    return out


def compare(passes: list[tuple[str, dict]]) -> dict:
    """Passes as (which, result) in the order they ran; a verdict for every part both A and B have."""
    out = {}
    for name in PARTS:
        a = [r["parts"][name] for which, r in passes if which == "A" and name in r["parts"]]
        b = [r["parts"][name] for which, r in passes if which == "B" and name in r["parts"]]
        if a and b:
            out[name] = verdict(name, a, b)
        elif a or b:
            out[name] = {"a": a, "b": b, "verdict": "only in " + ("A" if a else "B"), "better": None}
    return out


def shown(name: str, value: float | None) -> str:
    if value is None:
        return "-"
    digits = PARTS[name][3]
    return f"{value:,.{digits}f}"


def table(passes: list[tuple[str, dict]], compared: dict | None) -> str:
    """The parts in rows, the passes in columns in the order they ran, and what the comparison says."""
    head = ["", ""] + [which for which, _ in passes] + (["A varies by", "B against A", ""] if compared else [])
    rows = [head]
    for name, (what, unit, *_) in PARTS.items():
        values = [r["parts"].get(name) for _, r in passes]
        if all(v is None for v in values):
            continue
        row = [what, unit] + [shown(name, v) for v in values]
        if compared:
            c = compared.get(name, {})
            row += [f"{c['noise'] * 100:.1f}%" if c.get("noise") is not None else "",
                    f"{c['change'] * 100:+.1f}%" if c.get("change") is not None else "", c.get("verdict", "")]
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines = []
    for r in rows:
        cells = [r[0].ljust(widths[0]), r[1].ljust(widths[1])] + [r[i].rjust(widths[i]) for i in range(2, len(r) - (1 if compared else 0))]
        if compared:
            cells.append(r[-1])
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


# ---------------------------------------------------------------------- running it

def revision(tree: Path) -> str:
    """The commit a tree is at, and whether it has changes that are not committed."""
    try:
        head = subprocess.run(["git", "-C", str(tree), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(tree), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"
    return (head or "?") + (" with changes not committed" if dirty else "")


def on_mains() -> bool | None:
    """True on mains power, False on battery, None where that cannot be told."""
    try:
        said = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return "AC Power" in said if "drawing from" in said else None


def cool_down(target: float | None, longest: float, say) -> None:
    """Wait until the machine is back to within 3 degrees of where the first pass began, `longest` seconds at most."""
    from bonsai.energy import EnergyMeter
    meter = EnergyMeter()
    if target is None or not meter.start():
        time.sleep(min(longest, 20))
        return
    try:
        deadline = time.monotonic() + longest
        time.sleep(3)
        while time.monotonic() < deadline:
            now = _temp(meter, wait=5.0)
            if now is not None and now <= target + 3:
                return
            say(f"  cooling: {now} C, waiting for {target + 3:.0f} C")
            time.sleep(10)
    finally:
        meter.stop()


def run_pass(tree: Path, pairs: list[str], args) -> dict:
    """One pass in a process of its own, from the code in `tree`."""
    script = tree / "measure" / "speed.py"
    if not script.is_file():
        raise SystemExit(f"{script} is not there: a tree can only be compared if it has this measurement too")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out = f.name
    try:
        command = [sys.executable, str(script), "--pass", "--json", out, "--sentences", str(args.sentences)]
        command += ["--standin"] if args.standin else []
        for pair in pairs:
            command += ["--set", pair]
        done = subprocess.run(command, cwd=str(tree))
        if done.returncode != 0:
            raise SystemExit(f"a pass failed (exit code {done.returncode}); nothing is compared")
        return json.loads(Path(out).read_text())
    finally:
        Path(out).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", action="append", default=[], metavar="SECTION.KEY=VALUE", help="a setting for every pass")
    ap.add_argument("--b", action="append", default=[], metavar="SECTION.KEY=VALUE", help="a setting for the B passes only: the change")
    ap.add_argument("--b-tree", default=None, metavar="FOLDER", help="run the B passes from this other checkout of the code")
    ap.add_argument("--rounds", type=int, default=1, help="how often B is measured, each time between two A passes (default 1: A B A)")
    ap.add_argument("--cool", type=float, default=120.0, help="the longest wait between passes for the machine to cool, in seconds")
    ap.add_argument("--sentences", type=int, default=60, help="the length of the long first message (60: about 2,500 tokens)")
    ap.add_argument("--standin", action="store_true", help="a stand-in for the model: checks this script, measures nothing real")
    ap.add_argument("--on-battery", action="store_true", help="run with the real model although the machine is on battery")
    ap.add_argument("--out", default=None, help="where to save the result (default: measure/results/speed-<time>.json)")
    ap.add_argument("--no-save", action="store_true", help="print only")
    ap.add_argument("--pass", dest="one", action="store_true", help=argparse.SUPPRESS)       # one pass, for a comparison's own use
    ap.add_argument("--set", action="append", default=[], help=argparse.SUPPRESS)
    ap.add_argument("--json", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    say = lambda text: print(text, flush=True)  # noqa: E731

    if args.one:
        result = one_pass(args.set, args.standin, args.sentences)
        Path(args.json).write_text(json.dumps(result)) if args.json else say(json.dumps(result, indent=1))
        return 0

    if not args.standin:
        from bonsai.server import held_elsewhere, model_servers
        held = model_servers()
        if held:
            say(held_elsewhere(held))
            return 1
        if on_mains() is False and not args.on_battery:
            say("This Mac is on battery. A measurement with the real model runs on mains power; --on-battery runs it anyway.")
            return 1

    comparing = bool(args.b or args.b_tree)
    here, other = ROOT, Path(args.b_tree).expanduser().resolve() if args.b_tree else ROOT
    if not (other / "measure" / "speed.py").is_file():          # said before a pass is spent on A
        raise SystemExit(f"{other / 'measure' / 'speed.py'} is not there: a tree can only be compared if it has this measurement too")
    order = ["A"] + ["B", "A"] * max(1, args.rounds) if comparing else ["A"]
    passes: list[tuple[str, dict]] = []
    for n, which in enumerate(order):
        if n and not args.standin:
            cool_down(passes[0][1]["about"].get("temp_start"), args.cool, say)
        pairs = args.a + (args.b if which == "B" else [])
        say(f"pass {n + 1} of {len(order)}: {which}" + (f"  ({' '.join(pairs)})" if pairs else "")
            + (f"  from {other}" if which == "B" and args.b_tree else ""))
        passes.append((which, run_pass(other if which == "B" else here, pairs, args)))

    compared = compare(passes) if comparing else None
    say("")
    say(table(passes, compared))
    lengths = {(r["about"].get("first_read_tokens"), r["about"].get("first_reply_tokens")) for which, r in passes if which == "A"}
    if len(lengths) > 1:
        say("\nThe A passes did not read and write the same number of tokens, so they did not do the same work: "
            + ", ".join(f"{a} read and {b} written" for a, b in sorted(lengths, key=str)) + ". What follows is worth less for it.")
    if comparing:
        told = [(n, c) for n, c in compared.items() if c.get("better") is not None]
        say("")
        say("What can be told of B:" if told else "Nothing in B can be told from A on this machine today.")
        for n, c in told:
            say(f"  {c['verdict']:<7} {PARTS[n][0]}: {shown(n, c['mean_a'])} to {shown(n, c['mean_b'])} {PARTS[n][1]}")
        if len([w for w, _ in passes if w == "A"]) == 2:
            say("(One round. A part that sits near the line between a difference and none is worth --rounds 2.)")

    if not args.no_save:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out = Path(args.out) if args.out else ROOT / "measure" / "results" / f"speed-{stamp}{'-standin' if args.standin else ''}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "when": stamp, "standin": args.standin, "a": args.a, "b": args.b,
            "tree_a": {"path": str(here), "revision": revision(here)},
            "tree_b": {"path": str(other), "revision": revision(other)} if args.b_tree else None,
            "on_mains": on_mains(), "sentences": args.sentences,
            "passes": [{"which": which, **result} for which, result in passes], "compared": compared}, indent=1))
        say(f"\nsaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
