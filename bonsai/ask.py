"""`bonsai ask`: a question about a file or a folder, answered by the model writing code in the box.

The model never reads the whole text. It gets the question and a Python session that holds the text
as `context`, writes a block of code per turn, and sees what the block printed. That code runs in
the box (see bonsai/box) and nowhere else. The text stays on this machine.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import os
import re
import sys
import time
import types
from pathlib import Path

from . import config, finder, rlm
from .box import lockdown, selftest
from .client import Client, ServerError
from .energy import EnergyMeter
from .server import (Server, ServerStartError, abliterated_file, adapter_file, adapter_note, base_url, held_elsewhere,
                     model_servers)
from .terminal import Terminal
from .throttle import Throttle

SERVER_NAME = "ask-server"
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_CHARS = 20_000_000
SKIP_FOLDERS = {"node_modules", "__pycache__", "venv", "env", "dist", "build", "target", "site-packages"}
FOLDER_NOTE = ("The context holds the files of a folder. Each file begins with a line in the format "
               "`<File>: relative_path`, followed by the content of that file.\n\n")


# How each limit a run can stop at is named to the reader.
AT_LIMIT_SHOWN = {"turn limit": "out of turns", "time limit": "out of time"}
SUB_CALL_SIZES = ("auto", "real", "paper")


class Unreadable(ValueError):
    pass


def read_text(path: Path) -> str | None:
    """The file as text, or None if it is not text (or is too large to be worth a look)."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def folder_files(path: Path) -> tuple[dict[str, str], int]:
    """(a folder's text files as {relative path: text}, how many files were left out).

    Hidden files and folders, dependency folders, links, binary files and files over 1 MB are left
    out. The order is a folder's own files by name, then its folders by name."""
    files, skipped, total = {}, 0, 0
    for folder, dirs, names in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_FOLDERS
                         and not os.path.islink(os.path.join(folder, d)))
        for name in sorted(names):
            full = Path(folder) / name
            if name.startswith(".") or full.is_symlink():
                skipped += 1
                continue
            text = read_text(full)
            if text is None:
                skipped += 1
                continue
            files[full.relative_to(path).as_posix()] = text
            total += len(text)
            if total > MAX_TOTAL_CHARS:
                raise Unreadable(f"{path} holds more than {MAX_TOTAL_CHARS:,} characters of text; point at a smaller folder")
    if not files:
        raise Unreadable(f"no text files found in {path}")
    return files, skipped


def as_one_text(files: dict[str, str]) -> str:
    """A folder's files as one text, in the layout the model knows from training: `<File>: path`, then the file."""
    return "\n".join(f"<File>: {path}\n{text}" for path, text in files.items())


def gather(target: str) -> tuple[str, str, bool]:
    """(the text, a line describing it, whether it is a folder).

    A folder becomes one text in the layout the model knows from training: `<File>: path` and then
    the file. Hidden folders, dependency folders, links, binary files and files over 1 MB are left out.
    """
    path = Path(target).expanduser()
    if not path.exists():
        raise Unreadable(f"not found: {path}")
    if path.is_file():
        try:
            data = path.read_bytes()
        except OSError as e:
            raise Unreadable(f"cannot read {path}: {e}") from e
        if b"\0" in data[:8192]:
            raise Unreadable(f"{path} is not a text file. Convert it to text first (for a PDF: pdftotext).")
        text = data.decode("utf-8", errors="replace")
        if len(text) > MAX_TOTAL_CHARS:
            raise Unreadable(f"{path} holds more than {MAX_TOTAL_CHARS:,} characters; cut it into parts first")
        return text, f"{path.name}, {len(text):,} characters", False

    files, skipped = folder_files(path)
    text = as_one_text(files)
    note = f"; left out {skipped} hidden, binary, linked or large files" if skipped else ""
    return text, f"{path.name}/, {len(files)} files, {len(text):,} characters{note}", True


# Characters that change the order in which a line is shown, and halves of a character pair, which
# cannot be printed at all. They are shown by number, so that a reader sees that they are there.
_SHOWN_BY_NUMBER = re.compile("[\u202a-\u202e\u2066-\u2069\ud800-\udfff]")


def clean(text: str) -> str:
    """Text safe to print: control characters (other than newline and tab) removed.

    What the model and the box send is shown as it comes; an escape sequence in it must not get to
    steer the terminal, and nothing in it may reorder a line on the screen or stop the printing.
    """
    text = "".join(ch for ch in text if ch in "\n\t" or (ord(ch) >= 32 and not 127 <= ord(ch) <= 159))
    return _SHOWN_BY_NUMBER.sub(lambda m: f"<U+{ord(m.group()):04X}>", text)


class PacedModel(rlm.LlamaModel):
    """The model, with every call run under the throttle so the machine stays cool."""

    def __init__(self, client, throttle: Throttle, **kw):
        super().__init__(client, **kw)
        self.throttle = throttle

    def _generate(self, prompt: str, max_tokens: int, sampling: dict, on_text) -> dict:
        with self.throttle.working():
            return super()._generate(prompt, max_tokens, sampling, on_text)


class Display:
    """Shows a run as it happens: what the model writes, what its code printed, and how hot the machine is."""

    def __init__(self, term: Terminal, meter=None, max_output_lines: int = 14):
        self.term = term
        self.meter = meter
        self.max_output_lines = max_output_lines
        self.streamed = False

    def text(self, piece: str) -> None:
        self.streamed = True
        self.term.write(clean(piece))

    def event(self, kind: str, d: dict) -> None:
        t = self.term
        if kind == "turn":
            t.line(t.dim(f"\n── turn {d['turn']} of {d['of']} " + "─" * 40))
            self.streamed = False
        elif kind == "reply":
            if not self.streamed:
                t.write(clean(d.get("text") or ""))
            t.line()
            t.line(t.dim(f"   [{d.get('reply_tokens') or 0} tokens in {(d.get('wall_ms') or 0) / 1000:.0f} s"
                         f"{self.heat()}]"))
        elif kind == "sub":
            t.line(t.dim(f"   the code asked the model about a piece of text: {d.get('prompt_tokens') or 0} tokens in, "
                         f"{d.get('reply_tokens') or 0} out, {(d.get('wall_ms') or 0) / 1000:.0f} s"))
        elif kind == "tool":
            t.line(t.dim(f"   the code called {d.get('name')}()"))
        elif kind == "limit":
            if d.get("again"):
                t.line(t.dim("\n── no answer in that reply: asked once more, with the reply begun for the model " + "─" * 12))
            else:
                t.line(t.dim(f"\n── {AT_LIMIT_SHOWN.get(d.get('stop'), 'stopped')}: one more request, for the best answer "
                             "so far " + "─" * 12))
            self.streamed = False
        elif kind == "cut":
            t.line(t.dim("   (the conversation was too long for the model: the newest output was cut to make it fit)"))
        elif kind == "output":
            if not d.get("blocks"):
                t.line(t.dim("   (no code this turn; the model was told)" if d.get("told") else "   (no code this turn)"))
                return
            lines = clean(d.get("text") or "").rstrip().splitlines()
            shown = lines[: self.max_output_lines]
            t.line(t.dim("   in the box:"))
            for line in shown:
                t.line(t.dim("   │ " + line[:200]))
            if len(lines) > len(shown):
                t.line(t.dim(f"   │ ... {len(lines) - len(shown)} more lines"))

    def heat(self) -> str:
        r = self.meter.latest() if self.meter else None
        if not r:
            return ""
        bits = []
        if r.get("system_watts") is not None:
            bits.append(f"{r['system_watts']:.0f} W")
        if r.get("cpu_temp") is not None:
            bits.append(f"CPU {r['cpu_temp']:.0f} °C")
        if r.get("fan_rpm"):
            bits.append(f"fans {r['fan_rpm']:.0f} rpm")
        return "; " + ", ".join(bits) if bits else ""


def server_config(cfg: dict) -> dict:
    """The model server for asking: its own port and two slots."""
    out = copy.deepcopy(cfg)
    out["server"].update({"port": cfg["ask"]["port"], "context": cfg["ask"]["context"], "sleep_idle_seconds": -1,
                          "extra_args": list(cfg["server"].get("extra_args", [])) + ["-np", "2"]})
    out["server"].pop("slot_save_path", None)        # the chat's readings (bonsai/readings.py); a run keeps none
    return out


def model_taken(cfg: dict) -> str | None:
    """Why a run cannot load the model now, or None if it can. There is room for one copy of it in memory: not
    while the chat holds it, nor while any other model server runs. That may be another run (a second
    `bonsai ask` would take its server for this one's, or stop it as one left behind), a test, or a server
    that a crashed bonsai left behind. `bonsai code` and the measurements that start a run's server ask this too."""
    if Client(base_url(cfg)).healthy():
        return ("bonsai's chat is holding the model in memory, and there is not room for a second copy.\n"
                "Close the chat first (its Shut down button, or: bin/bonsai --stop-server).")
    held = model_servers()
    return held_elsewhere(held) if held else None


@contextlib.contextmanager
def loaded_model(cfg: dict, term: Terminal, *, use_adapter: bool, layout: str, fast: bool, abliterated: bool = False):
    """The model for one run: the server is started before and stopped after, whatever happens in between.

    Gives an object with `model` (paced, unless `fast`), `display` and `throttle`; the throttle's
    numbers can still be read afterwards. `abliterated` runs the config's second model file."""
    cooling = cfg["cooling"]
    server = Server(server_config(cfg), name=SERVER_NAME, adapter_on=use_adapter and not abliterated)
    server.abliterated = abliterated
    meter = EnergyMeter()
    meter.start()
    session = types.SimpleNamespace(model=None, display=Display(term, meter), throttle=Throttle(None))
    try:
        server.ensure()
        watching = None
        if not fast:
            watching = meter if getattr(meter, "available", False) else None
            session.throttle = Throttle(server.pid, burst_s=cooling["burst_seconds"], rest_ratio=cooling["rest"],
                                        meter=watching, max_temp=cooling["max_temp"], max_fan_rpm=cooling["max_fan_rpm"],
                                        max_hold_s=cooling["max_hold_seconds"],
                                        say=lambda text: term.line(term.dim("\n   " + text)))
            session.throttle.start()
        if session.throttle.enabled:
            limit = f", and is held still above {cooling['max_temp']:g} °C" if cooling["max_temp"] and watching else ""
            term.line(term.dim(f"Taking it slowly to keep the machine cool: the model works in {cooling['burst_seconds']:g} s "
                               f"bursts and rests {cooling['rest']:g} s for each second worked{limit}. --fast switches this off."))
        session.model = PacedModel(server.client, session.throttle, on_text=session.display.text, history=layout)
        yield session
    finally:
        session.throttle.close()
        server.stop()
        meter.stop()


def learn(found: finder.Finder, embedder, cfg: dict, session, term: Terminal, fast: bool) -> dict:
    """Give a run's finder its vectors, so that its search goes by meaning too. Returns what that took.

    The embedding model gets a server of its own for the run. A text that was indexed before is
    read from the kept index; a new one is read by the model once, with the rests and the
    temperature limit of the [cooling] settings (--fast: flat out). If the model cannot be
    started, the search still goes by words, and the run says so.
    """
    cooling, meter = cfg["cooling"], session.display.meter

    def pause(worked: float) -> None:
        if fast:
            return
        time.sleep(worked * cooling["rest"])
        held = 0.0
        while meter and session.throttle.too_hot(meter.latest()) and held < cooling["max_hold_seconds"]:
            time.sleep(2.0)
            held += 2.0

    said = [0]

    def progress(done: int, of: int) -> None:
        if done < of and done - said[0] >= of / 8:
            said[0] = done
            term.line(term.dim(f"   {done:,} of {of:,} passages read"))

    try:
        embedder.start()
        term.line(term.dim(f"Search: {len(found.passages):,} passages. Reading them with the embedding model, once "
                           "for this text ..."))
        made = found.learn(embedder, config.app_dir() / "finder", pause, progress)
    except (ServerStartError, ServerError, OSError, ValueError) as e:
        found.meaning = found.embedder = None
        term.line(term.dim(f"The embedding model could not be used ({clean(str(e))[:200]}); the search goes by words only."))
        return {"passages": len(found.passages), "failed": str(e)[:300]}
    term.line(term.dim("   taken from the index kept from an earlier run" if made.get("kept") else
                       f"   done in {made['seconds']:.0f} s, and kept for the next run"))
    return made


class WrongLayout(ValueError):
    pass


ABLITERATED_HELP = ("use the config's second model file: the same model with its refusals taken out. The adapter "
                    "was not trained for it and stays off")


def history_layout(setting: str, adapter: str | None) -> tuple[str, str]:
    """(how past replies are written into the prompt, a warning or "").

    An adapter needs the layout it was trained with, which its note file names; an adapter without
    a note was trained with the model's own template, and so was the plain model. `setting` is
    "auto" to follow that, or one of the layouts to try another on purpose.
    """
    note = adapter_note(adapter).get("history") if adapter else None
    trained = note or "template"
    if trained not in rlm.HISTORY_LAYOUTS:
        raise WrongLayout(f"the note file beside the adapter names a prompt layout this version does not know: {note!r}")
    if setting == "auto":
        return trained, ""
    if setting not in rlm.HISTORY_LAYOUTS:
        raise WrongLayout(f"history must be \"auto\" or one of {', '.join(rlm.HISTORY_LAYOUTS)}, not {setting!r}")
    warning = ""
    if adapter and setting != trained:
        warning = (f"Note: this adapter was trained with past replies written the \"{trained}\" way; this run writes "
                   f"them the \"{setting}\" way.")
    return setting, warning


def sub_call_size(setting: str, adapter: str | None) -> str:
    """Which size of a sub-call the prompt gives: "real" or "paper".

    "auto" is the real size for the plain model, which acts on it, and for an adapter the one it
    was trained with: its note file names it (`"sub_call_size"`), and an adapter whose note does
    not was trained with the paper's two sentences. Measured on 2026-11-26: the first adapter makes
    sub-calls of the same size whichever it is told.
    """
    if setting != "auto":
        return setting
    if not adapter:
        return "real"
    return "real" if adapter_note(adapter).get("sub_call_size") == "real" else "paper"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="bonsai ask",
        description="Ask a question about a file or a folder. The model works on it by writing code, and that "
                    "code runs only in the box. Ctrl-C stops everything.")
    ap.add_argument("path", help="a text file, or a folder of text files")
    ap.add_argument("question")
    ap.add_argument("--plain", action="store_true", help="use the model without the trained adapter")
    ap.add_argument("--abliterated", action="store_true", help=ABLITERATED_HELP)
    ap.add_argument("--turns", type=int, default=None, help="most turns the model gets (default: from the config)")
    ap.add_argument("--minutes", type=float, default=None, help="stop after this long (default: from the config)")
    ap.add_argument("--fast", action="store_true",
                    help="let the model run flat out: about three times quicker, and the machine gets hot")
    ap.add_argument("--max-temp", type=float, default=None, metavar="CELSIUS",
                    help="hold the model still while the CPU or GPU is hotter than this (default: from the config)")
    ap.add_argument("--orchestrate", action=argparse.BooleanOptionalAction, default=None,
                    help="add the paper's second set of instructions: plan first, and hand long reading to "
                         "sub-calls (default: from the config)")
    ap.add_argument("--search", action=argparse.BooleanOptionalAction, default=None,
                    help="give the model's code a search() over the text: passages found by their words and, with "
                         "the config's embedding model, by meaning (default: from the config)")
    ap.add_argument("--history", choices=("auto",) + rlm.HISTORY_LAYOUTS, default=None,
                    help="how past replies are written into the prompt (default: from the config; auto follows "
                         "the adapter's note file)")
    args = ap.parse_args(argv)
    term = Terminal(sys.stdout)

    try:
        context, described, is_folder = gather(args.path)
    except Unreadable as e:
        term.line(str(e))
        return 1
    ok, why = lockdown.ready()
    if not ok:
        term.line(why)
        return 1

    cfg = config.load()
    ask, cooling = cfg["ask"], cfg["cooling"]
    if args.max_temp is not None:
        cooling["max_temp"] = args.max_temp
    taken = model_taken(cfg)
    if taken:
        term.line(taken)
        return 1
    adapter = adapter_file(cfg)
    other = abliterated_file(cfg) if args.abliterated else None
    if args.abliterated and not other:
        term.line(f"no model file at {cfg['model'].get('abliterated') or '(not set in the config)'}")
        return 1
    use_adapter = bool(adapter) and not args.plain and not other      # the adapter was trained for the first model
    try:
        layout, warning = history_layout(args.history or ask["history"], adapter if use_adapter else None)
    except WrongLayout as e:
        term.line(str(e))
        return 1
    if ask["sub_call_size"] not in SUB_CALL_SIZES:
        term.line(f"sub_call_size in the config must be \"auto\", \"real\" or \"paper\", not {ask['sub_call_size']!r}")
        return 1
    size_told = sub_call_size(ask["sub_call_size"], adapter if use_adapter else None)
    orchestrate = ask["orchestrator"] if args.orchestrate is None else args.orchestrate
    sizes = (int(ask["orchestrator_sub_chars"]), int(ask["orchestrator_batch"])) if orchestrate else None
    search = bool(ask["search"]) if args.search is None else args.search

    term.line(f"Text: {described}")
    if warning:
        term.line(warning)
    term.line(term.dim(lockdown.CHECKING))
    try:
        selftest.ensure()
    except (selftest.GuardrailError, lockdown.DockerError) as e:
        term.line(str(e))
        return 1
    term.line(term.dim(lockdown.CHECKED + (f" Loading the abliterated model ({os.path.basename(other)}) ..." if other else
                                           " Loading the model "
                                           + ("with the trained adapter ..." if use_adapter else "without the adapter ..."))))

    result = None
    told_size = None                      # tokens one sub-call can take, if the model is told the real figure
    found = finder.Finder(context, folder=is_folder) if search else None
    embedder = embedder_for(cfg) if search else None
    index = None                          # what making the search's index took
    if search and embedder is None:
        term.line(term.dim(f"Search: {len(found.passages):,} passages, found by their words. (No embedding model at "
                           f"{cfg['model'].get('embedding') or '(not set in the config)'}, so not by meaning.)"))
    try:
        with loaded_model(cfg, term, use_adapter=use_adapter, layout=layout, fast=args.fast, abliterated=bool(other)) as session:
            if size_told == "real":
                told_size = session.model.sub_call_room()     # None if the server does not say: the paper's text then
            if embedder is not None:
                index = learn(found, embedder, cfg, session, term, args.fast)
            question = (FOLDER_NOTE if is_folder else "") + args.question
            result = rlm.run(question, context, session.model, max_turns=args.turns or ask["max_turns"],
                             max_seconds=(args.minutes or ask["max_minutes"]) * 60, stop_on_repeats=2,
                             on_event=session.display.event, code_block_feedback=bool(ask["code_block_feedback"]),
                             orchestrator=sizes, sub_call_tokens=told_size,
                             answer_at_limit=bool(ask["answer_at_limit"]),
                             tools=found.tools() if found else None)
    except (ServerStartError, ServerError, lockdown.DockerError, selftest.GuardrailError) as e:
        term.line(str(e))
        return 1
    except KeyboardInterrupt:
        term.line("\nstopped")
        return 130
    finally:
        if embedder is not None:
            embedder.stop()
    throttle = session.throttle

    term.line()
    if result.answer is not None:
        term.line("Answer: " + clean(result.answer))
        if result.at_limit:
            term.line(term.dim(f"   (a best guess: the run was {AT_LIMIT_SHOWN.get(result.stop, 'at a limit')} before the "
                               "model had submitted an answer, so it was asked for the best one it had)"))
    elif result.stop == "interrupted":
        term.line("Stopped.")
    elif result.stop == "repeating":
        term.line("No answer: the model kept writing nearly the same thing turn after turn, so the run was stopped.")
    else:
        term.line(f"No answer ({result.stop}" + (f": {clean(str(result.error))[:300]}" if result.error else "") + ").")
    used = tokens(result.calls)
    paused = f", {throttle.rested_s:.0f} s of that resting" if throttle.rested_s else ""
    if throttle.hottest:
        paused += f", hottest {throttle.hottest:.0f} °C"
    asked = ("", " and one request for a best answer", " and two requests for a best answer")[
        min(2, sum(bool(c.get("at_limit")) for c in result.calls))]
    searches = f", {len(found.log)} searches" if found else ""
    term.line(term.dim(f"{result.turns} turns{asked}, {result.blocks_run} blocks run in the box, {result.sub_calls} "
                       f"sub-calls{searches}, {used['written']} tokens written, {result.seconds:.0f} s{paused}"))
    term.line(term.dim(f"tokens read: {used['read']} new, {used['reused']} taken from the cache (the main "
                       f"conversation: {used['root_read']} new, {used['root_reused']} from the cache)"))
    saved = save(cfg, args, described, use_adapter, result,
                 {"history_layout": layout, "orchestrator": list(sizes) if sizes else None,
                  "code_block_feedback": bool(ask["code_block_feedback"]),
                  "answer_at_limit": bool(ask["answer_at_limit"]), "sub_call_tokens": told_size, "tokens": used,
                  "rested_seconds": round(throttle.rested_s, 1), "model": os.path.basename(other) if other else None,
                  "search": searched(found, index)})
    term.line(term.dim(f"transcript: {saved}"))
    return 0 if result.answer is not None else 130 if result.stop == "interrupted" else 2


def embedder_for(cfg: dict):
    """The embedding model for a run's search, or None if the config names no file that is there."""
    return finder.EmbedServer(cfg) if finder.embedding_file(cfg) else None


def searched(found: finder.Finder | None, index: dict | None) -> dict | None:
    """What a run's transcript keeps about its search: how the text was indexed, and every search made."""
    if found is None:
        return None
    return {"passages": len(found.passages), "by": "meaning and words" if found.meaning is not None else "words",
            "embedder": found.embedder.name if found.meaning is not None else None, "index": index,
            "searches": found.log}


def tokens(calls: list[dict]) -> dict:
    """Totals over a run's model calls: tokens written, tokens read, and tokens taken from the server's cache."""
    out = {"written": 0, "read": 0, "reused": 0, "root_read": 0, "root_reused": 0, "root_written": 0}
    for c in calls:
        out["written"] += c.get("reply_tokens") or 0
        out["read"] += c.get("read_tokens") or 0
        out["reused"] += c.get("reused_tokens") or 0
        if c.get("root"):
            out["root_written"] += c.get("reply_tokens") or 0
            out["root_read"] += c.get("read_tokens") or 0
            out["root_reused"] += c.get("reused_tokens") or 0
    return out


def save(cfg: dict, args, described: str, used_adapter: bool, result: rlm.Result, settings: dict | None = None) -> Path:
    folder = config.app_dir() / "asks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.datetime.now():%Y%m%d-%H%M%S}.json"
    n = 1
    while path.exists():                      # two runs within one second
        n += 1
        path = folder / f"{path.stem.split('_')[0]}_{n}.json"
    path.write_text(json.dumps({
        "path": str(Path(args.path).expanduser()), "text": described, "question": args.question,
        "adapter": os.path.basename(cfg["model"]["adapter"]) if used_adapter else None, **(settings or {}),
        "answer": result.answer, "at_limit": result.at_limit, "stop": result.stop, "error": result.error,
        "turns": result.turns,
        "sub_calls": result.sub_calls, "seconds": round(result.seconds, 1), "history": result.history,
        "sub_log": result.sub_log, "calls": result.calls}, indent=1))
    return path


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
