"""Runs of the assistant and the coding agent, for the app's window.

`bonsai ask` and `bonsai code` each make one run and print it as it goes. The window needs the same
run as a list of events it can draw while the run goes on (and draw again after a reload), the
earlier runs as a list, and a run's changes written to its folder when the owner says so.

Nothing about a run itself is different here: the loop is rlm.run, the code runs in the box, the
model is the run's own server with the chat's model unloaded meanwhile, and a change is checked and
written by coding.py. A run is saved where the two commands save theirs and in their form, with a
few keys more, so one made in the window can be applied from the terminal and the other way round.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import types
from dataclasses import asdict
from pathlib import Path

from . import ask, coding, config, finder, projects, rlm, window
from .box import lockdown, selftest
from .box.box import BoxError, checked_changes, plain_path
from .client import ServerError
from .server import Server, ServerStartError, abliterated_file, adapter_file
from .throttle import Throttle

OUTPUT_LINES = 14          # of what a block printed, as many lines are shown as `bonsai ask` shows
OUTPUT_WIDTH = 400         # and a line is cut after this many characters
LISTED = 60                # the newest runs of each kind that the window lists
MODES = ("ask", "code")
MAX_QUESTION = 20_000


class Refused(ValueError):
    """A run, or a step of one, that is not started, and why. `status` is what the page is told (HTTP)."""

    def __init__(self, message: str, status: int = 400, problems: list[str] | None = None):
        super().__init__(message)
        self.status = status
        self.problems = problems or []


# ---------------------------------------------------------------------- a file or folder, as the window names it

def source(path: str, mode: str) -> dict:
    """What a path holds: its kind, name, how many text files and characters, and how many files are left out.

    Reads it the way a run would (ask.gather, and for a project coding.py's rule about file names),
    so what the window says before a run is what the run gets. Raises ask.Unreadable."""
    if not isinstance(path, str) or not path.strip():
        raise ask.Unreadable("no file or folder was named")
    target = Path(path.strip()).expanduser().absolute()
    if not target.exists():
        raise ask.Unreadable(f"not found: {target}")
    if mode == "code" and not target.is_dir():
        raise ask.Unreadable(f"not a folder: {target}")
    if target.is_dir():
        files, skipped = ask.folder_files(target)
        if mode == "code":
            plain = {p: t for p, t in files.items() if plain_path(p)}
            skipped, files = skipped + len(files) - len(plain), plain
            if not files:
                raise ask.Unreadable(f"no text files found in {target}")
            chars = sum(map(len, files.values()))
        else:
            chars = len(ask.as_one_text(files))
        return {"kind": "folder", "name": target.name or str(target), "path": window.tilde(target), "files": len(files),
                "chars": chars, "leftOut": skipped}
    text, _, _ = ask.gather(str(target))
    return {"kind": "file", "name": target.name, "path": window.tilde(target), "files": 1, "chars": len(text), "leftOut": 0}


def choose(kind: str, prompt: str) -> str | None:
    """The path of a file or folder picked in the Mac's own dialog; None if the dialog was closed without one.

    A page in a browser is not told where a file lives, so the app asks for it itself."""
    if sys.platform != "darwin" or not shutil.which("osascript"):
        raise Refused("Choosing in a dialog works on a Mac only. Type the path instead.")
    what = "folder" if kind == "folder" else "file"
    script = f"POSIX path of (choose {what} with prompt {json.dumps(prompt)})"
    try:
        done = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


CODE_NAMES = {"python": "code.py", "js": "code.js", "html": "page.html", "shell": "script.sh", "docker": "Dockerfile"}


def save_code(text: str, lang: str) -> str | None:
    """Write the code of a chat reply to a file the owner names in the Mac's own dialog. None if the dialog was closed.

    A file that is there already is never replaced, as with `bonsai --save-code`."""
    if sys.platform != "darwin" or not shutil.which("osascript"):
        raise Refused("Saving from the window works on a Mac only. In Terminal: bin/bonsai --save-code FILE")
    if not isinstance(text, str) or not text or len(text) > 2_000_000:
        raise Refused("there is no code to save")
    name = CODE_NAMES.get(str(lang), "code.txt")
    script = f"POSIX path of (choose file name with prompt \"Save the code as\" default name {json.dumps(name)})"
    try:
        done = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return None
    target = done.stdout.strip() if done.returncode == 0 else ""
    if not target:
        return None
    try:
        with open(target, "x", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")
    except FileExistsError:
        raise Refused(f"{window.tilde(target)} is there already, and a file is never replaced. Choose another name.", 409) from None
    except OSError as e:
        raise Refused(f"could not write {window.tilde(target)}: {e}", 409) from e
    return window.tilde(target)


# ---------------------------------------------------------------------- a saved run, as the window shows it

_STEM = re.compile(r"^\d{8}-\d{6}(?:_\d+)?$")
_DESCRIBED = re.compile(r"^.*?(?P<slash>/)?, (?:(?P<files>[\d,]+) files, )?(?P<chars>[\d,]+) characters"
                        r"(?:; left out (?P<left>[\d,]+) )?")


def folder(mode: str) -> Path:
    return config.app_dir() / ("asks" if mode == "ask" else "changes")


def _number(text: str | None) -> int | None:
    return int(text.replace(",", "")) if text else None


def split_reply(text: str) -> tuple[str, str | None]:
    """(what the model said before its code, the code it wanted run or None). A block that was cut off counts as code."""
    visible = rlm.strip_leaked_reasoning(text)
    at = visible.find("```repl")
    if at < 0:
        return visible.strip(), None
    blocks = rlm.find_code_blocks(visible)
    if not blocks:
        return visible[:at].strip(), visible[at + 7:].lstrip("\n")
    return visible[:at].strip(), "\n\n".join(blocks)


def shown_output(text: str) -> tuple[str, int, str | None]:
    """(the first lines of what a turn's blocks printed, how many more lines there were, what the tests said if they ran).

    `text` is the message the model gets (rlm.format_repl_outputs): its headings and its list of
    variables are for the model and are left out here."""
    body = re.sub(r"^REPL output(?: \(block \d+\))?:\n", "", text, flags=re.M)
    body = re.sub(r"^REPL variables: \[.*\]\n?", "", body, flags=re.M)
    tests = None
    if re.search(r"^exit code \d+: every test passed", body, flags=re.M):
        tests = "passed"
    if re.search(r"^exit code \d+: NOT every test passed", body, flags=re.M):
        tests = "failed"
    if body.strip() == "No output":
        return "", 0, tests
    lines = ask.clean(body).strip("\n").splitlines()
    shown = [line if len(line) <= OUTPUT_WIDTH else line[:OUTPUT_WIDTH] + " …" for line in lines[:OUTPUT_LINES]]
    return "\n".join(shown), max(0, len(lines) - OUTPUT_LINES), tests


def turns_shown(record: dict) -> list[dict]:
    """A run's turns as the window draws them, worked out from what was saved: the messages and the model calls."""
    history = record.get("history") or []
    roots = [c for c in (record.get("calls") or []) if c.get("root")]
    noted = record.get("shown") or []              # what only the window's own runs record: heat, and sub-calls by turn
    limits = {why: stop for stop, why in rlm.AT_LIMIT_WHY.items()}
    turns: list[dict] = []
    limit = asked_at = None
    for message in history[3:]:                     # after the instructions, the question and the first turn's prompt
        content = str(message.get("content") or "")
        if message.get("role") == "assistant":
            call = roots[len(turns)] if len(turns) < len(roots) else {}
            says, code = split_reply(content)
            turn = {"says": ask.clean(says), "code": None if code is None else ask.clean(code), "out": "", "more": 0,
                    "tokens": call.get("reply_tokens") or 0, "seconds": round((call.get("wall_ms") or 0) / 1000, 1),
                    "read": call.get("read_tokens") or 0, "reused": call.get("reused_tokens") or 0}
            if limit:
                turn["limit"], limit = limit, None
            extra = noted[len(turns)] if len(turns) < len(noted) and isinstance(noted[len(turns)], dict) else {}
            for key in ("watts", "cpu", "subs"):
                if extra.get(key) is not None:
                    turn[key] = extra[key]
            turns.append(turn)
        elif message.get("role") == "user":
            if content.startswith("REPL output") and turns:
                turns[-1]["out"], turns[-1]["more"], tests = shown_output(content)
                if tests:
                    turns[-1]["tests"] = tests
            elif content.startswith("No REPL output:") and turns:
                turns[-1]["told"] = True
            elif content == rlm.AT_LIMIT_AGAIN:
                limit = asked_at                    # the second request at the same limit
            else:
                for why, stop in limits.items():
                    if content.startswith(why):
                        limit = asked_at = stop
    return turns


def _source_of(mode: str, record: dict) -> dict:
    """The file or folder of a saved run. A run made in the window says it; one made by the command is read from its line of text."""
    kept = record.get("source")
    if isinstance(kept, dict) and (kept.get("path") or record.get("scope")):      # a question asked in a place has no path
        return {key: kept.get(key) for key in ("kind", "name", "path", "files", "chars", "leftOut")}
    path = Path(str(record.get("path" if mode == "ask" else "folder") or ""))
    m = _DESCRIBED.match(str(record.get("text") or "")) if mode == "ask" else None
    is_folder = mode == "code" or bool(m and m.group("slash"))
    return {"kind": "folder" if is_folder else "file", "name": path.name, "path": window.tilde(path),
            "files": _number(m.group("files")) if m else None, "chars": _number(m.group("chars")) if m else None,
            "leftOut": (_number(m.group("left")) or 0) if m else 0}


def _result(mode: str, record: dict) -> dict:
    used = record.get("tokens") or ask.tokens(record.get("calls") or [])
    history = record.get("history") or []
    blocks = sum(len(re.findall(r"^REPL output", str(m.get("content") or ""), flags=re.M)) for m in history[3:]
                 if m.get("role") == "user")
    out = {"answer": record.get("answer"), "stop": record.get("stop") or "", "at_limit": bool(record.get("at_limit")),
           "error": record.get("error"), "turns": record.get("turns") or 0, "blocks": blocks,
           "sub_calls": record.get("sub_calls") or 0, "seconds": record.get("seconds") or 0,
           "rested": record.get("rested_seconds") or 0, "hottest": record.get("hottest"),
           "tokens": {key: used.get(key) or 0 for key in ("written", "read", "reused")},
           "tests": None, "diff": "", "skipped": [], "leftOut": [], "applied": None}
    if out["answer"] is not None:
        out["answer"] = ask.clean(str(out["answer"]))
    if mode == "code":
        changes = record.get("changes") or {}
        verdict = record.get("tests")
        out.update(tests=ask.clean(str(verdict).splitlines()[0]) if verdict else None,
                   diff=ask.clean(str(record.get("diff") or "")),
                   skipped=[[ask.clean(str(p)), ask.clean(str(why))] for p, why in (changes.get("skipped") or [])[:coding.LEFT_OUT_SHOWN]],
                   leftOut=[ask.clean(str(p))[:160] for p in (record.get("left_out") or [])[:coding.LEFT_OUT_SHOWN]],
                   applied=record.get("applied") or None)
    return out


def summary(mode: str, path: Path, record: dict) -> dict:
    """A saved run without its turns: enough for the list and for the card that says how it ended."""
    stem = path.stem
    when = datetime.datetime.strptime(stem[:15], "%Y%m%d-%H%M%S")
    history = record.get("history") or []
    said = re.search(r"Turn 1/(\d+):", str(history[2].get("content"))) if len(history) > 2 else None
    out = {"id": f"{mode}-{stem}", "created_at": when.strftime("%Y-%m-%dT%H:%M:%S"), "saved": window.tilde(path),
           "source": _source_of(mode, record), "question": ask.clean(str(record.get("question" if mode == "ask" else "task") or "")),
           "adapter": bool(record.get("adapter")), "model": record.get("model") or None,
           "scope": record.get("scope") if isinstance(record.get("scope"), dict) else None,
           "pace": record.get("pace") or ("cool" if (record.get("rested_seconds") or 0) > 0 else "fast"),
           "maxTurns": record.get("max_turns") or (int(said.group(1)) if said else record.get("turns") or 0),
           "turns": None, "result": _result(mode, record)}
    if mode == "code":
        patch = path.with_suffix(".patch")
        out["patch"] = window.tilde(patch) if patch.exists() and record.get("diff") else None
        command = record.get("test_command")
        out["testCommand"] = " ".join(command) if isinstance(command, list) else "pytest"
    return out


_summaries: dict[str, tuple[float, dict]] = {}      # a saved run's summary, kept until its file changes


def _read(path: Path) -> dict | None:
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def listed(mode: str) -> list[dict]:
    """The newest saved runs of one kind, newest first, without their turns."""
    try:
        paths = sorted((p for p in folder(mode).glob("*.json") if _STEM.match(p.stem)), key=lambda p: p.stem, reverse=True)
    except OSError:
        return []
    out = []
    for path in paths[:LISTED]:
        try:
            changed = path.stat().st_mtime
        except OSError:
            continue
        kept = _summaries.get(str(path))
        if kept is None or kept[0] != changed:
            record = _read(path)
            if record is None:
                continue
            try:
                kept = (changed, summary(mode, path, record))
            except (ValueError, TypeError, KeyError, AttributeError, IndexError):
                continue                              # a file that is not a saved run after all
            _summaries[str(path)] = kept
        out.append(kept[1])
    return out


def saved_path(run_id: str) -> tuple[str, Path]:
    """(the kind of run, where it is saved) for one of the window's run numbers. Refuses anything that is not one."""
    mode, _, stem = str(run_id).partition("-")
    if mode not in MODES or not _STEM.match(stem):
        raise Refused("there is no such run", 404)
    return mode, folder(mode) / f"{stem}.json"


def one(run_id: str) -> dict:
    """A saved run with its turns."""
    mode, path = saved_path(run_id)
    record = _read(path)
    if record is None:
        raise Refused("there is no such run", 404)
    out = dict(summary(mode, path, record))
    out["turns"] = turns_shown(record)
    return out


def recent(mode: str, limit: int = 4) -> list[dict]:
    """The files and folders of the newest runs, each once, if they are still there."""
    out, seen = [], set()
    for run in listed(mode):
        src = run["source"]
        if not src["path"] or src["path"] in seen or not Path(src["path"]).expanduser().exists():
            continue
        seen.add(src["path"])
        out.append(src)
        if len(out) >= limit:
            break
    return out


def everything() -> dict:
    return {"asks": listed("ask"), "codeRuns": listed("code"), "recentSources": recent("ask"), "recentProjects": recent("code")}


# ---------------------------------------------------------------------- writing a run's changes

def apply(run_id: str) -> list[str]:
    """Write the changes of a saved run of the coding agent to its folder: all of them or none (coding.apply).

    What was done is noted in the saved run, so the list can say that it is written."""
    mode, path = saved_path(run_id)
    record = _read(path) if mode == "code" else None
    if record is None:
        raise Refused("there is no such run", 404)
    try:
        target, originals = Path(record["folder"]), record["originals"]
        changes, _ = coding.known(checked_changes(record["changes"]), originals)      # a file on disk is a stranger's text too
    except (KeyError, TypeError, ValueError) as e:
        raise Refused(f"{window.tilde(path)} is not a saved run of the coding agent: {e}") from e
    if not target.is_dir():
        raise Refused(f"the folder the change was made for is gone: {window.tilde(target)}", 409)
    if coding.empty(changes):
        raise Refused("that run changed nothing", 409)
    problems = coding.check(target, originals, changes)
    if problems:
        raise Refused("nothing was written: it is all of the changes or none", 409, [ask.clean(p) for p in problems])
    try:
        done = coding.apply(target, originals, changes)
    except (coding.Refused, OSError) as e:
        raise Refused(ask.clean(str(e)), 409) from e
    record["applied"] = done
    record["applied_at"] = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    path.write_text(json.dumps(record, indent=1))
    return done


# ---------------------------------------------------------------------- a run that is going on

class Job:
    """One run, in a thread of its own, with everything that happens in it kept as a numbered list of events.

    The page reads the list as it grows (`read`), and reads it again from the start after a reload."""

    def __init__(self, mode: str, shown: dict):
        self.mode = mode
        self.shown = shown                 # the run as the window draws it before there is a result
        self.events: list[dict] = []
        self.running = True
        self.stop = threading.Event()      # the owner asked for the run to stop
        self.turn, self.of = 0, shown.get("maxTurns") or 0
        self._more = threading.Condition()

    def emit(self, event: dict) -> None:
        with self._more:
            if not self.running:
                return                     # the result was the last word
            event["n"] = len(self.events)
            self.events.append(event)
            if event["type"] == "turn":
                self.turn, self.of = event["turn"], event["of"]
            if event["type"] == "result":
                self.running = False
            self._more.notify_all()

    def read(self, after: int = 0, wait: float = 20.0):
        """The events from number `after` on, as they come; ends after the result, or when nothing came for `wait` seconds."""
        at = max(0, int(after))
        while True:
            with self._more:
                if at >= len(self.events):
                    if not self.running or not self._more.wait(timeout=wait):
                        return
                batch = self.events[at:]
            at += len(batch)
            # What was written long ago is told in fewer lines: the pieces of a reply in one, and of the clock only the last.
            out: list[dict] = []
            for event in batch:
                if out and event["type"] == out[-1]["type"] == "text":
                    out[-1] = {"type": "text", "piece": out[-1]["piece"] + event["piece"], "n": event["n"]}
                elif out and event["type"] == out[-1]["type"] == "clock":
                    out[-1] = event
                else:
                    out.append(event)
            yield from out
            if batch[-1]["type"] == "result":
                return

    def state(self) -> dict:
        return {"id": self.shown["id"], "mode": self.mode, "running": self.running, "turn": self.turn, "of": self.of}


class Watched(ask.PacedModel):
    """The model of a run in the window: what it writes goes to the page as it comes, and it can be told to stop."""

    def __init__(self, client, throttle: Throttle, job: Job, **kw):
        super().__init__(client, throttle, on_text=lambda piece: job.emit({"type": "text", "piece": ask.clean(piece)}), **kw)
        self.job = job

    def _generate(self, prompt: str, max_tokens: int, sampling: dict, on_text) -> dict:
        def watched(piece: str) -> None:
            if self.job.stop.is_set():
                raise KeyboardInterrupt        # the client takes this as "stop now" and closes the connection
            if on_text:
                on_text(piece)
        return super()._generate(prompt, max_tokens, sampling, watched)

    def sub(self, prompt: str) -> dict:
        # A sub-call is asked for by code that is running in the box. Stopping must not cut that
        # conversation with the box in the middle, so the code gets an error as its answer instead,
        # the block ends, and the run stops at its next step.
        if self.job.stop.is_set():
            raise RuntimeError("the run was stopped")
        try:
            return super().sub(prompt)
        except KeyboardInterrupt:
            raise RuntimeError("the run was stopped") from None


def default_server(cfg: dict, adapter_on: bool):
    return Server(cfg, name=ask.SERVER_NAME, adapter_on=adapter_on)


def start(app, body: dict) -> Job:
    """Begin a run for the window and return it at once; it goes on in a thread of its own. Raises Refused."""
    mode = body.get("mode")
    question = body.get("question")
    if mode not in MODES:
        raise Refused("say whether it is a question (ask) or a change (code)")
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION:
        raise Refused("the question is missing" if mode == "ask" else "the task is missing")
    if app.job is not None and app.job.running:
        raise Refused("a run is going on already; there is room for one copy of the model", 409)
    if app.generating.locked():
        raise Refused("a reply is being written; stop it first", 409)
    # A question is about a file or folder that is named, or it is asked in one of the assistant's places
    # (General, or a project) and reads what is attached there.
    scope = None
    if mode == "ask" and body.get("scope") is not None:
        try:
            place = app.projects.place(body.get("scope"))
        except projects.Refused as e:
            raise Refused(str(e)) from e
        src = app.projects.shown(place)
        if not src["attached"]:
            raise Refused(f"nothing is attached to {src['name']} yet" if place is not None else
                          "nothing is attached to General yet, and no project is switched on for it")
        scope = {"id": projects.GENERAL if place is None else place, "name": src["name"]}
    else:
        try:
            src = source(str(body.get("path") or ""), mode)
        except ask.Unreadable as e:
            raise Refused(str(e)) from e
    ok, why = app.box_ready()
    if not ok:
        raise Refused(why, 409)
    cfg = app.cfg
    adapter = adapter_file(cfg)
    if body.get("adapter") and not adapter:
        raise Refused(f"no adapter file at {cfg['model'].get('adapter') or '(not set in the config)'}")
    # The second model file (the one with its refusals taken out) can run a question or a change too. A run
    # that does not say takes the model the chat is switched to, so that one switch holds for all three uses.
    wanted = body.get("abliterated")
    if wanted is None:
        wanted = bool(getattr(app.model_server, "abliterated", False))
    other = abliterated_file(cfg) if wanted else None
    if wanted and not other:
        raise Refused(f"no model file at {cfg['model'].get('abliterated') or '(not set in the config)'}")
    if other and body.get("adapter"):
        raise Refused("the adapter was trained for the default model; choose one of the two")
    limits = cfg[mode]
    test = str(body.get("test") or "").strip()
    try:
        command = (shlex.split(test if test else cfg["code"]["test_command"]) or None) if mode == "code" else None
        layout, _ = ask.history_layout(cfg["ask"]["history"], adapter if body.get("adapter") else None)
    except (ask.WrongLayout, ValueError) as e:
        raise Refused(str(e)) from e
    # A question asked in the window gets a search() over what it reads, unless the config says otherwise
    # ([app] ask_search; [ask] search switches it on for the command and the window alike). A request can say so itself.
    search = body.get("search")
    if search is None:
        search = bool(cfg.get("app", {}).get("ask_search")) or bool(cfg["ask"].get("search"))
    plan = types.SimpleNamespace(
        mode=mode, question=question.strip(), path=Path(src["path"]).expanduser() if src["path"] else None, source=src, scope=scope,
        search=mode == "ask" and bool(search),
        adapter=adapter if body.get("adapter") else None, model=other, fast=body.get("pace") == "fast", layout=layout,
        test_command=command, max_turns=int(limits["max_turns"]), max_seconds=float(limits["max_minutes"]) * 60)
    now = datetime.datetime.now()
    job = Job(mode, {"id": f"{mode}-running-{now:%H%M%S}", "created_at": now.strftime("%Y-%m-%dT%H:%M:%S"), "saved": "",
                     "source": src, "scope": scope, "question": plan.question, "adapter": bool(plan.adapter),
                     "model": Path(plan.model).name if plan.model else None, "pace": "fast" if plan.fast else "cool", "maxTurns": plan.max_turns, "turns": [], "result": None})
    app.job = job
    threading.Thread(target=_work, args=(app, job, plan), daemon=True).start()
    return job


def _work(app, job: Job, plan) -> None:
    """The whole of a run, start to result. Whatever happens, the page gets a result and the job ends."""
    started = time.monotonic()
    throttle_box: list = []             # the throttle of the run, once there is one: the clock reads its rests
    box = None
    noted: list[dict] = []              # per turn: heat when the reply ended, and the sub-calls its code made
    done = threading.Event()

    def clock() -> None:
        stopped_at = None
        while not done.wait(1.0):
            rested = throttle_box[0].rested_s if throttle_box else 0.0
            job.emit({"type": "clock", "seconds": round(time.monotonic() - started, 1), "rested": round(rested, 1)})
            if job.stop.is_set():
                stopped_at = stopped_at or time.monotonic()
                if time.monotonic() - stopped_at > 12 and box is not None and not getattr(box, "dead", False):
                    box.close()             # a block that will not end: the box is removed under it

    def on_event(kind: str, d: dict) -> None:
        if kind in ("turn", "reply", "output", "limit") and job.stop.is_set():
            raise KeyboardInterrupt         # between the loop's own steps, where it is safe to stop (rlm.run handles it)
        if kind == "turn":
            job.emit({"type": "turn", "turn": d["turn"], "of": d["of"]})
        elif kind == "limit":
            job.emit({"type": "limit", "stop": d.get("stop")})
        elif kind == "reply":
            reading = (app.meter.latest() if app.meter else None) or {}
            heat = {"watts": round(reading["system_watts"]) if reading.get("system_watts") is not None else None,
                    "cpu": round(reading["cpu_temp"]) if reading.get("cpu_temp") is not None else None}
            noted.append({**heat, "subs": None})
            job.emit({"type": "reply", "turn": d.get("turn"), "at_limit": bool(d.get("at_limit")),
                      "reply_tokens": d.get("reply_tokens") or 0, "wall_ms": d.get("wall_ms") or 0,
                      "read_tokens": d.get("read_tokens") or 0, "reused_tokens": d.get("reused_tokens") or 0, **heat})
        elif kind == "sub":
            if noted:
                subs = noted[-1]["subs"] or {"count": 0, "in": 0, "out": 0, "seconds": 0.0}
                subs = {"count": subs["count"] + 1, "in": subs["in"] + (d.get("prompt_tokens") or 0),
                        "out": subs["out"] + (d.get("reply_tokens") or 0),
                        "seconds": round(subs["seconds"] + (d.get("wall_ms") or 0) / 1000, 1)}
                noted[-1]["subs"] = subs
            job.emit({"type": "sub", "prompt_tokens": d.get("prompt_tokens") or 0, "reply_tokens": d.get("reply_tokens") or 0,
                      "wall_ms": d.get("wall_ms") or 0})
        elif kind == "output":
            text, more, tests = shown_output(d.get("text") or "") if d.get("blocks") else ("", 0, None)
            job.emit({"type": "output", "turn": d.get("turn"), "blocks": d.get("blocks") or 0, "told": bool(d.get("told")),
                      "text": text, "more": more, "tests": tests})

    def failed(stop: str, error: str) -> None:
        result = _result(plan.mode, {"stop": stop, "error": ask.clean(error), "seconds": round(time.monotonic() - started, 1)})
        job.emit({"type": "result", "result": result, "run": None})

    threading.Thread(target=clock, daemon=True).start()
    embedder = None
    try:
        cfg = app.cfg
        ask_cfg = cfg["ask"]
        job.emit({"type": "phase", "text": f"Reading {plan.source['name']}"})
        preface, read = "", None
        if plan.scope:
            # everything attached to the place, read now, as one text in the layout of a folder
            read = app.projects.gather(None if plan.scope["id"] == projects.GENERAL else plan.scope["id"])
            context, described, is_folder, files = read["text"], read["described"], True, None
            plan.source, preface = read["source"], read["preface"]
            for gone in read["missing"]:
                job.emit({"type": "notice", "message": f"Left out, because it cannot be read now: {ask.clean(gone)}."})
        elif plan.mode == "ask":
            context, described, is_folder = ask.gather(str(plan.path))
            files = None
        else:
            folder_path = plan.path.resolve()
            files, skipped = ask.folder_files(folder_path)
            files = {p: t for p, t in files.items() if plain_path(p)}
            if not files:
                raise ask.Unreadable(f"no text files found in {folder_path}")
            context = ask.as_one_text(files)
        # the search over that text, for the model's code: its passages now, their vectors once the model is loaded
        found = finder.Finder(context, folder=is_folder) if plan.search else None
        embedder = ask.embedder_for(cfg) if found is not None else None
        index = None
        size = ask_cfg["sub_call_size"] if ask_cfg["sub_call_size"] in ask.SUB_CALL_SIZES else "auto"
        size_told = ask.sub_call_size(size, plan.adapter)
        orchestrate = bool(ask_cfg["orchestrator"]) and plan.mode == "ask"
        sizes = (int(ask_cfg["orchestrator_sub_chars"]), int(ask_cfg["orchestrator_batch"])) if orchestrate else None

        job.emit({"type": "phase", "text": "Testing the box before any model-written code runs"})
        box = app.run_box()
        box.start()
        # There is room for one copy of the model in memory: the chat's goes, and comes back with the next message.
        if app.model_server.client.healthy():
            job.emit({"type": "phase", "text": "Unloading the chat's model to make room"})
            if not app.unload():
                raise ServerStartError("the chat's model could not be unloaded, and there is not room for a second copy "
                                       "of it. Shut bonsai down and start it again.")
        job.emit({"type": "phase", "text": "Loading the abliterated model" if plan.model else
                  "Loading the model " + ("with the trained adapter" if plan.adapter else "without the adapter")})
        result, verdict, told_size = None, None, None
        with _loaded(app, job, plan, throttle_box) as model:
            if size_told == "real":
                told_size = model.sub_call_room()
            if job.stop.is_set():
                raise KeyboardInterrupt
            common = dict(box=box, max_turns=plan.max_turns, max_seconds=plan.max_seconds, stop_on_repeats=2,
                          on_event=on_event, code_block_feedback=bool(ask_cfg["code_block_feedback"]), sub_call_tokens=told_size)
            if plan.mode == "ask":
                if embedder is not None:
                    index = _learn(app, job, plan, found, embedder, throttle_box[0])
                question = (preface or (ask.FOLDER_NOTE if is_folder else "")) + plan.question
                result = rlm.run(question, context, model, orchestrator=sizes, answer_at_limit=bool(ask_cfg["answer_at_limit"]),
                                 tools=found.tools() if found is not None else None, **common)
            else:
                result = rlm.run(coding.CODE_NOTE + plan.question, context, model,
                                 project={"files": files, "test_command": plan.test_command}, **common)
        throttle = throttle_box[0]
        if plan.mode == "code" and result.changes is not None and not box.dead and result.stop != "interrupted":
            try:                              # the tests once more, run by this program on the copy as it now is
                verdict = box.execute("print(run_tests())").stdout.strip() or None
            except BoxError:
                pass

        used = ask.tokens(result.calls)
        extra = {"source": plan.source, "pace": "fast" if plan.fast else "cool", "max_turns": plan.max_turns,
                 "model": Path(plan.model).name if plan.model else None,
                 "hottest": round(throttle.hottest) if throttle.hottest else None, "shown": noted}
        if plan.mode == "ask":
            placed = {"path": "", "scope": plan.scope, "missing": read["missing"], "projects": read["projects"]} if plan.scope else {}
            saved = ask.save(cfg, types.SimpleNamespace(path=str(plan.path or ""), question=plan.question), described,
                             bool(plan.adapter), result,
                             {**placed, "history_layout": plan.layout, "orchestrator": list(sizes) if sizes else None,
                              "code_block_feedback": bool(ask_cfg["code_block_feedback"]),
                              "answer_at_limit": bool(ask_cfg["answer_at_limit"]), "sub_call_tokens": told_size, "tokens": used,
                              "rested_seconds": round(throttle.rested_s, 1), "search": ask.searched(found, index), **extra})
        else:
            # as coding.main keeps a run, so that `bonsai code --apply` takes one made here
            changes_read = result.changes is not None
            changes, odd = coding.known(result.changes or {"changed": {}, "added": {}, "deleted": []}, files)
            diff = coding.diff_text(files, changes)
            originals = {p: files[p] for p in list(changes["changed"]) + changes["deleted"]}
            saved, _ = coding.save({
                "folder": str(plan.path.resolve()), "task": plan.question,
                "adapter": Path(plan.adapter).name if plan.adapter else None, "test_command": plan.test_command,
                "answer": result.answer, "at_limit": result.at_limit, "stop": result.stop, "error": result.error,
                "turns": result.turns, "sub_calls": result.sub_calls, "seconds": round(result.seconds, 1), "tests": verdict,
                "changes": changes, "changes_read": changes_read, "left_out": odd, "originals": originals, "diff": diff,
                "history_layout": plan.layout, "sub_call_tokens": told_size, "tokens": used,
                "rested_seconds": round(throttle.rested_s, 1), "history": result.history, "sub_log": result.sub_log,
                "calls": result.calls, **extra})
        run = one(f"{plan.mode}-{saved.stem}")
        job.emit({"type": "result", "result": run["result"], "run": run})
    except KeyboardInterrupt:
        failed("interrupted", "")
    except ask.Unreadable as e:
        failed("not started", str(e))
    except (ServerStartError, ServerError) as e:
        failed("model error", str(e))
    except (lockdown.DockerError, selftest.GuardrailError, BoxError) as e:
        failed("box stopped", str(e))
    except Exception as e:  # noqa: BLE001 - whatever went wrong, the page is told, and the job ends
        failed("not started", f"{type(e).__name__}: {e}")
    finally:
        done.set()
        if embedder is not None:            # the embedding model's server, if the run searched by meaning
            with contextlib.suppress(Exception):
                embedder.stop()
        if box is not None:
            with contextlib.suppress(Exception):
                box.close()
        if job.running:                     # no result was given above: that cannot be left so
            failed("not started", "the run ended without a result")


def _learn(app, job: Job, plan, found: finder.Finder, embedder, throttle: Throttle) -> dict:
    """Give a run's finder its vectors, so that its search goes by meaning too (as ask.learn does for the command).

    The embedding model gets a server of its own for the run. A text that was read before comes from the kept index;
    a new one is read once, at the run's pace, and the page is told how far it is. Stop ends it between two batches.
    If the model cannot be started the search goes by words, and the page is told that. Returns what it took."""
    cooling = app.cfg["cooling"]
    meter = app.meter if getattr(app.meter, "available", False) else None

    def pause(worked: float) -> None:
        if plan.fast:
            return
        time.sleep(worked * cooling["rest"])
        held = 0.0
        while meter and throttle.too_hot(meter.latest()) and held < cooling["max_hold_seconds"] and not job.stop.is_set():
            time.sleep(2.0)
            held += 2.0

    said = [0]

    def progress(done: int, of: int) -> None:
        if job.stop.is_set():
            raise KeyboardInterrupt
        if done < of and done - said[0] >= of / 8:
            said[0] = done
            job.emit({"type": "phase", "text": f"Reading the text for the search: {done:,} of {of:,} passages"})

    job.emit({"type": "phase", "text": f"Reading the text for the search: {len(found.passages):,} passages"})
    try:
        embedder.start()
        return found.learn(embedder, config.app_dir() / "finder", pause, progress)
    except (ServerStartError, ServerError, OSError, ValueError) as e:
        found.meaning = found.embedder = None
        job.emit({"type": "notice", "message": f"The embedding model could not be used ({ask.clean(str(e))[:200]}); "
                                               "the search goes by words only."})
        return {"passages": len(found.passages), "failed": str(e)[:300]}


@contextlib.contextmanager
def _loaded(app, job: Job, plan, throttle_box: list):
    """The model for one run: its server is started before and stopped after, whatever happens in between."""
    cooling = app.cfg["cooling"]
    server = app.run_server(ask.server_config(app.cfg), bool(plan.adapter))
    server.abliterated = bool(plan.model)          # the config's second model file in place of the first
    throttle = Throttle(None)
    throttle_box.append(throttle)
    try:
        server.ensure()
        if not plan.fast:
            meter = app.meter if getattr(app.meter, "available", False) else None
            throttle = Throttle(server.pid, burst_s=cooling["burst_seconds"], rest_ratio=cooling["rest"], meter=meter,
                                max_temp=cooling["max_temp"], max_fan_rpm=cooling["max_fan_rpm"],
                                max_hold_s=cooling["max_hold_seconds"],
                                say=lambda text: job.emit({"type": "notice", "message": text[0].upper() + text[1:] + "."}))
            throttle_box[0] = throttle
            throttle.start()
        yield Watched(server.client, throttle, job, history=plan.layout)
    finally:
        throttle_box[0].close()
        server.stop()


# ---------------------------------------------------------------------- the box, as the window shows it

def given(limits: lockdown.Limits = lockdown.Limits()) -> list[str]:
    """What a box is given, in words."""
    return ["no folder of this Mac", "no network", "read-only system", "the nobody account", f"{limits.cpus:g} cores",
            f"{limits.memory_mb / 1024:g} GiB of memory", f"{limits.processes} processes",
            f"{limits.scratch_mb} MiB of scratch space, in memory"]


def last_check_path() -> Path:
    return config.app_dir() / "box-check.json"


def last_check() -> dict:
    """What the box's own test found when it last ran from the window ({} if it never did)."""
    kept = _read(last_check_path())
    return kept if kept and isinstance(kept.get("checks"), list) else {}


def box_state(ask_docker: bool = True) -> dict:
    """Whether the box can be used, what stands in the way if not, and what its last test found.

    This asks Docker, which answers in a tenth of a second when it runs and can take longer when it
    is waking up. Without `ask_docker` only what needs no asking is filled in."""
    out = {"known": True, "installed": True, "running": False, "built": False, "ready": False, "why": "", "docker": "",
           "image": lockdown.IMAGE, "given": given(), "shared": [], "home_reachable": None,
           "checks": [], "checked_at": None, "seconds": 0, "thorough": False}
    out.update({k: v for k, v in last_check().items() if k in ("checks", "checked_at", "seconds", "thorough")})
    if not ask_docker:
        return out
    try:
        lockdown.docker()
    except lockdown.DockerError as e:
        out.update(installed=False, why=str(e))
        return out
    try:
        out["running"] = lockdown.run(["info", "--format", "{{.ServerVersion}}"], timeout=15).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        out["running"] = False
    if not out["running"]:
        out["why"] = "Docker is not running."
        return out
    out["ready"], out["why"] = lockdown.ready()
    out["built"] = out["ready"] or "image is not built" not in out["why"]
    out["docker"] = lockdown.versions()
    out["shared"] = lockdown.folders_docker_can_reach() or []
    out["home_reachable"] = lockdown.home_is_reachable()
    return out


def box_check(on_check=None) -> dict:
    """The box's thorough test, as `bonsai --box-check` runs it. What it found is kept for the window to show later."""
    started = time.monotonic()
    lockdown.remove_strays()
    checks = selftest.run(thorough=True, on_check=on_check)
    found = {"checks": [asdict(c) for c in checks], "checked_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
             "seconds": round(time.monotonic() - started), "thorough": True}
    with contextlib.suppress(OSError):
        last_check_path().write_text(json.dumps(found, indent=1))
    return found
