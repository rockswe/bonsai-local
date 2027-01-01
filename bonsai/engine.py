"""The engine behind the command-line program for coding (`cli/`, the command `bonsai`).

That program is the terminal: the prompt, the keys, what a run looks like as it goes. It holds no
part of bonsai itself. It starts this module (`python3 -m bonsai.engine`) and the two talk over a
pipe, one JSON object on a line each way: a request down, events up.

Nothing about a run is different here. It is the run of the app's window (runs.py), which is the
run of `bonsai code`: the same loop, the box, the run's own model server, and the same checks
before a file is written. A run is saved where those save theirs and in their form, so one made
here is listed in the window and can be applied by `bonsai code --apply`. This module stands
where the window's server stands (web.App), and adds three things a session at a prompt needs:

  the model stays   Runs come one after another, so the model server is not stopped after each.
  loaded            It is stopped when nothing was asked of it for a while ([server]
                    sleep_idle_seconds), and when the session ends.
  earlier tasks     A task is a fresh run and knows nothing of the one before. A short note of
                    the session's last tasks is added after the task, so "now add a test for it"
                    can be understood. No model was trained or measured with that note.
  undo              A change that was written can be taken back: the same all-or-nothing write,
                    the other way round, and only if every file is still as the run left it.
  a command in      The owner's own command (the program, the tests) can be run in a box of its
  the box           own, on a copy of the folder, with a change that is not written yet laid over
                    it if wanted. So a change can be tried before it is accepted, and what it does
                    when run is done to the copy and not to this machine. No model is needed.

  what a message    A message is not always a task. Unless the request says what it is, the model
  is                sorts it first, in one word: a change, a question, or talk. A change is the run
                    of `bonsai code`; a question is the run of `bonsai ask` on the folder, which
                    changes nothing; talk ("hey") is answered by the model in a few sentences, and
                    nothing is run for it. Before this, "hey" was handed to the loop as a task, and
                    the model went looking for something to change. No model was trained for the
                    sorting, and how often a 9B model sorts rightly is not measured.
  what git ignores  In a folder that git keeps, a run is given the files git would take: those it
                    tracks and those it does not ignore. What a project's own .gitignore names
                    (build output, data, clones of other projects) is not sent to the box. The
                    other rules stay as they are: no hidden files, no dependency folders, no
                    links, no binary files, none over 1 MB. This holds for this program only:
                    `bonsai ask`, `bonsai code` and the window read a folder as before, and what
                    was measured with them was measured that way.

Requests ({"cmd": ...}): source, box, system, run, try, stop, apply, undo, runs, show, clear, quit.
Events ({"type": ...}): hello, source, box, started, the events of a run as runs.py names them
(phase, notice, turn, text, reply, sub, output, limit, clock, result), system, tried, applied, undone,
runs, run, cleared, model, refused (a request that was not carried out, and why), bye.
"""

from __future__ import annotations

import contextlib
import copy
import datetime
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.parse
from pathlib import Path

from . import __version__, ask, coding, config, rlm, runs, window
from .box import lockdown
from .box.box import BoxError, checked_changes, plain_path
from .client import Client, ServerError
from .energy import EnergyMeter
from .server import abliterated_file, adapter_file, base_url, recorded_pid

PROTOCOL = 1
EARLIER_KEPT = 3                 # how many of the session's earlier tasks the next one is told about
EARLIER_TASK_CHARS = 200
EARLIER_ANSWER_CHARS = 300
LISTED = 20                      # earlier runs listed at most
MODELS = ("plain", "adapter", "abliterated")
STATES = {None: "not written to the folder", "written": "written to the folder",
          "undone": "written to the folder, then taken back", "asked": "a question: nothing was changed"}
TRY_SECONDS = 120.0              # how long a command in the box gets, unless the request says
TRY_SECONDS_MOST = 1800.0
TRY_OUTPUT_KEPT = 200_000        # of what the command printed, its end
TRY_MARK = "bonsai-tried:"       # the line of the block's output that holds the result
# The block that runs the owner's command in the box. It is the box's to run, like any other block:
# a shell in the copy of the project, with no keyboard, and what it prints kept up to a size.
TRY_BLOCK = '''# bonsai: the owner's command, run in the box
import json as _json, os as _os, subprocess as _subprocess, time as _time
_started = _time.monotonic()
try:
    _done = _subprocess.run(["sh", "-c", {command!r}], stdout=_subprocess.PIPE, stderr=_subprocess.STDOUT, text=True,
                            errors="replace", timeout={seconds!r}, stdin=_subprocess.DEVNULL,
                            env={{**_os.environ, "PYTHONDONTWRITEBYTECODE": "1"}})
    _out, _code, _late = _done.stdout or "", _done.returncode, False
except _subprocess.TimeoutExpired as _e:
    _out = _e.stdout.decode("utf-8", "replace") if isinstance(_e.stdout, bytes) else (_e.stdout or "")
    _code, _late = None, True
print({mark!r} + _json.dumps({{"exit": _code, "timed_out": _late, "output": _out[-{kept}:], "cut": max(0, len(_out) - {kept}),
                              "seconds": round(_time.monotonic() - _started, 1)}}))
'''
KINDS = ("change", "question", "chat")
# What the model is told to sort a message. Written to be read cold, and to be answered in one word.
SORT_SYSTEM = (
    "You sort what a person types to a coding assistant that works in a folder of their project. "
    "Answer with one word and nothing else: CHANGE, QUESTION or CHAT.\n"
    "CHANGE: they want files changed. Something fixed, added, written, renamed, removed, refactored, or a command to do so.\n"
    "QUESTION: they ask about the project or its code and want an answer, with nothing changed.\n"
    "CHAT: a greeting, thanks, small talk, a remark about you, or something too unclear to act on.")
TALK_SYSTEM = (
    "You are bonsai, a coding assistant that runs on the person's own computer, at a prompt in a folder of their project. "
    "When asked, you change the project's files (on a copy in a locked-down box; they see the diff and decide), "
    "and you answer questions about the code. Right now the person is only talking, so nothing was read and nothing was run: "
    "you have not seen their files. Answer in one to three short sentences, in plain words. Do not write code. "
    "If they seem to want something done, tell them to say what to change or what to ask.")
TALK_TOKENS = 300                # the most a reply to talk may take
TALK_KEPT = 6                    # how many earlier messages of talk the next reply is given
EARLIER_HEAD = ("Earlier in this session, for reference only. These tasks are finished; do only the task above.")


class Refused(ValueError):
    """A request that is not carried out, and why."""

    def __init__(self, message: str, problems: list[str] | None = None):
        super().__init__(message)
        self.problems = problems or []


def _cut(text, limit: int) -> str:
    """A text on one line, cut to a length."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[:limit - 1].rstrip() + "…"


def session_note(earlier: list[dict]) -> str:
    """What a task is told about the tasks before it in the session ("" if there were none)."""
    if not earlier:
        return ""
    lines = ["", "", EARLIER_HEAD]
    for n, entry in enumerate(earlier[-EARLIER_KEPT:], 1):
        lines.append(f"{n}. Task: {_cut(entry['task'], EARLIER_TASK_CHARS)} "
                     f"Result: {_cut(entry['answer'] or 'no summary was given', EARLIER_ANSWER_CHARS)} "
                     f"({STATES[entry['state']]})")
    return "\n".join(lines)


# ---------------------------------------------------------------------- the model, kept between runs

STOP_PATIENCE = 2.5              # seconds a stop is given to take effect by itself, before the request in flight is cut


class _Nothing:
    """What a request that was cut short gives back: no lines, an empty object."""

    def __iter__(self):
        return iter(())

    def read(self) -> bytes:
        return b"{}"

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        pass


class Cuttable(Client):
    """The model server's client, whose request in flight can be cut short from another thread.

    A stop takes effect by itself where the model writes: the next piece of text ends the request. It
    does not while the model reads its prompt, which on a machine kept cool can take half a minute and
    more: nothing comes over the line meanwhile, not even the first line of the reply. So the line of
    a request is this client's own from the start, and cutting it ends the wait: the request returns
    with what had come (nothing, if nothing had), and whoever asked for it finds that it was told to stop."""

    live = None                    # the connection of the request in flight
    was_cut = False

    def _open(self, path: str, body: dict, timeout: float | None = None):
        if path != "/completion":
            return super()._open(path, body, timeout)
        where = urllib.parse.urlsplit(self.base_url)
        conn = http.client.HTTPConnection(where.hostname, where.port or 80, timeout=timeout or self.timeout)
        self.was_cut = False
        try:
            conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            self.live = conn                                 # from here on it can be cut, reply or no reply yet
            response = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            conn.close()
            if self.was_cut:
                return _Nothing()
            raise ServerError(f"cannot reach the model server at {self.base_url}: {e}") from e
        if response.status >= 400:
            detail = response.read().decode("utf-8", "replace")[:500]
            conn.close()
            raise ServerError(f"{path} failed with HTTP {response.status}: {detail}")
        self.live = (conn, response)
        return response

    def cut(self) -> bool:
        live, self.live = self.live, None
        conn, response = live if isinstance(live, tuple) else (live, None)
        self.was_cut = True
        for find in (lambda: conn.sock, lambda: response.fp.raw._sock):
            try:
                # shutting the line wakes the thread that waits on it; closing it would not
                find().shutdown(socket.SHUT_RDWR)
                return True
            except Exception:  # noqa: BLE001 - no request in flight, or one that is over
                continue
        self.was_cut = False
        return False


class Kept:
    """The model server of a session: started for its first run, left loaded for the next, and stopped
    when nothing was asked of it for `idle_seconds` (0 or less: never) and when the session ends."""

    def __init__(self, make, idle_seconds: float, on_unload=None):
        self.make = make                       # (cfg, adapter_on) -> a server, as runs.default_server
        self.idle_seconds = idle_seconds
        self.on_unload = on_unload
        self.real = None                       # the server that is loaded, if one is
        self.key = None                        # what it was loaded with
        self.busy = False                      # a run has it
        self._timer: threading.Timer | None = None
        self._lock = threading.RLock()

    def lease(self, cfg: dict, adapter_on: bool) -> "_Lease":
        """What runs.py takes for a run's own server. Stopping it leaves the model loaded."""
        return _Lease(self, cfg, adapter_on)

    def loaded(self) -> bool:
        return self.real is not None

    def _cancel(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def rest(self) -> None:
        """A run is over. The model stays for the next one, for a while."""
        with self._lock:
            self.busy = False
            self._cancel()
            if self.real is not None and self.idle_seconds > 0:
                self._timer = threading.Timer(self.idle_seconds, self._idle)
                self._timer.daemon = True
                self._timer.start()

    def _idle(self) -> None:
        with self._lock:
            if self.busy:
                return
            gone = self.unload()
        if gone and self.on_unload:
            self.on_unload()

    def unload(self) -> bool:
        """Stop the model server. True if there was one."""
        with self._lock:
            self._cancel()
            real, self.real, self.key = self.real, None, None
            if real is None:
                return False
            with contextlib.suppress(Exception):
                real.stop()
            return True


class _Lease:
    """Stands where a run's Server stands (see runs._loaded): the same server as the run before, if it
    was loaded with the same model, adapter and settings; otherwise that one is stopped and another started."""

    def __init__(self, kept: Kept, cfg: dict, adapter_on: bool):
        self.kept, self.cfg, self.adapter_on = kept, cfg, adapter_on
        self.abliterated = False               # runs.py sets this before the server is asked for

    def ensure(self, on_wait=None, timeout: float = 180.0) -> bool:
        kept = self.kept
        key = (bool(self.adapter_on), bool(self.abliterated),
               json.dumps([self.cfg["server"], self.cfg["model"]], sort_keys=True, default=str))
        with kept._lock:
            kept._cancel()
            kept.busy = True
            if kept.real is not None and kept.key != key:
                kept.unload()
            if kept.real is None:
                kept.real = kept.make(self.cfg, self.adapter_on)
                kept.real.abliterated = self.abliterated
                kept.key = key
                client = getattr(kept.real, "client", None)
                if isinstance(client, Client) and not isinstance(client, Cuttable):
                    kept.real.client = Cuttable(client.base_url, client.timeout)
            real = kept.real
        try:
            return real.ensure()
        except BaseException:
            kept.unload()
            raise

    @property
    def client(self):
        return self.kept.real.client

    def pid(self):
        real = self.kept.real
        return real.pid() if real is not None else None

    def stop(self) -> None:
        self.kept.rest()


def kept_by_git(folder: Path) -> set[str] | None:
    """The files under a folder that git would take, as paths from the folder: the ones it tracks and
    the ones it neither tracks nor ignores. None if the folder is not kept by git, or git cannot say."""
    git = shutil.which("git")
    if not git:
        return None
    try:
        # nothing of the folder's own configuration is run for this: no program that watches files, no cache of it
        listed = subprocess.run([git, "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false", "-C", str(folder),
                                 "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                                capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if listed.returncode != 0:
        return None
    return {name for name in listed.stdout.decode("utf-8", "surrogateescape").split("\0") if name}


def folder_files(path: Path) -> tuple[dict[str, str], int]:
    """ask.folder_files, with one rule more: in a folder that git keeps, what git ignores is left out.

    Everything else is as there, and in its order: a folder's own files by name, then its folders by
    name; no hidden files or folders, no dependency folders, no links, no binary files, none over 1 MB.
    A folder that holds nothing git would take is not gone into at all, so a large ignored folder
    (build output, data) costs nothing. Ignored files are not counted among those left out."""
    kept = kept_by_git(path)
    if not kept:
        # not kept by git; or a folder git ignores as a whole, which was pointed at all the same
        return _folder_files_of_ask(path)
    folders = {""}
    for name in kept:
        parts = name.split("/")
        folders.update("/".join(parts[:n]) for n in range(1, len(parts)))
    files, skipped, total = {}, 0, 0
    for folder, dirs, names in os.walk(path):
        here = Path(folder).relative_to(path).as_posix()
        here = "" if here == "." else here + "/"
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ask.SKIP_FOLDERS and here + d in folders
                         and not os.path.islink(os.path.join(folder, d)))
        for name in sorted(names):
            if here + name not in kept:
                continue
            full = Path(folder) / name
            if name.startswith(".") or full.is_symlink():
                skipped += 1
                continue
            text = ask.read_text(full)
            if text is None:
                skipped += 1
                continue
            files[here + name] = text
            total += len(text)
            if total > ask.MAX_TOTAL_CHARS:
                raise ask.Unreadable(f"{path} holds more than {ask.MAX_TOTAL_CHARS:,} characters of text, even without what "
                                     "git ignores; point at a smaller folder")
    if not files:
        raise ask.Unreadable(f"no text files found in {path}")
    return files, skipped


_folder_files_of_ask = ask.folder_files


def macmon_sample() -> dict | None:
    """One reading of `macmon` with what it knows of the chip, or None (not a Mac, or it is not installed).
    It takes about half a second: macmon measures over a moment."""
    macmon = shutil.which("macmon")
    if not macmon:
        return None
    try:
        done = subprocess.run([macmon, "pipe", "-s", "1", "-i", "100", "--soc-info"], capture_output=True, text=True,
                              timeout=10, stdin=subprocess.DEVNULL)
        sample = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 and done.stdout.strip() else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return sample if isinstance(sample, dict) else None


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def disk(path: str = "/") -> dict | None:
    """How full a disk is, and what kind of file system it holds."""
    try:
        use = shutil.disk_usage(path)
    except OSError:
        return None
    kind = None
    try:
        listed = subprocess.run(["mount"], capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL).stdout
        for line in listed.splitlines():
            if f" on {path} (" in line:                    # macOS: "/dev/disk3s1s1 on / (apfs, sealed, local, ...)"
                kind = line.split(" (", 1)[1].split(",")[0].strip(" )")
            elif f" on {path} type " in line:              # Linux: "/dev/sda1 on / type ext4 (rw,...)"
                kind = line.split(" type ", 1)[1].split()[0]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        pass
    return {"path": path, "used": use.used, "total": use.total, "kind": kind}


def system_shown(sample: dict | None) -> dict:
    """The machine as the prompt shows it: memory, disk, battery, processor, graphics, power and heat.

    From one reading of macmon where there is one; what it does not say is None, and the prompt
    leaves that out. Sizes are bytes, a share is 0 to 1, a frequency is the chip's highest in GHz."""
    sample = sample or {}
    soc = sample.get("soc") if isinstance(sample.get("soc"), dict) else {}
    memory = sample.get("memory") if isinstance(sample.get("memory"), dict) else {}
    temp = sample.get("temp") if isinstance(sample.get("temp"), dict) else {}
    total = _number(memory.get("ram_total"))
    if total is None:
        with contextlib.suppress(ValueError, OSError, AttributeError):
            total = float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    tiers = [t for t in (soc.get("cpu_tiers") or []) if isinstance(t, dict)]
    cores = sum(int(t.get("cores") or 0) for t in tiers) or os.cpu_count()
    speeds = [f for t in tiers for f in (t.get("freqs") or []) if isinstance(f, (int, float))]
    gpu_speeds = [f for f in (soc.get("gpu_freqs") or []) if isinstance(f, (int, float))]
    gpu_use = sample.get("gpu_usage")
    fans = [f.get("rpm") for f in (sample.get("fans") or []) if isinstance(f, dict) and _number(f.get("rpm")) is not None]
    out = {
        "type": "system",
        "memory": None if total is None else {"used": _number(memory.get("ram_usage")), "total": total,
                                              "swap_used": _number(memory.get("swap_usage"))},
        "disk": disk("/"),
        "battery": None if _number(sample.get("battery_percent")) is None else {
            "percent": sample["battery_percent"], "plugged": bool(sample.get("battery_plugged")),
            "charging": bool(sample.get("battery_charging"))},
        "cpu": {"name": soc.get("chip_name"), "cores": cores, "ghz": round(max(speeds) / 1000, 2) if speeds else None,
                "usage": _number(sample.get("cpu_usage_pct")), "temp": _number(temp.get("cpu_temp_avg"))},
        "gpu": None if not soc.get("gpu_cores") else {
            "name": soc.get("chip_name"), "cores": soc.get("gpu_cores"),
            "ghz": round(max(gpu_speeds) / 1000, 2) if gpu_speeds else None,
            "usage": _number(gpu_use[1]) if isinstance(gpu_use, list) and len(gpu_use) > 1 else None,
            "temp": _number(temp.get("gpu_temp_avg"))},
        "watts": _number(sample.get("sys_power")),
        "fans": fans,
        "measured": bool(sample),
    }
    return out


def sorted_as(client, message: str) -> str:
    """What a message is, as the model says it in one word: "change", "question" or "chat".

    An answer that is none of the three is taken as "chat": talk is answered and nothing is run, which
    is the mistake that costs least. Whoever meant a task can say so (the prompt's /code and /ask)."""
    prompt = client.apply_template([{"role": "system", "content": SORT_SYSTEM},
                                    {"role": "user", "content": _cut(message, 2000)}], thinking=False)
    reply = client.generate(prompt, 8, {"temperature": 0.0, "id_slot": 1})
    words = "".join(ch if ch.isalpha() else " " for ch in str(reply.get("text") or "")).upper().split()
    for word in words[:3]:
        if word.lower() in KINDS:
            return word.lower()
    return "chat"


def model_in_use_elsewhere(cfg: dict) -> bool:
    """True if a model server for runs is there that this session did not start.

    The process an earlier start recorded is looked for first. It is found whether or not it answers,
    and a server that is held still to cool down does not answer: taking that for "not there" would
    end with the other run's server being cleared away as one left behind."""
    return recorded_pid(ask.SERVER_NAME) is not None or Client(base_url(ask.server_config(cfg))).healthy()


# ---------------------------------------------------------------------- the session

class Engine:
    """One session of the command-line program. It is what runs.py calls `app`."""

    def __init__(self, out, *, make_server=None, make_box=None, box_ready=None, box_state=None, model_in_use=None,
                 read_machine=None):
        self._out, self._writing = out, threading.Lock()
        # A run reads its folder with ask.folder_files (runs.py, and here). In this process that is the
        # reading above, which follows git's ignore rules; it is put back when the session ends.
        ask.folder_files = folder_files
        self._model_in_use = model_in_use or model_in_use_elsewhere
        self._read_machine = read_machine or macmon_sample
        self.base_cfg = config.load()
        self.cfg = self.base_cfg                           # runs.py reads the limits of a run here
        self.job: runs.Job | None = None
        self.generating = threading.Lock()                 # runs.py asks whether a chat reply is being written: never, here
        self.model_server = types.SimpleNamespace(client=Client(base_url(self.base_cfg)), abliterated=False)
        self.meter = EnergyMeter()
        self._make_box, self._box_ready = make_box, box_ready
        self._box_state = box_state or runs.box_state
        self.kept = Kept(make_server or runs.default_server, float(self.base_cfg["server"]["sleep_idle_seconds"]),
                         on_unload=lambda: self.emit({"type": "model", "loaded": False, "why": "idle"}))
        self.run_server = self.kept.lease
        self.earlier: list[dict] = []                      # the session's tasks, oldest first (see session_note)
        self._forwarder: threading.Thread | None = None
        self._trying: dict | None = None                   # the command that is running in a box, if one is
        self._sorting: dict | None = None                  # a message is being sorted, or talk is being answered
        self.talk: list[dict] = []                         # the session's talk, for the next reply to it

    # what runs.py asks of the window's server

    def run_box(self):
        return (self._make_box or rlm.Box)()

    def box_ready(self) -> tuple[bool, str]:
        return (self._box_ready or lockdown.ready)()

    def unload(self) -> bool:
        return False                                       # the chat's model is not this program's to unload

    # the pipe

    def emit(self, event: dict) -> None:
        with self._writing:
            try:
                self._out.write(json.dumps(event) + "\n")
                self._out.flush()
            except (OSError, ValueError):
                pass                                       # the program at the other end is gone; its end of the pipe says so too

    def hello(self) -> None:
        cfg = self.base_cfg
        model = Path(str(cfg["model"]["path"])).expanduser()
        adapter, other = adapter_file(cfg), abliterated_file(cfg)
        self.emit({"type": "hello", "protocol": PROTOCOL, "version": __version__,
                   "home": window.tilde(config.app_dir()), "config": window.tilde(config.config_path()),
                   "model": {"name": model.name, "path": window.tilde(model), "present": model.exists()},
                   "adapter": {"available": adapter is not None, "name": os.path.basename(adapter) if adapter else None},
                   "abliterated": {"available": other is not None, "name": os.path.basename(other) if other else None},
                   "llama_server": shutil.which("llama-server") is not None,
                   "limits": {"turns": int(cfg["code"]["max_turns"]), "minutes": float(cfg["code"]["max_minutes"])},
                   "test_command": cfg["code"]["test_command"] or "pytest",
                   "idle_seconds": self.kept.idle_seconds})

    def handle(self, request: dict) -> bool:
        """Carry out one request. False when it was the last."""
        cmd = request.get("cmd")
        if cmd == "quit":
            return False
        action = {"source": self.source, "box": self.box, "system": self.system, "run": self.run, "try": self.try_, "stop": self.stop, "apply": self.apply,
                  "undo": self.undo, "runs": self.listed, "show": self.show, "clear": self.clear}.get(cmd)
        try:
            if action is None:
                raise Refused(f"not a request this engine knows: {cmd!r}")
            action(request)
        except (Refused, runs.Refused) as e:
            self.emit({"type": "refused", "cmd": cmd, "message": ask.clean(str(e)),
                       "problems": [ask.clean(str(p)) for p in getattr(e, "problems", [])]})
        except Exception as e:  # noqa: BLE001 - whatever went wrong, the program at the prompt is told
            self.emit({"type": "refused", "cmd": cmd, "message": ask.clean(f"{type(e).__name__}: {e}"), "problems": []})
        return True

    # ------------------------------------------------------------------ requests

    def source(self, request: dict) -> None:
        """What a folder holds, read as a run would read it."""
        try:
            found = runs.source(str(request.get("path") or ""), "code")
        except ask.Unreadable as e:
            raise Refused(str(e)) from e
        self.emit({"type": "source", **found})

    def box(self, request: dict) -> None:
        """Whether the box can be used. Docker is asked, which can take seconds, so the answer comes later."""
        def asked() -> None:
            try:
                state = self._box_state()
            except Exception as e:  # noqa: BLE001
                state = {"installed": False, "running": False, "built": False, "ready": False, "why": str(e)}
            checks = state.get("checks") or []
            self.emit({"type": "box", **{key: state.get(key) for key in ("installed", "running", "built", "ready", "docker", "image")},
                       "why": ask.clean(str(state.get("why") or "")), "checked_at": state.get("checked_at"),
                       "checks": len(checks), "failed": sum(1 for c in checks if not c.get("ok"))})
        threading.Thread(target=asked, daemon=True).start()

    def system(self, request: dict) -> None:
        """How the machine is right now. Measuring takes a moment, so the answer comes later."""
        def measured() -> None:
            try:
                self.emit(system_shown(self._read_machine()))
            except Exception:  # noqa: BLE001 - a reading nobody could make is a reading with nothing in it
                self.emit(system_shown(None))
        threading.Thread(target=measured, daemon=True).start()

    def run(self, request: dict) -> None:
        task = request.get("task")
        if not isinstance(task, str) or not task.strip():
            raise Refused("the task is missing")
        task = task.strip()
        model = request.get("model") or "plain"
        if model not in MODELS:
            raise Refused(f"the model is one of: {', '.join(MODELS)}")
        if self.job is not None and self.job.running:
            raise Refused("a run is going on already; there is room for one copy of the model")
        if self._trying is not None:
            raise Refused("a command is running in the box; stop it first")
        if self.model_server.client.healthy():
            raise Refused("bonsai's window is holding the model in memory, and there is not room for a second copy. "
                          "Shut it down first (in the window: click the model's state at the bottom left).")
        if not self.kept.loaded() and self._model_in_use(self.base_cfg):
            # A model server that this session did not start answers where a run's own would. Using it would
            # put two runs into one model's two slots, and it would be stopped under this run by whoever owns it.
            raise Refused("Another bonsai has the model loaded for a run: a second prompt, the window, or `bonsai ask`. "
                          "There is room for one copy of it in memory. Leave that one, or wait until it has unloaded the "
                          "model. If no other bonsai is open, a model server was left behind by one that crashed, and "
                          "this stops it: bin/bonsai --stop-server")
        kind = request.get("kind")
        if kind not in (None, "change", "question"):
            raise Refused("a message is a change or a question, or nothing is said and the model sorts it")
        if self._sorting is not None:
            raise Refused("a message is being answered already")
        cfg = copy.deepcopy(self.base_cfg)
        try:
            for section in ("code", "ask"):
                if request.get("turns") is not None:
                    cfg[section]["max_turns"] = max(1, min(200, int(request["turns"])))
                if request.get("minutes") is not None:
                    cfg[section]["max_minutes"] = max(0.1, min(600.0, float(request["minutes"])))
        except (TypeError, ValueError) as e:
            raise Refused(f"turns and minutes are numbers: {e}") from e
        self.cfg = cfg
        if getattr(self.meter, "available", False):
            self.meter.start()
        if kind is not None:
            self._begin(kind, task, model, request)
            return
        # Nobody said what the message is: the model sorts it first, and answers it itself if it is only talk.
        for name, there in (("adapter", adapter_file(cfg)), ("abliterated", abliterated_file(cfg))):
            if model == name and not there:
                raise Refused(f"no {'adapter' if name == 'adapter' else 'model'} file at "
                              f"{cfg['model'].get(name) or '(not set in the config)'}")
        # What can be known before the model is loaded is looked at before: the folder, and the box.
        target = Path(str(request.get("path") or "").strip() or ".").expanduser().absolute()
        if not target.is_dir():
            raise Refused(f"not found: {target}" if not target.exists() else f"not a folder: {target}")
        ok, why = self.box_ready()
        if not ok:
            raise Refused(why)                             # without the box there is no run to sort for
        self._sorting = {"stopped": False}
        threading.Thread(target=self._sort, args=(self._sorting, task, model, dict(request)), daemon=True).start()

    def _begin(self, kind: str, task: str, model: str, request: dict) -> None:
        """Start the run of a change or of a question. It goes on in threads of its own; its events follow."""
        note = session_note(self.earlier)
        job = runs.start(self, {"mode": "code" if kind == "change" else "ask", "path": str(request.get("path") or ""),
                                "question": task + note, "adapter": model == "adapter", "abliterated": model == "abliterated",
                                "pace": "fast" if request.get("pace") == "fast" else "cool",
                                "test": str(request.get("test") or "")})
        shown = job.shown
        self.emit({"type": "started", "kind": kind, "task": ask.clean(task), "of": shown["maxTurns"], "source": shown["source"],
                   "model": model, "pace": shown["pace"], "told_of": min(len(self.earlier), EARLIER_KEPT)})
        self._forwarder = threading.Thread(target=self._forward, args=(job, task, note), daemon=True)
        self._forwarder.start()

    def _sort(self, sorting: dict, task: str, model: str, request: dict) -> None:
        """Have the model say what a message is, then act on that: talk is answered here, in plain words and
        with nothing run; a question or a change becomes a run."""
        started = time.monotonic()
        kind = None
        try:
            self.emit({"type": "phase", "text": "Loading the model"})
            lease = self.kept.lease(ask.server_config(self.cfg), model == "adapter")
            lease.abliterated = model == "abliterated"
            try:
                lease.ensure()
                talked = False
                if not sorting["stopped"]:
                    self.emit({"type": "phase", "text": "Reading what you said"})
                    kind = sorted_as(lease.client, task)
                if kind is not None and not sorting["stopped"]:
                    self.emit({"type": "taken", "as": kind})
                    if kind == "chat":
                        self._talk(sorting, lease.client, task, started)
                        talked = True                      # it said how it ended itself, stopped or not
            finally:
                lease.stop()                               # the model stays loaded for what comes next
            if talked:
                pass
            elif sorting["stopped"]:
                # Whatever it was stopped in, the prompt is told: it waits for an end, and must get one.
                self.emit({"type": "said", "text": "", "stopped": True, "seconds": round(time.monotonic() - started, 1)})
            else:
                self._begin(kind, task, model, request)
        except (Refused, runs.Refused) as e:
            self.emit({"type": "refused", "cmd": "run", "message": ask.clean(str(e)),
                       "problems": [ask.clean(str(p)) for p in getattr(e, "problems", [])]})
        except Exception as e:  # noqa: BLE001 - a model that does not start or answer, most likely
            self.emit({"type": "refused", "cmd": "run", "message": ask.clean(str(e) or type(e).__name__), "problems": []})
        finally:
            self._sorting = None

    def _talk(self, sorting: dict, client, message: str, started: float) -> None:
        """The model's own answer to talk: a few sentences, written as they come. Nothing is run, nothing is read."""
        source = ""
        with contextlib.suppress(Exception):
            name = Path(str(self.job.shown["source"]["path"])).name if self.job else ""
            source = f" The folder is called {name}." if name else ""
        messages = [{"role": "system", "content": TALK_SYSTEM + source}, *self.talk[-TALK_KEPT:], {"role": "user", "content": message}]

        def piece(text: str) -> None:
            if sorting["stopped"]:
                raise KeyboardInterrupt                    # the client takes this as "stop now"
            self.emit({"type": "text", "piece": ask.clean(text)})

        prompt = client.apply_template(messages, thinking=False)
        reply = client.generate(prompt, TALK_TOKENS, {**self.base_cfg["sampling"], "id_slot": 1}, on_text=piece)
        said = rlm.strip_leaked_reasoning(str(reply.get("text") or "")).strip()
        if said:
            self.talk += [{"role": "user", "content": message}, {"role": "assistant", "content": said}]
        self.emit({"type": "said", "text": ask.clean(said), "stopped": reply.get("stop") == "interrupted" or sorting["stopped"],
                   "seconds": round(time.monotonic() - started, 1), "tokens": reply.get("reply_tokens") or 0})

    def _forward(self, job: runs.Job, task: str, note: str) -> None:
        """Pass a run's events on as they come. The last one, the result, is told with what a prompt shows of it."""
        at = 0
        while True:
            for event in job.read(at, wait=5.0):
                at = event["n"] + 1
                if event["type"] != "result":
                    self.emit(event)
                    continue
                try:
                    if job.stop.is_set() and event["result"].get("stop") not in ("answered", "interrupted"):
                        # The owner stopped it. A request that was cut short for that looks like a model that
                        # failed (an empty reply): it is said as what it was.
                        event["result"]["stop"], event["result"]["error"] = "interrupted", None
                        event["stopped_by_owner"] = True
                    self.emit(self._finished(event, task, note))
                except Exception as e:  # noqa: BLE001 - a result is always told, whatever its saved file is like
                    self.emit({"type": "result", "result": event["result"], "run": None, "files": [], "tests_touched": [],
                               "changes_read": True, "note": ask.clean(f"{type(e).__name__}: {e}")})
                return
            if not job.running and at >= len(job.events):
                return

    def _finished(self, event: dict, task: str, note: str) -> dict:
        run = event.get("run")
        out = {"type": "result", "result": event["result"], "run": None, "files": [], "tests_touched": [], "changes_read": True}
        if not run:
            return out
        _, path = runs.saved_path(run["id"])
        record = json.loads(path.read_text())
        asked = run["id"].startswith("ask-")
        if note:
            # The saved run names the task as it was typed; what the model was told besides is kept beside it.
            record["question" if asked else "task"], record["session_note"] = task, note
        if event.get("stopped_by_owner"):
            record["stop"], record["error"] = "interrupted", None
        if note or event.get("stopped_by_owner"):
            path.write_text(json.dumps(record, indent=1))
        out.update(self._described(run, record))
        out["run"]["question"] = ask.clean(task)
        result = event["result"]
        if result.get("answer") is not None or result.get("diff"):
            self.earlier.append({"id": run["id"], "task": task, "answer": result.get("answer"), "state": "asked" if asked else None})
        out["kind"] = "question" if asked else "change"
        return out

    @staticmethod
    def _described(run: dict, record: dict) -> dict:
        """A saved run as the prompt shows it: where it is kept, and its files with their line counts."""
        changes = record.get("changes") or {}
        kinds = {path: kind for kind in ("changed", "added", "deleted") for path in (changes.get(kind) or [])}
        return {"run": {key: run.get(key) for key in ("id", "saved", "patch", "question", "testCommand", "model", "adapter",
                                                      "pace", "created_at")} | {"folder": window.tilde(record.get("folder") or "")},
                "files": [[kinds.get(path, "changed"), ask.clean(path), added, removed]
                          for path, added, removed in coding.by_file(str(record.get("diff") or ""))],
                "tests_touched": sorted(ask.clean(path) for path in kinds if "test" in path.lower()),
                "changes_read": bool(record.get("changes_read", True))}

    def stop(self, request: dict) -> None:
        if self.job is not None and self.job.running:
            self.job.stop.set()
        if self._sorting is not None:
            self._sorting["stopped"] = True
        if (self.job is not None and self.job.running) or self._sorting is not None:
            timer = threading.Timer(STOP_PATIENCE, self._cut)     # if the stop has not taken effect by itself by then
            timer.daemon = True
            timer.start()
        trying = self._trying
        if trying is not None:
            trying["stopped"] = True
            box = trying.get("box")
            if box is not None:
                with contextlib.suppress(Exception):
                    box.close()                            # the command ends with its box

    def _cut(self) -> None:
        """A stop was asked for a moment ago and something still goes on: cut the request the model is
        answering, so that a model which is reading its prompt does not keep the stop waiting."""
        stopping = (self.job is not None and self.job.running and self.job.stop.is_set()) or \
                   (self._sorting is not None and self._sorting["stopped"])
        client = getattr(self.kept.real, "client", None)
        if stopping and hasattr(client, "cut"):
            client.cut()

    # ------------------------------------------------------------------ the owner's command, in the box

    def copy_for(self, path: str, run_id: str | None) -> tuple[dict[str, str], int, bool]:
        """(the files a box is given for a command, how many of the folder's files are left out, whether a
        run's change is laid over them).

        The files are the folder's as a run would read them. With `run_id`, the change of that saved
        run is laid over them if it is not written yet, and only if it could be written now: every
        file it touches must still be as the run found it. A change that is written is in the folder."""
        folder = Path(str(path or "")).expanduser()
        if not folder.is_dir():
            raise Refused(f"not a folder: {window.tilde(folder)}")
        folder = folder.resolve()
        try:
            files, skipped = ask.folder_files(folder)
        except ask.Unreadable as e:
            raise Refused(str(e)) from e
        plain = {p: t for p, t in files.items() if plain_path(p)}
        skipped, files = skipped + len(files) - len(plain), plain
        if not run_id:
            return files, skipped, False
        mode, saved = runs.saved_path(run_id)
        try:
            record = json.loads(saved.read_text()) if mode == "code" else None
            target, originals = Path(record["folder"]), record["originals"]
            changes, _ = coding.known(checked_changes(record["changes"]), originals)     # a file on disk is a stranger's text too
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise Refused("there is no such run") from e
        if target.resolve() != folder:
            raise Refused(f"that run was made for another folder: {window.tilde(target)}")
        if record.get("applied"):
            return files, skipped, False
        problems = coding.check(folder, originals, changes)
        if problems:
            raise Refused("the folder is no longer as that run found it, so its change cannot be laid over it", problems)
        files = {**files, **changes["changed"], **changes["added"]}
        for gone in changes["deleted"]:
            files.pop(gone, None)
        return files, skipped, True

    def try_(self, request: dict) -> None:
        """Run the owner's command in a box of its own, on a copy of the folder. The result comes as `tried`."""
        command = request.get("command")
        if not isinstance(command, str) or not command.strip() or len(command) > 4000:
            raise Refused("the command is missing")
        if (self.job is not None and self.job.running) or self._sorting is not None:
            raise Refused("a run is going on; a command can be run in the box when it has ended")
        if self._trying is not None:
            raise Refused("a command is running in the box already")
        try:
            seconds = max(1.0, min(TRY_SECONDS_MOST, float(request.get("seconds") or TRY_SECONDS)))
        except (TypeError, ValueError) as e:
            raise Refused(f"seconds is a number: {e}") from e
        run_id = str(request.get("id") or "") or None
        files, skipped, with_change = self.copy_for(str(request.get("path") or ""), run_id)
        if not files:
            raise Refused("there are no text files to put in the box")
        ok, why = self.box_ready()
        if not ok:
            raise Refused(why)
        trying = {"box": None, "stopped": False}
        self._trying = trying
        threading.Thread(target=self._try, args=(trying, command.strip(), seconds, files, skipped, run_id if with_change else None),
                         daemon=True).start()

    def _try(self, trying: dict, command: str, seconds: float, files: dict, skipped: int, run_id: str | None) -> None:
        started = time.monotonic()
        done = threading.Event()

        def clock() -> None:
            while not done.wait(1.0):
                self.emit({"type": "clock", "seconds": round(time.monotonic() - started, 1), "rested": 0})

        out = {"type": "tried", "command": ask.clean(command), "exit": None, "timed_out": False, "stopped": False, "output": "",
               "cut": 0, "seconds": 0, "limit": seconds, "files": len(files), "left_out": skipped, "with_change": run_id, "error": None}
        threading.Thread(target=clock, daemon=True).start()
        box = None
        try:
            self.emit({"type": "phase", "text": "Testing the box before anything runs in it"})
            box = self.run_box()
            box.exec_timeout_s, box.watchdog_s = seconds + 30, seconds + 90     # the command's own limit comes first
            trying["box"] = box
            box.start()
            if trying["stopped"]:
                raise BoxError("stopped")
            box.load_files(files)
            self.emit({"type": "phase", "text": "Running it in the box"})
            got = box.execute(TRY_BLOCK.format(command=command, seconds=seconds, mark=TRY_MARK, kept=TRY_OUTPUT_KEPT))
            line = next((x for x in reversed(got.stdout.splitlines()) if x.startswith(TRY_MARK)), None)
            if line is None:
                raise BoxError("the box did not say how the command ended"
                               + (f": {got.stderr.strip()[-300:]}" if got.stderr.strip() else ""))
            said = json.loads(line[len(TRY_MARK):])
            out.update(exit=said.get("exit"), timed_out=bool(said.get("timed_out")), output=ask.clean(str(said.get("output") or "")),
                       cut=int(said.get("cut") or 0))
        except Exception as e:  # noqa: BLE001 - whatever went wrong, the prompt is told, and the box is closed
            if trying["stopped"]:
                out["stopped"] = True
            else:
                out["error"] = ask.clean(str(e) or type(e).__name__)
        finally:
            done.set()
            if box is not None:
                with contextlib.suppress(Exception):
                    box.close()
            out["seconds"] = round(time.monotonic() - started, 1)
            self._trying = None
            self.emit(out)

    def _entry(self, run_id: str) -> dict | None:
        return next((e for e in self.earlier if e["id"] == run_id), None)

    def apply(self, request: dict) -> None:
        run_id = str(request.get("id") or "")
        done = runs.apply(run_id)
        entry = self._entry(run_id)
        if entry:
            entry["state"] = "written"
        self.emit({"type": "applied", "id": run_id, "done": [ask.clean(line) for line in done]})

    def undo(self, request: dict) -> None:
        run_id = str(request.get("id") or "")
        done = undo(run_id)
        entry = self._entry(run_id)
        if entry:
            entry["state"] = "undone"
        self.emit({"type": "undone", "id": run_id, "done": [ask.clean(line) for line in done]})

    def listed(self, request: dict) -> None:
        """The newest saved runs of the coding agent, newest first; with `path`, those of that folder."""
        wanted = request.get("path")
        folder = Path(str(wanted)).expanduser().resolve() if wanted else None
        out = []
        for run in runs.listed("code"):
            if folder is not None:
                try:
                    if Path(str(run["source"]["path"])).expanduser().resolve() != folder:
                        continue
                except OSError:
                    continue
            result = run["result"]
            added, removed = coding.counted(result.get("diff") or "")
            out.append({"id": run["id"], "created_at": run["created_at"], "question": _cut(run["question"], 300),
                        "path": run["source"]["path"], "stop": result["stop"], "answer": _cut(result.get("answer"), 300),
                        "files": len(coding.by_file(result.get("diff") or "")), "added": added, "removed": removed,
                        "applied": bool(result.get("applied")), "tests": result.get("tests"), "model": run.get("model"),
                        "adapter": run.get("adapter")})
            if len(out) >= LISTED:
                break
        self.emit({"type": "runs", "runs": out})

    def show(self, request: dict) -> None:
        run_id = str(request.get("id") or "")
        run = runs.one(run_id)
        _, path = runs.saved_path(run_id)
        self.emit({"type": "run", "result": run["result"], **self._described(run, json.loads(path.read_text()))})

    def clear(self, request: dict) -> None:
        self.earlier.clear()
        self.talk.clear()
        self.emit({"type": "cleared"})

    def close(self) -> None:
        """End the session: a run that is going on is stopped, and the model is unloaded."""
        job = self.job
        if job is not None and job.running:
            job.stop.set()
            deadline = time.monotonic() + 20
            while job.running and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.3)                                # its box is closed right after its result
        if self._trying is not None:
            self.stop({})
            deadline = time.monotonic() + 15
            while self._trying is not None and time.monotonic() < deadline:
                time.sleep(0.05)
        self.kept.unload()
        with contextlib.suppress(Exception):
            self.meter.stop()
        ask.folder_files = _folder_files_of_ask


# ---------------------------------------------------------------------- taking a written change back

def undo(run_id: str) -> list[str]:
    """Take back the changes of a run that were written to its folder: all of them or none.

    It is coding.apply the other way round, so the same holds: every file the run wrote must still be
    exactly as it wrote it, the name of every file it deleted must be free, no part of a path may be
    a link. A file that comes back is an ordinary file; if it could be executed before, it cannot now."""
    mode, path = runs.saved_path(run_id)
    try:
        record = json.loads(path.read_text()) if mode == "code" else None
    except (OSError, ValueError):
        record = None
    if not isinstance(record, dict):
        raise Refused("there is no such run")
    if not record.get("applied"):
        raise Refused("that run's changes are not in the folder, so there is nothing to take back")
    try:
        target, originals = Path(record["folder"]), record["originals"]
        changes, _ = coding.known(checked_changes(record["changes"]), originals)      # a file on disk is a stranger's text too
    except (KeyError, TypeError, ValueError) as e:
        raise Refused(f"{window.tilde(path)} is not a saved run of the coding agent: {e}") from e
    if not target.is_dir():
        raise Refused(f"the folder the change was made for is gone: {window.tilde(target)}")
    back = {"changed": {p: originals[p] for p in changes["changed"]},
            "added": {p: originals[p] for p in changes["deleted"]},
            "deleted": list(changes["added"])}
    written = {**changes["changed"], **changes["added"]}                              # what each file must still hold
    problems = coding.check(target, written, back)
    if problems:
        raise Refused("nothing was taken back: it is all of the changes or none", problems)
    try:
        done = coding.apply(target, written, back)
    except (coding.Refused, OSError) as e:
        raise Refused(str(e)) from e
    # as the words of a write the other way round: a file the run changed is "restored", one it added is "removed"
    said = {"changed": "restored", "added": "restored", "deleted": "removed"}
    done = [f"{said.get(line.split(' ', 1)[0], line.split(' ', 1)[0])} {line.split(' ', 1)[1]}" for line in done]
    record["applied"] = None
    record["undone"], record["undone_at"] = done, datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    path.write_text(json.dumps(record, indent=1))
    return done


# ---------------------------------------------------------------------- the command

def serve(**stand_ins) -> int:
    """Talk over the pipe until the other end says quit or goes away. `stand_ins` are for tests (see Engine)."""
    # The pipe carries events and nothing else. Whatever else this program or one it starts prints
    # goes where errors go, which the program at the other end keeps for when something breaks.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    signal.signal(signal.SIGINT, signal.SIG_IGN)           # stopping is asked for over the pipe, where it can be done in order

    def leave(*_):
        raise SystemExit(0)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, leave)
    try:
        engine = Engine(out, **stand_ins)
    except Exception as e:  # noqa: BLE001 - a config file that cannot be read, most likely
        out.write(json.dumps({"type": "fatal", "message": ask.clean(f"{type(e).__name__}: {e}")}) + "\n")
        out.flush()
        return 1
    try:
        engine.hello()
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                break                                      # the other end went away
            if not line.strip():
                continue
            try:
                request = json.loads(line)
            except ValueError:
                request = None
            if not isinstance(request, dict):
                engine.emit({"type": "refused", "cmd": None, "message": "a request is one JSON object on a line", "problems": []})
                continue
            if not engine.handle(request):
                break
    finally:
        engine.close()
        engine.emit({"type": "bye"})
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        print("python3 -m bonsai.engine takes no arguments. It is started by the command-line program in cli/,\n"
              "and speaks JSON lines on its standard input and output (see the top of bonsai/engine.py).", file=sys.stderr)
        return 2
    return serve()


if __name__ == "__main__":
    sys.exit(main())
