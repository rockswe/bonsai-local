"""The app's side of the box: starts it, sends it code, relays its sub-calls, and stops it.

Everything that comes back from the box is treated as text from a stranger. A line is either a
reply to the request in flight, a request for a sub-call, a call to one of the tools this run was
given by name, or noise that is dropped. Nothing the box sends can make the app open a file, run a
program or reach the network: a tool is a function the app chose for the run, and a name that is
not on the run's list is refused.

A run can give the box a project: a copy of some files, which the code in the box may change.
`changes` asks which files differ afterwards. The answer is text from a stranger too. It is
checked here (plain relative paths, text of a bounded size) and handed on as data. Nothing in
this file writes it anywhere.
"""

from __future__ import annotations

import json
import queue
import secrets
import subprocess
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import lockdown, selftest
from .lockdown import Limits

WORKER_SOURCE = Path(__file__).with_name("worker.py")


class BoxError(RuntimeError):
    """A request to the box failed. The text is what the harness shows the model as `Worker error: ...`."""


@dataclass
class ExecResult:
    stdout: str = ""
    stderr: str = ""
    final_answer: str | None = None
    locals_keys: list[str] = field(default_factory=list)
    seconds: float = 0.0


FILE_MAX_CHARS = 1_000_000        # the longest text of one file that is accepted back from the box
CHANGES_MAX_FILES = 2_000         # the most files one run's changes may name; what comes after is left out
REFUSED_KEPT = 200                # how many left-out names are kept to show; the rest is counted


def plain_path(path: Any) -> bool:
    """True for a relative path with no step out of its folder, no hidden part and nothing odd in it.

    A part that begins with a dot is refused whole: `..` and `.`, and also `.git`, `.env` and the like,
    which a project in the box never holds and which must never be written from what a box says.
    Refused too: a backslash or a colon anywhere (on Windows they are a separator and a drive), and
    every character that is not shown or cannot be written (control and format characters, among them
    the invisible ones that some file systems drop from a name, so that it becomes another name)."""
    if not isinstance(path, str) or not path or len(path) > 1024 or path.startswith(("/", "~")):
        return False
    for ch in path:
        if ch in "\\:" or unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp"):
            return False
    return all(part and not part.startswith(".") for part in path.split("/"))


def writable_text(text: Any) -> bool:
    """True for a text of a size that is accepted and that can be written as UTF-8 (half a character pair cannot)."""
    if not isinstance(text, str) or len(text) > FILE_MAX_CHARS:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def checked_changes(reply: dict) -> dict:
    """What the box says it changed, with everything left out that is not a plain path and a text.

    {"changed": {path: text}, "added": {path: text}, "deleted": [path], "skipped": [[path, why]],
    "refused": [what was left out here]}. A path is in one of the first three at most, and the three
    hold CHANGES_MAX_FILES paths at most. "refused" is for showing: the first names, then a count."""
    out: dict = {"changed": {}, "added": {}, "deleted": [], "skipped": [], "refused": []}
    seen: set[str] = set()
    more = 0

    def refuse(what: Any) -> None:
        nonlocal more
        if len(out["refused"]) < REFUSED_KEPT:
            out["refused"].append(str(what)[:200])
        else:
            more += 1

    for key in ("changed", "added"):
        entries = reply.get(key)
        for path, text in (entries.items() if isinstance(entries, dict) else []):
            if plain_path(path) and path not in seen and writable_text(text) and len(seen) < CHANGES_MAX_FILES:
                out[key][path] = text
                seen.add(path)
            else:
                refuse(path)
    gone = reply.get("deleted")
    for path in (gone if isinstance(gone, list) else []):
        if plain_path(path) and path not in seen and len(seen) < CHANGES_MAX_FILES:
            out["deleted"].append(path)
            seen.add(path)
        else:
            refuse(path)
    skipped = reply.get("skipped")
    for item in (skipped if isinstance(skipped, list) else [])[:REFUSED_KEPT]:
        if isinstance(item, list) and len(item) == 2:
            out["skipped"].append([str(item[0])[:200], str(item[1])[:200]])
    if more:
        out["refused"].append(f"... and {more:,} more")
    return out


# What the app does with a sub-call request: prompts in, one of
#   {"response": str} / {"responses": [str, ...]} / {"error": str, "too_large": bool} out.
OnLLM = Callable[[list[str], bool], dict]
# What the app does with a call to a tool: (name, positional values, named values) in, a plain value out.
OnTool = Callable[[str, list, dict], Any]


class Box:
    STREAM_LIMIT = 16 * 1024 * 1024       # longest reply line accepted, as in the harness
    NOISE_LIMIT = 64 * 1024 * 1024        # non-protocol bytes tolerated during one request before the box is stopped

    def __init__(self, on_llm: OnLLM | None = None, *, exec_timeout_s: float = 180.0, watchdog_s: float = 360.0,
                 limits: Limits = Limits(), startup_timeout_s: float = 60.0, check_first: bool = True,
                 on_tool: OnTool | None = None):
        self.on_llm = on_llm
        self.on_tool = on_tool
        self.tools: tuple[str, ...] = ()          # the names this run's code may call; set by set_tools
        self.exec_timeout_s = exec_timeout_s      # the worker's own limit on a block's running time
        self.watchdog_s = watchdog_s              # after this long without an answer the box is killed
        self.limits = limits
        self.startup_timeout_s = startup_timeout_s
        self.check_first = check_first
        self.name = "bonsai-box-" + secrets.token_hex(4)
        self.info: dict = {}
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue(maxsize=64)
        self._stderr_tail: list[str] = []
        self._requests = 0
        self._closing = False
        self.dead = False

    def __enter__(self) -> "Box":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ life cycle

    def start(self) -> dict:
        """Start the box. With check_first, the guardrail self-test must pass before any code is sent."""
        self._check()
        self._proc = self._spawn()
        threading.Thread(target=self._read_stdout, args=(self._proc,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self._proc,), daemon=True).start()
        deadline = time.monotonic() + self.startup_timeout_s
        while True:
            kind, data = self._next(deadline, "start", self.startup_timeout_s)
            msg = self._parse(kind, data)
            if msg is not None and msg.get("id") == "_init":
                if not msg.get("ok"):
                    self.close()
                    raise BoxError(f"worker error: {msg.get('error')}")
                self.info = msg
                return msg

    def _check(self) -> None:
        """Refuse to start unless the box can be trusted: Docker is there, and the guardrails hold."""
        if self.check_first:
            selftest.ensure(self.limits)
        else:
            ok, why = lockdown.ready()
            if not ok:
                raise lockdown.DockerError(why)

    def _spawn(self) -> subprocess.Popen:
        return subprocess.Popen(self._command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def _settings(self) -> dict:
        """What the session inside is told: where its scratch folder is, and its own limits."""
        return {"exec_timeout_s": self.exec_timeout_s, "scratch": lockdown.SCRATCH,
                # a MemoryError in the block should come before the container's ceiling, even with scratch full
                "memory_mb": max(256, int((self.limits.memory_mb - self.limits.scratch_mb) * 0.9)),
                # if the app is killed mid-block nobody is left to stop the box; this ends it anyway
                "cpu_seconds": self.limits.cpu_seconds}

    def _command(self) -> list[str]:
        """The full `docker run` line. The flags are checked once more before anything is started."""
        flags = lockdown.run_args(self.name, self.limits, env={"BONSAI_BOX": json.dumps(self._settings())})
        lockdown.verify_flags(flags[2:])
        worker_file = f"/tmp/rlm_worker_{secrets.token_hex(4)}.py"     # the name errors are reported under
        return flags + lockdown.python_command(WORKER_SOURCE.read_text(), worker_file)

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        self.dead = True
        try:
            if proc.poll() is None:
                proc.stdin.write(b'{"id": "_shutdown", "type": "shutdown"}\n')
                proc.stdin.flush()
                proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
        self._kill(proc)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                stream.close()
            except OSError:
                pass

    def _kill(self, proc: subprocess.Popen) -> None:
        """Stop and remove the container itself; ending the `docker run` client alone could leave it running."""
        self._closing = True
        self._remove(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def _remove(self, proc: subprocess.Popen) -> None:  # noqa: ARG002 - the container is found by name
        try:
            lockdown.run(["rm", "-f", self.name], timeout=30)       # harmless if it is already gone
        except (subprocess.TimeoutExpired, lockdown.DockerError):
            pass

    # ------------------------------------------------------------------ requests

    def load_context(self, payload: str | list[str]) -> None:
        self._request({"type": "load_context", "payload": payload, "index": None})

    def load_files(self, files: dict[str, str], test_command: list[str] | None = None) -> dict:
        """Give the session a project: a copy of these files in its scratch folder, and functions to read
        them, change them and run the tests. Paths are relative, with forward slashes."""
        bad = [path for path, text in files.items() if not plain_path(path) or not isinstance(text, str)]
        if bad or not files:
            raise BoxError(f"not a file to put in the box: {bad[0]!r}" if bad else "no files to put in the box")
        r = self._request({"type": "load_files", "files": files, "test_command": test_command})
        return {"count": r.get("count"), "test_command": r.get("test_command")}

    def changes(self) -> dict:
        """Which of the project's files the code in the box changed, added or deleted, checked (see checked_changes)."""
        return checked_changes(self._request({"type": "changes"}))

    def set_tools(self, names: list[str]) -> None:
        """Give the session functions with these names. A call to one comes back to `on_tool`."""
        names = [str(n) for n in names]
        self._request({"type": "tools", "names": names})
        self.tools = tuple(names)

    def execute(self, code: str) -> ExecResult:
        started = time.monotonic()
        r = self._request({"type": "exec", "code": code})
        keys = r.get("locals_keys")
        final = r.get("final_answer")
        return ExecResult(stdout=str(r.get("stdout") or ""), stderr=str(r.get("stderr") or ""),
                          final_answer=None if final is None else str(final),
                          locals_keys=[str(k) for k in keys] if isinstance(keys, list) else [],
                          seconds=time.monotonic() - started)

    def _request(self, payload: dict) -> dict:
        if self._proc is None or self.dead:
            raise BoxError("worker not started")
        self._requests += 1
        number = self._requests
        rid = f"r{number}"
        self._send({"id": rid, **payload})
        deadline = time.monotonic() + self.watchdog_s
        noise = 0
        while True:
            kind, data = self._next(deadline, payload["type"])
            if kind == "line":
                noise += len(data)
            msg = self._parse(kind, data)
            if msg is None:
                if noise > self.NOISE_LIMIT:
                    self._stop_dead()
                    raise BoxError("the box wrote too much outside its replies and was stopped")
                continue
            if msg.get("type") in ("llm", "tool") and payload["type"] == "exec":
                waited = time.monotonic()
                self._send(self._answer_llm(msg) if msg["type"] == "llm" else self._answer_tool(msg))
                deadline += time.monotonic() - waited        # the model's time is not the code's time
                continue
            got = msg.get("id")
            if got == rid:
                if not msg.get("ok"):
                    raise BoxError(f"worker error: {msg.get('error')}")
                return msg
            if isinstance(got, str) and got[:1] == "r" and got[1:].isdigit() and int(got[1:]) < number:
                continue                                     # a late reply to an earlier request
            raise BoxError(f"id mismatch: expected {rid!r}, got {got!r}")

    def _answer_llm(self, msg: dict) -> dict:
        rid = msg.get("id")
        batched = "prompts" in msg
        raw = msg.get("prompts") if batched else [msg.get("prompt")]
        if not isinstance(raw, list) or (not batched and raw[0] is None):
            return {"id": rid, "error": "missing 'prompts' list" if batched else "missing 'prompt'"}
        prompts = [p if isinstance(p, str) else str(p) for p in raw]
        if self.on_llm is None:
            return {"id": rid, "error": "sub-calls are not available"}
        try:
            reply = self.on_llm(prompts, batched)
        except Exception as e:  # noqa: BLE001 - whatever went wrong, the block gets an answer
            reply = {"error": str(e)}
        return {**reply, "id": rid}

    def _answer_tool(self, msg: dict) -> dict:
        """Run one of this run's tools for the box. The box picks only the name and the values."""
        rid = msg.get("id")
        name, args, kwargs = msg.get("name"), msg.get("args"), msg.get("kwargs")
        if not isinstance(name, str) or name not in self.tools or self.on_tool is None:
            return {"id": rid, "error": "no such tool"}
        if not isinstance(args, list) or not isinstance(kwargs, dict) or not all(isinstance(k, str) for k in kwargs):
            return {"id": rid, "error": "malformed call"}
        try:
            result = self.on_tool(name, args, kwargs)
            json.dumps(result)                    # only plain data goes back into the box
        except Exception as e:  # noqa: BLE001 - whatever went wrong, the block gets an answer
            return {"id": rid, "error": f"{type(e).__name__}: {e}"}
        return {"id": rid, "result": result}

    # ------------------------------------------------------------------ the pipe

    def _send(self, obj: dict) -> None:
        try:
            self._proc.stdin.write((json.dumps(obj) + "\n").encode())
            self._proc.stdin.flush()
        except (OSError, ValueError, AttributeError) as e:
            self._stop_dead()
            raise BoxError(f"worker closed stdin; stderr={self._stderr_text()!r}") from e

    def _next(self, deadline: float, what: str, limit_s: float | None = None) -> tuple[str, bytes | int]:
        try:
            item = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            self._stop_dead()
            limit_s = self.watchdog_s if limit_s is None else limit_s
            raise BoxError(f"Request {what} exceeded parent watchdog ({limit_s:g}s); worker SIGKILLed.") from None
        if item[0] == "eof":
            self._stop_dead()
            raise BoxError(f"worker closed stdout; stderr={self._stderr_text()!r}")
        if item[0] == "oversize":
            raise BoxError(f"worker reply exceeded the {self.STREAM_LIMIT:,}-byte line limit ({item[1]:,} bytes) and was "
                           f"discarded; print a smaller slice")
        return item

    @staticmethod
    def _parse(kind: str, data) -> dict | None:
        """A protocol message, or None for anything else (for instance code writing straight to the pipe)."""
        if kind != "line":
            return None
        try:
            msg = json.loads(data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, RecursionError, MemoryError):
            return None
        return msg if isinstance(msg, dict) else None

    def _stop_dead(self) -> None:
        self.dead = True
        if self._proc is not None:
            self._kill(self._proc)

    def _read_stdout(self, proc: subprocess.Popen) -> None:
        """Feed whole lines to the queue. A line over the limit is read to its end and only its size is kept."""
        limit = self.STREAM_LIMIT
        stream = proc.stdout
        try:
            while True:
                line = stream.readline(limit + 1)
                if not line:
                    break
                if len(line) > limit and not line.endswith(b"\n"):
                    dropped = len(line)
                    while True:
                        more = stream.readline(limit)
                        dropped += len(more)
                        if not more or more.endswith(b"\n"):
                            break
                    self._put(("oversize", dropped))
                else:
                    self._put(("line", line))
        except (OSError, ValueError):
            pass
        self._put(("eof", 0))

    def _put(self, item: tuple) -> None:
        """Hand a line to the app, waiting while it is busy; give up once the box is being closed."""
        while True:
            try:
                self._lines.put(item, timeout=0.5)
                return
            except queue.Full:
                if self._closing:
                    return

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        kept = 0
        try:
            while True:
                chunk = proc.stderr.read1(65536)
                if not chunk:
                    return
                text = chunk.decode("utf-8", errors="replace")
                self._stderr_tail.append(text)
                kept += len(text)
                while kept > 65536 and len(self._stderr_tail) > 1:
                    kept -= len(self._stderr_tail.pop(0))
        except (OSError, ValueError):
            pass

    def _stderr_text(self) -> str:
        return "".join(self._stderr_tail)[-2000:]
