"""The program that runs model-written code. It lives inside the box, never on this machine.

It keeps one Python session per question and speaks one JSON object per line over its standard
input and output: {"id", "type": load_context | tools | load_files | changes | exec | shutdown} in,
{"id", "ok", ...} out.
While a block runs, a call to `llm_query` goes out on the same pipe as {"id", "type": "llm", ...}
and the answer comes back on it, so the box needs no network. A run may also be given tools: names
that the app binds to functions of its own. Calling one sends {"id", "type": "tool", "name",
"args", "kwargs"} up the pipe and returns what the app sends back. Only plain data crosses.

A run can also be given a project to work on (`load_files`): the files are written into the box's
scratch folder, the session gets functions to read them, change them and run the tests, and
`changes` tells the app afterwards which files differ from what it sent. The files here are a copy.
What happens to the real ones is the app's business, on the other side of the pipe.

The session behaves like the worker of the paper's harness (harness-cg, src/rlm_train/worker.py,
MIT License, Copyright (c) 2026 az), because the trained model learned on its output: the same
names in scope, the same limited builtins, the same rules for what persists between blocks and
how an error is written. Two things differ: sub-calls travel over the pipe instead of HTTP, and
the per-block time limit does not count time spent waiting for a sub-call's answer.

Standard library only. The app sends this file's text to the box at start; nothing is installed.
"""

from __future__ import annotations

import io
import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from typing import Any

# The builtins model code may use: the harness's list, unchanged. Class definitions are not
# possible with it (there is no __build_class__), and the model was trained that way.
_SAFE_BUILTINS = {
    "print": print, "len": len, "str": str, "int": int, "float": float,
    "list": list, "dict": dict, "set": set, "tuple": tuple, "bool": bool,
    "frozenset": frozenset,
    "Ellipsis": Ellipsis, "NotImplemented": NotImplemented,
    "aiter": aiter, "anext": anext,
    "type": type, "isinstance": isinstance, "issubclass": issubclass,
    "enumerate": enumerate, "zip": zip, "map": map, "filter": filter,
    "sorted": sorted, "reversed": reversed, "range": range,
    "min": min, "max": max, "sum": sum, "abs": abs, "round": round,
    "any": any, "all": all, "pow": pow, "divmod": divmod,
    "chr": chr, "ord": ord, "hex": hex, "bin": bin, "oct": oct,
    "repr": repr, "ascii": ascii, "format": format, "hash": hash, "id": id,
    "iter": iter, "next": next, "slice": slice, "callable": callable,
    "hasattr": hasattr, "getattr": getattr, "setattr": setattr, "delattr": delattr,
    "dir": dir, "vars": vars,
    "bytes": bytes, "bytearray": bytearray, "memoryview": memoryview,
    "complex": complex, "object": object, "super": super, "property": property,
    "staticmethod": staticmethod, "classmethod": classmethod,
    "__import__": __import__, "open": open,
    "Exception": Exception, "BaseException": BaseException,
    "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
    "IndexError": IndexError, "AttributeError": AttributeError,
    "FileNotFoundError": FileNotFoundError, "OSError": OSError, "IOError": IOError,
    "RuntimeError": RuntimeError, "NameError": NameError, "ImportError": ImportError,
    "StopIteration": StopIteration, "AssertionError": AssertionError,
    "NotImplementedError": NotImplementedError, "ArithmeticError": ArithmeticError,
    "ZeroDivisionError": ZeroDivisionError, "OverflowError": OverflowError,
    "FloatingPointError": FloatingPointError, "RecursionError": RecursionError,
    "MemoryError": MemoryError, "BufferError": BufferError,
    "ModuleNotFoundError": ModuleNotFoundError,
    "EOFError": EOFError, "TimeoutError": TimeoutError,
    "UnboundLocalError": UnboundLocalError, "SyntaxError": SyntaxError,
    "IndentationError": IndentationError, "TabError": TabError,
    "SystemError": SystemError, "ReferenceError": ReferenceError,
    "StopAsyncIteration": StopAsyncIteration, "GeneratorExit": GeneratorExit,
    "EnvironmentError": EnvironmentError, "ConnectionError": ConnectionError,
    "ConnectionAbortedError": ConnectionAbortedError,
    "ConnectionRefusedError": ConnectionRefusedError,
    "ConnectionResetError": ConnectionResetError,
    "BrokenPipeError": BrokenPipeError, "BlockingIOError": BlockingIOError,
    "ChildProcessError": ChildProcessError, "FileExistsError": FileExistsError,
    "IsADirectoryError": IsADirectoryError,
    "NotADirectoryError": NotADirectoryError,
    "PermissionError": PermissionError, "ProcessLookupError": ProcessLookupError,
    "InterruptedError": InterruptedError,
    "UnicodeError": UnicodeError, "UnicodeDecodeError": UnicodeDecodeError,
    "UnicodeEncodeError": UnicodeEncodeError,
    "UnicodeTranslateError": UnicodeTranslateError,
    "ExceptionGroup": ExceptionGroup, "BaseExceptionGroup": BaseExceptionGroup,
    "UserWarning": UserWarning,
    "DeprecationWarning": DeprecationWarning,
    "PendingDeprecationWarning": PendingDeprecationWarning,
    "RuntimeWarning": RuntimeWarning, "SyntaxWarning": SyntaxWarning,
    "FutureWarning": FutureWarning, "ImportWarning": ImportWarning,
    "UnicodeWarning": UnicodeWarning, "BytesWarning": BytesWarning,
    "ResourceWarning": ResourceWarning, "EncodingWarning": EncodingWarning,
    "LookupError": LookupError, "Warning": Warning,
    "input": None, "eval": None, "exec": None, "compile": None,
    "globals": None, "locals": None,
}

# The pipe to the app. Model code prints into a buffer, never here.
_PIPE_IN = sys.stdin
_PIPE_OUT = sys.stdout


def _send(obj: dict[str, Any]) -> None:
    _PIPE_OUT.write(json.dumps(obj) + "\n")
    _PIPE_OUT.flush()


class _AnswerDict(dict):
    """The `answer` dict: remembers the content at the moment `ready` is first set to something true."""

    def __init__(self, on_ready=None):
        super().__init__()
        super().__setitem__("content", "")
        super().__setitem__("ready", False)
        self._on_ready = on_ready

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if key == "ready" and value and self._on_ready is not None:
            try:
                self._on_ready(self.get("content", ""))
            except Exception:
                pass


# Names the session keeps for itself; a tool cannot take one of them.
_RESERVED_NAMES = frozenset({"llm_query", "llm_query_batched", "rlm_query", "rlm_query_batched", "SHOW_VARS",
                             "answer", "context", "history"})

# A project in the box
PROJECT_FOLDER = "project"                # under the scratch folder; the session's current folder once loaded
FILE_MAX_BYTES = 1_000_000                # a larger file is not sent back as a change
CHANGES_MAX_BYTES = 8_000_000             # all changed text together; the pipe takes lines up to 16 MB
TEST_OUTPUT_CHARS = 4_000                 # how much of the tests' output `run_tests` returns: its end
TEST_SECONDS = 120.0                      # under the limit of a block, so the block reports the result itself


def _left_out(name: str) -> bool:
    """Files and folders that are never part of a project's listing or of its changes."""
    return name.startswith(".") or name == "__pycache__" or name.endswith((".pyc", ".pyo"))


def _plain_path(path: Any) -> bool:
    """True for a relative path with no step out of its folder."""
    if not isinstance(path, str) or not path or "\0" in path or path.startswith(("/", "\\")):
        return False
    parts = path.split("/")
    return all(part not in ("", ".", "..") for part in parts)


class Worker:
    def __init__(self, exec_timeout_s: float = 180.0):
        # Per-block limit on the code's own running time (pure-Python loops only). <= 0 disables it.
        self.exec_timeout_s = exec_timeout_s
        self._lock = threading.Lock()        # one block's output is captured at a time
        self._ask_lock = threading.Lock()    # one question to the app at a time
        self._asked = 0
        self._last_final_answer: str | None = None
        self._context_count = 0
        self._tools: dict[str, Any] = {}     # name -> the function that asks the app
        self._project: str | None = None     # the project's folder, once files are loaded
        self._originals: dict[str, str] = {}             # path -> the text the app sent
        self._test_command: list[str] = []
        self._file_tools: dict[str, Any] = {}            # name -> the function that works on the project
        self.globals: dict[str, Any] = {}
        self.locals: dict[str, Any] = {}
        self._setup_namespace()

    def _setup_namespace(self) -> None:
        self.globals = {
            "__builtins__": _SAFE_BUILTINS.copy(),
            "__name__": "__main__",
        }
        self.locals = {}
        self.globals["SHOW_VARS"] = self._show_vars
        self.globals["llm_query"] = self._llm_query
        self.globals["llm_query_batched"] = self._llm_query_batched
        self.globals["rlm_query"] = self._llm_query              # no recursion: the same call
        self.globals["rlm_query_batched"] = self._llm_query_batched
        self.locals["answer"] = _AnswerDict(on_ready=self._capture_answer)

    def _restore_scaffold(self) -> None:
        """Put the tools back after a block, whatever the block did to their names."""
        self.globals["llm_query"] = self._llm_query
        self.globals["llm_query_batched"] = self._llm_query_batched
        self.globals["rlm_query"] = self._llm_query
        self.globals["rlm_query_batched"] = self._llm_query_batched
        self.globals["SHOW_VARS"] = self._show_vars
        self.globals.update(self._tools)
        self.globals.update(self._file_tools)
        current = self.locals.get("answer")
        if not isinstance(current, _AnswerDict):
            # the block rebound `answer` to a plain dict: count it if ready, and wrap it again
            replacement = _AnswerDict(on_ready=self._capture_answer)
            if isinstance(current, dict):
                for k, v in current.items():
                    dict.__setitem__(replacement, k, v)
                if current.get("ready") and self._last_final_answer is None:
                    self._last_final_answer = str(current.get("content", ""))
            self.locals["answer"] = replacement
        if "context_0" in self.locals:
            self.locals["context"] = self.locals["context_0"]

    def _capture_answer(self, content: Any) -> None:
        self._last_final_answer = str(content)

    def _show_vars(self) -> str:
        available = {
            k: type(v).__name__
            for k, v in self.locals.items()
            if not k.startswith("_") and k != "answer"
        }
        if not available:
            return "No variables created yet. Use ```repl``` blocks to create variables."
        return f"Available variables: {available}"

    # ------------------------------------------------------------------ sub-calls, over the pipe

    def _ask_app(self, payload: dict[str, Any], kind: str = "llm") -> dict[str, Any]:
        """Send one request up the pipe and wait for its answer. The block's clock stops meanwhile."""
        with self._ask_lock:
            remaining = 0.0
            try:
                remaining = signal.setitimer(signal.ITIMER_REAL, 0)[0]
            except (ValueError, OSError):
                pass
            try:
                self._asked += 1
                rid = f"q{self._asked}"
                _send({"id": rid, "type": kind, **payload})
                raw = _PIPE_IN.readline()
                if not raw:
                    return {"error": "Proxy request failed: the app closed the pipe"}
                reply = json.loads(raw)
                if not isinstance(reply, dict) or reply.get("id") != rid:
                    return {"error": "Proxy request failed: unexpected reply"}
                return reply
            except Exception as e:  # noqa: BLE001
                return {"error": f"Proxy request failed: {e}"}
            finally:
                if remaining > 0:
                    try:
                        signal.setitimer(signal.ITIMER_REAL, remaining)
                    except (ValueError, OSError):
                        pass

    def _llm_query(self, prompt: str, model: str | None = None) -> str:
        del model  # accepted for compatibility; sub-calls always go to the configured model
        result = self._ask_app({"prompt": prompt})
        if "error" in result and result["error"]:
            if result.get("too_large"):
                return (
                    "Error: sub-LLM prompt exceeded the endpoint's request-size limit "
                    f"(prompt was {len(prompt):,} chars). Shorten or chunk the prompt — "
                    "summarize the context first, or split it across multiple llm_query "
                    f"calls. Underlying error: {result['error']}"
                )
            return f"Error: {result['error']}"
        return result.get("response", "")

    def _llm_query_batched(self, prompts: list[str], model: str | None = None) -> list[str]:
        if not prompts:
            return []
        del model
        result = self._ask_app({"prompts": list(prompts)})
        if "error" in result and result["error"]:
            if result.get("too_large"):
                total = sum(len(p) for p in prompts)
                longest = max(len(p) for p in prompts)
                msg = (
                    "Error: sub-LLM batched request exceeded the endpoint's request-size "
                    f"limit ({len(prompts)} prompts, total {total:,} chars, longest "
                    f"{longest:,} chars). Either split into smaller batches (fewer prompts "
                    "per call) or shorten individual prompts (summarize/chunk the context). "
                    f"Underlying error: {result['error']}"
                )
                return [msg] * len(prompts)
            return [f"Error: {result['error']}"] * len(prompts)
        responses = result.get("responses")
        if not isinstance(responses, list) or len(responses) != len(prompts):
            return ["Error: malformed batched response"] * len(prompts)
        return [r if isinstance(r, str) else f"Error: {r}" for r in responses]

    # ------------------------------------------------------------------ tools, over the pipe

    def set_tools(self, names: Any) -> list[str]:
        """Bind each name to a function that asks the app. The app decides what the function does."""
        if not isinstance(names, list):
            raise ValueError("tool names must be a list")
        for name in names:
            if not isinstance(name, str) or not name.isidentifier() or name.startswith("_") or name in _RESERVED_NAMES:
                raise ValueError(f"not a usable tool name: {name!r}")
        for old in self._tools:
            self.globals.pop(old, None)
        self._tools = {name: self._make_tool(name) for name in names}
        self.globals.update(self._tools)
        return list(self._tools)

    def _make_tool(self, name: str):
        def tool(*args, **kwargs):
            try:
                # checked here, so that a value that is not plain data is an error in the block, not on the pipe
                json.dumps([args, kwargs])
            except (TypeError, ValueError) as e:
                raise TypeError(f"{name}() takes plain data only (text, numbers, lists, dicts): {e}") from None
            reply = self._ask_app({"name": name, "args": list(args), "kwargs": kwargs}, kind="tool")
            if reply.get("error"):
                raise RuntimeError(f"{name}() failed: {reply['error']}")
            return reply.get("result")

        tool.__name__ = tool.__qualname__ = name
        return tool

    # ------------------------------------------------------------------ a project to work on

    def load_files(self, files: Any, test_command: Any = None) -> dict[str, Any]:
        """Write the project's files into the scratch folder and give the session its functions for them."""
        if not isinstance(files, dict) or not files:
            raise ValueError("files must be a dict of path -> text with at least one file")
        for path, text in files.items():
            if not _plain_path(path) or not isinstance(text, str):
                raise ValueError(f"not a usable file: {path!r}")
        if test_command is not None and not (isinstance(test_command, list) and test_command
                                             and all(isinstance(a, str) for a in test_command)):
            raise ValueError("the test command must be a list of words")
        root = os.path.realpath(os.path.join(os.getcwd() if self._project is None else os.path.dirname(self._project),
                                             PROJECT_FOLDER))
        os.makedirs(root, exist_ok=True)
        for path, text in files.items():
            full = os.path.join(root, *path.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        self._project, self._originals = root, dict(files)
        os.chdir(root)                       # plain open() and the functions below mean the same file by one name
        if test_command is None:
            try:
                import pytest  # noqa: F401 - only to know whether it is there
                test_command = [sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider"]
            except ImportError:
                test_command = [sys.executable, "-m", "unittest", "discover"]
        self._test_command = list(test_command)
        self._file_tools = {"list_files": self._list_files, "read_file": self._read_file,
                            "replace_in_file": self._replace_in_file, "write_file": self._write_file,
                            "run_tests": self._run_tests}
        self.globals.update(self._file_tools)
        return {"root": root, "count": len(files), "test_command": self._test_command}

    def _inside(self, path: Any) -> str:
        """The file a path names, which must be in the project."""
        if not isinstance(path, str) or not path.strip():
            raise ValueError("path must be the name of a file as text, relative to the project folder")
        full = os.path.realpath(os.path.join(self._project, path))
        if full != self._project and not full.startswith(self._project + os.sep):
            raise ValueError(f"{path!r} is outside the project; give a path like the ones list_files() returns")
        return full

    def _list_files(self) -> list[str]:
        out = []
        for folder, dirs, names in os.walk(self._project):
            dirs[:] = sorted(d for d in dirs if not _left_out(d))
            for name in sorted(names):
                if not _left_out(name):
                    out.append(os.path.relpath(os.path.join(folder, name), self._project).replace(os.sep, "/"))
        return out

    def _read_file(self, path: str) -> str:
        with open(self._inside(path), encoding="utf-8", newline="") as f:
            return f.read()

    def _write_file(self, path: str, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a str: the whole new content of the file")
        full = self._inside(path)
        if full == self._project:
            raise ValueError("path names the project folder itself, not a file in it")
        existed = os.path.exists(full)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        return f"{'replaced the whole of' if existed else 'created'} {path} ({len(text):,} characters)"

    def _replace_in_file(self, path: str, old: str, new: str) -> str:
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            raise ValueError("old and new must be text, and old must not be empty")
        text = self._read_file(path)
        found = text.count(old)
        if found == 0:
            raise ValueError(f"`old` is not in {path}. Copy it exactly from the file, with its indentation and line "
                             f"breaks; print(read_file({path!r})) shows the text. Nothing was changed.")
        if found > 1:
            raise ValueError(f"`old` is in {path} {found} times. Take more of the lines around the place, so that it "
                             "is there once. Nothing was changed.")
        with open(self._inside(path), "w", encoding="utf-8", newline="") as f:
            f.write(text.replace(old, new, 1))
        return f"changed 1 place in {path}"

    def _run_tests(self) -> str:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            done = subprocess.run(self._test_command, cwd=self._project, capture_output=True, text=True,
                                  errors="replace", timeout=TEST_SECONDS, env=env, stdin=subprocess.DEVNULL)
            output, said = (done.stdout or "") + (done.stderr or ""), f"exit code {done.returncode}"
            if done.returncode == 0:
                said += ": every test passed"
            elif done.returncode == 5 and ("pytest" in self._test_command or "unittest" in self._test_command):
                said += ": no tests were found"            # what both mean by 5 (unittest since Python 3.12)
            else:
                said += ": NOT every test passed"
        except subprocess.TimeoutExpired as e:
            output = "".join(part.decode("utf-8", "replace") if isinstance(part, bytes) else (part or "")
                             for part in (e.stdout, e.stderr))
            said = f"the tests did not finish in {TEST_SECONDS:g} seconds and were stopped"
        except OSError as e:
            return f"the tests could not be started: {e}"
        end = output[-TEST_OUTPUT_CHARS:]
        return f"{said}\n{'[the end of the output]' + chr(10) if len(output) > len(end) else ''}{end}"

    def changes(self) -> dict[str, Any]:
        """Which files of the project differ now from what the app sent: changed, added, deleted."""
        if self._project is None:
            raise ValueError("no project was loaded")
        changed, added, skipped, left = {}, {}, [], CHANGES_MAX_BYTES
        for path in self._list_files():
            full = os.path.join(self._project, *path.split("/"))
            try:
                if os.path.islink(full) or not os.path.isfile(full):
                    skipped.append([path, "not a plain file"])
                    continue
                if os.path.getsize(full) > FILE_MAX_BYTES:
                    skipped.append([path, "larger than 1 MB"])
                    continue
                with open(full, "rb") as f:
                    text = f.read().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                skipped.append([path, "not readable as text"])
                continue
            if self._originals.get(path) == text:
                continue
            if len(text) > left:
                skipped.append([path, "too much changed text in all"])
                continue
            left -= len(text)
            (changed if path in self._originals else added)[path] = text
        deleted = sorted(path for path in self._originals
                         if not os.path.lexists(os.path.join(self._project, *path.split("/"))))
        return {"changed": changed, "added": added, "deleted": deleted, "skipped": skipped}

    # ------------------------------------------------------------------ running a block

    def load_context(self, payload: Any, index: int | None = None) -> int:
        if index is None:
            index = self._context_count
        var = f"context_{index}"
        self.locals[var] = payload
        if index == 0:
            self.locals["context"] = payload
        self._context_count = max(self._context_count, index + 1)
        return index

    @contextmanager
    def _capture_output(self):
        with self._lock:
            old_out, old_err = sys.stdout, sys.stderr
            out_buf, err_buf = io.StringIO(), io.StringIO()
            try:
                sys.stdout, sys.stderr = out_buf, err_buf
                yield out_buf, err_buf
            finally:
                sys.stdout, sys.stderr = old_out, old_err

    def _exec_with_timeout(self, code: str, ns: dict[str, Any]) -> None:
        timeout_s = self.exec_timeout_s
        if timeout_s <= 0 or not hasattr(signal, "SIGALRM"):
            exec(code, ns, ns)  # noqa: S102 - this is the REPL
            return

        def _on_alarm(signum, frame):  # noqa: ARG001
            raise TimeoutError(
                f"```repl``` block exceeded {timeout_s:g}s execution timeout"
            )

        old_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        try:
            exec(code, ns, ns)  # noqa: S102 - this is the REPL
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)

    def execute(self, code: str) -> dict[str, Any]:
        start = time.perf_counter()
        with self._capture_output() as (out_buf, err_buf):
            try:
                combined = {**self.globals, **self.locals}
                self._exec_with_timeout(code, combined)
                for k, v in combined.items():
                    if k not in self.globals and not k.startswith("_"):
                        self.locals[k] = v
                self._restore_scaffold()
                stdout = out_buf.getvalue()
                stderr = err_buf.getvalue()
            except BaseException as e:  # noqa: BLE001 - even SystemExit ends the block, not the session
                stdout = out_buf.getvalue()
                stderr = err_buf.getvalue() + f"\n{type(e).__name__}: {e}"
                tb = traceback.format_exc()
                if tb and tb.strip() and tb not in stderr:
                    stderr = stderr + "\n" + tb
        final_answer = self._last_final_answer
        self._last_final_answer = None
        simple_keys = [
            k for k, v in self.locals.items()
            if not k.startswith("_")
            and k not in ("__builtins__", "__name__", "__doc__")
            and isinstance(v, (str, int, float, bool, list, dict, tuple))
        ]
        return {
            "stdout": stdout,
            "stderr": stderr,
            "final_answer": final_answer,
            "execution_time": time.perf_counter() - start,
            "locals_keys": simple_keys,
        }


def _serve(worker: Worker) -> None:
    for raw in _PIPE_IN:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as e:
            _send({"id": "?", "ok": False, "error": f"bad json: {e}"})
            continue

        rid = req.get("id", "?")
        kind = req.get("type")

        if kind == "exec":
            try:
                result = worker.execute(req.get("code", ""))
                _send({"id": rid, "ok": True, **result})
            except BaseException as e:  # noqa: BLE001
                _send({"id": rid, "ok": False, "error": f"exec failed: {e}\n{traceback.format_exc()}"})
        elif kind == "load_context":
            try:
                idx = worker.load_context(req.get("payload"), req.get("index"))
                _send({"id": rid, "ok": True, "index": idx})
            except BaseException as e:  # noqa: BLE001
                _send({"id": rid, "ok": False, "error": f"load_context failed: {e}"})
        elif kind == "tools":
            try:
                _send({"id": rid, "ok": True, "names": worker.set_tools(req.get("names"))})
            except BaseException as e:  # noqa: BLE001
                _send({"id": rid, "ok": False, "error": f"tools failed: {e}"})
        elif kind == "load_files":
            try:
                _send({"id": rid, "ok": True, **worker.load_files(req.get("files"), req.get("test_command"))})
            except BaseException as e:  # noqa: BLE001
                _send({"id": rid, "ok": False, "error": f"load_files failed: {e}"})
        elif kind == "changes":
            try:
                _send({"id": rid, "ok": True, **worker.changes()})
            except BaseException as e:  # noqa: BLE001
                _send({"id": rid, "ok": False, "error": f"changes failed: {e}"})
        elif kind == "shutdown":
            _send({"id": rid, "ok": True})
            return
        else:
            _send({"id": rid, "ok": False, "error": f"unknown type: {kind!r}"})


def main() -> None:
    settings = json.loads(os.environ.get("BONSAI_BOX") or "{}")
    scratch = settings.get("scratch") or os.getcwd()
    os.chdir(scratch)
    sys.argv[:] = [os.path.join(scratch, "repl_worker.py")]
    sys.modules["__main__"].__file__ = sys.argv[0]

    # A runaway allocation should be a MemoryError in the block, not the end of the session.
    cap_mb = float(settings.get("memory_mb") or 0)
    if cap_mb > 0:
        cap = int(cap_mb * 1024 * 1024)
        try:
            _soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
            new = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
            resource.setrlimit(resource.RLIMIT_DATA, (new, new))
        except (ValueError, OSError):
            cap_mb = 0

    # The app stops a session that runs away. Should the app itself be gone, the kernel does it.
    cpu_s = int(settings.get("cpu_seconds") or 0)
    if cpu_s > 0:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        except (ValueError, OSError):
            pass

    worker = Worker(exec_timeout_s=float(settings.get("exec_timeout_s", 180)))
    _send({"id": "_init", "ok": True, "scratch": scratch, "mem_cap_mb": cap_mb,
           "python": ".".join(str(n) for n in sys.version_info[:3])})
    _serve(worker)


if __name__ == "__main__":
    main()
