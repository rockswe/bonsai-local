#!/usr/bin/env python3
"""bonsai with a stand-in for the model, to try the app's window and to check it. No model is loaded.

    python3 measure/standin.py              # serves the window on a free port, on a throwaway data folder
    python3 measure/standin.py --port 8733 --home /tmp/bonsai-standin --speed 30

Everything of bonsai is real here except three things, which this file supplies:

  the model       a small server that speaks llama-server's interface and writes canned replies, at a
                  speed you choose (tokens a second). It counts a token for every four characters.
  the model's     the object that starts and stops llama-server: here it only switches the stand-in on
  server          and off, so unloading, reloading and the adapter switch can be tried.
  the box         runs of Ask and Code need Docker. Here the canned blocks of the stand-in model are
                  run in this process instead, and nothing else is: a block that is not one of them
                  is refused. So nothing a model wrote is ever run outside the real box.

What you type decides which canned reply comes: "list" or "tips" gives a list, "code" a block of
code, "story" a long text (to stop, or to run into the reply limit), anything else two sentences.
A question for Ask that holds "no answer" never submits one; one that holds "slow" takes its time.

node gui/live-check.mjs starts this by itself and clicks through the window in headless Chrome.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------- what the stand-in model says

LIST_REPLY = ("Three things that help:\n\n"
              "- **Say the point first.** The first line should carry what you need from the reader.\n"
              "- **One message, one subject.** Two subjects get two replies, or none.\n"
              "- **End with the next step,** and say who takes it.\n\n"
              "This reply is canned: the stand-in has no model behind it.")
CODE_REPLY = ("Put this in `test_fib.py` next to the function:\n\n"
              "```python\nimport unittest\n\nfrom fib import fib\n\n\nclass FibTest(unittest.TestCase):\n"
              "    def test_first_values(self):\n        self.assertEqual([fib(n) for n in range(8)], [0, 1, 1, 2, 3, 5, 8, 13])\n\n\n"
              "if __name__ == \"__main__\":\n    unittest.main()\n```\n\n"
              "Run it with `python3 -m unittest test_fib`.")
PLAIN_REPLY = ("This is the stand-in for the model, so the words are the same whatever you ask. "
               "What is real is everything around them: the window, the store and the numbers under this reply.")
STORY = " ".join(f"The keeper climbed the {n} steps of the lighthouse once more and trimmed the lamp."
                 for n in ("ninety", "worn", "narrow", "salt-white", "iron", "last")) + " "
THINKING = ("The user wants a sum. 17 plus 26: 17 plus 20 is 37, and 6 more is 43. "
            "I should give the number and nothing else.")

# The blocks the stand-in model writes in a run. The stand-in box runs these and no others.
ASK_BLOCKS = [
    ("I'll start by looking at what the context holds.", "print(len(context))\nprint(context[:240])"),
    ("One piece of it goes to a sub-call, to say what the text is about.",
     "piece = context[:1500]\nprint(llm_query(\"In one sentence, what is this text about?\\n\\n\" + piece))"),
    ("", "answer[\"content\"] = \"It is the text that was handed over: \" + str(len(context)) + \" characters.\"\n"
         "answer[\"ready\"] = True"),
]
LOOK_AGAIN = ("Let me look at the start once more.", "print(context[:120])")
CODE_BLOCKS = [
    ("I'll list the project's files first.", "print(list_files())"),
    ("A note file is added, and the tests are run.",
     "print(write_file(\"NOTES.md\", \"Added by the stand-in for the model.\\n\"))\nprint(run_tests())"),
    ("", "answer[\"content\"] = \"A file NOTES.md was added. Nothing else was changed.\"\nanswer[\"ready\"] = True"),
]
BEST_ANSWER = ("", "answer[\"content\"] = \"A best guess: the text that was handed over.\"\nanswer[\"ready\"] = True")
# ... and the one line bonsai itself runs when a change is done: the tests once more.
CANNED = {code for _, code in ASK_BLOCKS + CODE_BLOCKS + [LOOK_AGAIN, BEST_ANSWER]} | {"print(run_tests())"}


STANDIN_CHECKS = [("not root", "the stand-in runs no box, so nothing was tried"), ("no special powers", "canned"),
                  ("privileged actions refused", "canned"), ("no network", "canned"), ("limits in force", "canned"),
                  ("the pipe to the app works", "canned")]


def block(says: str, code: str) -> str:
    return (says + "\n\n" if says else "") + "```repl\n" + code + "\n```"


def count(text: str) -> int:
    """Tokens in a text, as the stand-in counts them: one for every four characters."""
    return max(1, (len(text) + 3) // 4)


def reply_for(prompt: str) -> str:
    """The canned reply to a prompt."""
    if "You are a Recursive Language Model" in prompt:
        return run_reply(prompt)
    last = prompt.rsplit("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0].lower()
    if "<|im_start|>system" not in prompt:                    # a sub-call: one message and nothing before it
        return f"It is about the text it was given, {len(last):,} characters of it."
    if prompt.endswith("<think>\n"):
        return THINKING + "\n</think>\n\n17 plus 26 is 43."
    if "story" in last:
        return STORY * 40
    if "list" in last or "tips" in last:
        return LIST_REPLY
    if "code" in last or "script" in last or "test" in last:
        return CODE_REPLY
    if "17 plus 26" in last:
        return "17 plus 26 is 43."
    return PLAIN_REPLY


def run_reply(prompt: str) -> str:
    """A turn of a run: the next canned block, chosen by the number of the turn the prompt ends with."""
    if "Submit your best answer now" in prompt.rsplit("<|im_start|>user\n", 1)[-1]:
        return block(*BEST_ANSWER)
    turns = re.findall(r"Turn (\d+)/(\d+):", prompt)
    turn = int(turns[-1][0]) if turns else 1
    question = prompt.split("Answer the following:", 1)[-1].split("<|im_end|>", 1)[0].lower()
    if "replace_in_file" in prompt:
        return block(*CODE_BLOCKS[min(turn, len(CODE_BLOCKS)) - 1])
    if "no answer" in question and turn >= 2:
        return block(*LOOK_AGAIN)                              # the same block again and again: stopped as repeating
    return block(*ASK_BLOCKS[min(turn, len(ASK_BLOCKS)) - 1])


class Model:
    """A server that speaks llama-server's interface. `up` and `asleep` can be switched from outside."""

    def __init__(self, model_path: str, *, slots: int = 1, context: int = 8192, speed: float = 60.0, reading: float = 4000.0):
        self.model_path, self.slots, self.context = model_path, slots, context
        self.speed, self.reading = speed, reading
        self.up, self.asleep, self.adapter = True, False, None
        self.cached: dict[int, str] = {}
        self.slot_save_path: str | None = None        # as llama-server's --slot-save-path: without it a slot cannot be written out
        self.saves = self.restores = 0
        self.slow_words = ("slow",)
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _json(self, body, code: int = 200) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if not model.up:
                    return self._json({"error": "unloaded"}, 503)
                if self.path == "/health":
                    return self._json({"status": "ok"})
                if self.path == "/props":
                    return self._json({"model_path": model.model_path, "is_sleeping": model.asleep, "total_slots": model.slots,
                                       "default_generation_settings": {"n_ctx": model.context // model.slots}})
                if self.path == "/lora-adapters":
                    return self._json([{"id": 0, "path": model.adapter, "scale": 1.0}] if model.adapter else [])
                self._json({"error": "not found"}, 404)

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                if not model.up:
                    return self._json({"error": "unloaded"}, 503)
                if self.path == "/tokenize":
                    return self._json({"tokens": [0] * count(body.get("content") or "")})
                if self.path == "/apply-template":
                    text = "".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in body["messages"])
                    return self._json({"prompt": text + "<|im_start|>assistant\n<think>\n\n</think>\n\n"})
                if self.path == "/completion":
                    return self._complete(body)
                if self.path.startswith("/slots/"):
                    return self._slot(body)
                self._json({"error": "not found"}, 404)

            def _slot(self, body: dict) -> None:
                """What a slot has read, written to a file and taken back, as llama-server does it: the answers
                and the refusals are the ones build 12359 gave on 2026-12-13."""
                number, _, action = self.path[len("/slots/"):].partition("?action=")
                name = str(body.get("filename") or "")
                if model.slot_save_path is None:
                    return self._json({"error": {"code": 501, "message": "This server does not support slots action. "
                                                 "Start it with `--slot-save-path`", "type": "not_supported_error"}}, 501)
                if not name or "/" in name or name.startswith("."):
                    return self._json({"error": {"code": 400, "message": "Invalid filename", "type": "invalid_request_error"}}, 400)
                model.wake()                                        # either one loads a model that was let go while idle
                path = Path(model.slot_save_path) / name
                if action == "save":
                    text = model.cached.get(int(number), "")
                    path.write_text(json.dumps({"text": text}))
                    model.saves += 1
                    return self._json({"id_slot": int(number), "filename": name, "n_saved": count(text) if text else 0,
                                       "n_written": path.stat().st_size, "timings": {"save_ms": 1.0}})
                if action == "restore":
                    try:
                        text = json.loads(path.read_text())["text"]
                    except (OSError, ValueError, KeyError, TypeError):
                        return self._json({"error": {"code": 400, "message": "Unable to restore slot: No available space in KV "
                                                     "cache or invalid slot save file", "type": "invalid_request_error"}}, 400)
                    model.cached[int(number)] = text
                    model.restores += 1
                    return self._json({"id_slot": int(number), "filename": name, "n_restored": count(text) if text else 0,
                                       "n_read": path.stat().st_size, "timings": {"restore_ms": 1.0}})
                self._json({"error": "not found"}, 404)

            def _complete(self, body: dict) -> None:
                model.wake()
                prompt, slot = body["prompt"], int(body.get("id_slot") or 0)
                held = model.cached.get(slot, "")
                same = len(os.path.commonprefix([held, prompt]))
                total, reused = count(prompt), (count(prompt[:same]) if same else 0)
                read = max(1, total - reused)
                started = time.monotonic()
                time.sleep(read / model.reading)
                read_ms = (time.monotonic() - started) * 1000
                room = int(body.get("n_predict") or 0)
                timings = {"prompt_n": read, "cache_n": total - read, "prompt_ms": read_ms}
                if not body.get("stream"):                          # a prompt read ahead of time: no reply wanted
                    model.cached[slot] = prompt
                    return self._json({"content": "", "tokens_evaluated": total, "timings": {**timings, "predicted_n": 0, "predicted_ms": 0}})
                text = reply_for(prompt)
                pieces = [text[i:i + 4] for i in range(0, len(text), 4)]
                cut = len(pieces) > room
                pieces = pieces[:room]
                slow = 4 if any(w in prompt.lower() for w in model.slow_words) else 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                wrote = time.monotonic()
                sent = []
                try:
                    for piece in pieces:
                        time.sleep(slow / model.speed)
                        self.wfile.write(b"data: " + json.dumps({"content": piece, "stop": False}).encode() + b"\n\n")
                        self.wfile.flush()
                        sent.append(piece)
                    final = {"content": "", "stop": True, "stop_type": "limit" if cut else "eos", "tokens_evaluated": total,
                             "timings": {**timings, "predicted_n": len(sent), "predicted_ms": (time.monotonic() - wrote) * 1000}}
                    self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
                    self.wfile.flush()
                except OSError:
                    pass                                            # the reader went away: that is how a reply is stopped
                model.cached[slot] = prompt + "".join(sent)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def wake(self) -> None:
        """A model that was let go while idle is loaded again by the next thing asked of it, and holds nothing then."""
        if self.asleep:
            self.asleep, self.cached = False, {}

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class StandinServer:
    """Stands where bonsai/server.py's Server stands: "starting" the model switches the stand-in on."""

    def __init__(self, cfg: dict, model: Model, name: str = "server", adapter_on: bool = False, load_seconds: float = 1.2):
        from bonsai.client import Client
        self.cfg, self.model, self.name, self.adapter_on, self.load_seconds = cfg, model, name, adapter_on, load_seconds
        self.client = Client(model.url)
        self.started_here = False

    abliterated = False

    def adapter(self):
        from bonsai.server import adapter_file
        return adapter_file(self.cfg) if self.adapter_on else None

    def model_path(self) -> str:
        from bonsai.server import abliterated_file
        return (abliterated_file(self.cfg) if self.abliterated else None) or self.cfg["model"]["path"]

    def set_model(self, abliterated: bool, on_wait=None) -> None:
        from bonsai.server import ServerStartError, abliterated_file
        if abliterated and not abliterated_file(self.cfg):
            raise ServerStartError("no model file for that")
        self.abliterated = abliterated
        if abliterated:
            self.adapter_on = False
        self.stop()
        self.ensure()

    def ensure(self, on_wait=None, timeout: float = 180.0) -> bool:
        wanted = self.adapter()
        if self.model.up and self.model.adapter == wanted and self.model.model_path == self.model_path():
            return False
        time.sleep(self.load_seconds)
        self.model.adapter, self.model.up, self.model.asleep, self.model.cached = wanted, True, False, {}
        self.model.model_path = self.model_path()
        self.started_here = True
        return True

    def set_adapter(self, on: bool, on_wait=None) -> None:
        from bonsai.server import ServerStartError, adapter_file
        if on and not adapter_file(self.cfg):
            raise ServerStartError(f"no adapter file at {self.cfg['model'].get('adapter') or '(not set in the config)'}")
        self.adapter_on = on
        self.stop()
        self.ensure()

    def pid(self):
        return None

    def stop(self) -> None:
        self.model.up = False
        self.started_here = False


class StandinBox:
    """Runs the stand-in model's canned blocks in this process. It is not a box, and it runs nothing else."""

    def __init__(self, on_llm=None, **_):
        self.on_llm, self.on_tool, self.tools, self.dead = on_llm, None, (), False
        self.info = {"stand_in": True}
        self.space: dict = {}
        self.files: dict[str, str] | None = None
        self.before: dict[str, str] = {}

    def start(self) -> dict:
        return self.info

    def close(self) -> None:
        self.dead = True

    def load_context(self, payload) -> None:
        self.space = {"context": payload, "answer": {"content": "", "ready": False}, "llm_query": self._ask}

    def _ask(self, prompt: str) -> str:
        got = self.on_llm([prompt], False)
        return got.get("response") if "response" in got else f"Error: {got.get('error')}"

    def load_files(self, files: dict[str, str], test_command=None) -> dict:
        self.files, self.before = dict(files), dict(files)

        def write_file(path: str, text: str) -> str:
            existed = path in self.files
            self.files[path] = text
            return f"{'replaced the whole of' if existed else 'created'} {path} ({len(text):,} characters)"

        self.space.update(list_files=lambda: sorted(self.files), read_file=lambda path: self.files[path], write_file=write_file,
                          run_tests=lambda: "exit code 0: every test passed\n.\n----------------------------------------------------------------------\nRan 1 test in 0.001s\n\nOK")
        return {"count": len(files), "test_command": test_command}

    def changes(self) -> dict:
        now, was = self.files or {}, self.before
        return {"changed": {p: t for p, t in now.items() if p in was and was[p] != t},
                "added": {p: t for p, t in now.items() if p not in was}, "deleted": [p for p in was if p not in now],
                "skipped": [], "refused": []}

    def set_tools(self, names) -> None:
        self.tools = tuple(names)

    def execute(self, code: str):
        from bonsai.box.box import BoxError, ExecResult
        if code not in CANNED:
            raise BoxError("the stand-in box runs the stand-in model's own blocks and nothing else")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(code, self.space)  # noqa: S102 - one of the fixed blocks above, never a model's text
        answer = self.space["answer"]
        return ExecResult(stdout=out.getvalue(), final_answer=str(answer["content"]) if answer.get("ready") else None,
                          locals_keys=[k for k in self.space if not k.startswith("__")])


# ---------------------------------------------------------------------- bonsai around them

def build(home: str, speed: float = 60.0, window: tuple[int, int] | None = None):
    """The app with the stand-ins in place: (app, the chat's stand-in model, the runs' stand-in model)."""
    os.environ["BONSAI_HOME"] = home
    from bonsai import config, web
    from bonsai.store import Store

    Path(home).mkdir(parents=True, exist_ok=True)
    model_file, adapter_file = Path(home) / "Standin_Model-9B-Q4_K_M.gguf", Path(home) / "standin-adapter.gguf"
    other_file = Path(home) / "Model-9B-Abliterated-Q4_K_M.gguf"
    for path, size in ((model_file, 6_200_000), (adapter_file, 160_000), (other_file, 6_100_000)):
        if not path.exists():
            path.write_bytes(b"\0" * size)
    if not config.config_path().exists():
        high, low = window or (3000, 1500)
        config.config_path().write_text(
            f'[model]\npath = "{model_file}"\nadapter = "{adapter_file}"\nabliterated = "{other_file}"\n\n[budget]\nwindow_high = {high}\nwindow_low = {low}\n')
    cfg = config.load()
    if window:                            # a small window to try the trim with: what is worth the window's question is small too
        web.OFFER_FROM_TOKENS = min(web.OFFER_FROM_TOKENS, max(1, cfg["budget"]["window_low"] // 4))
    chat = Model(cfg["model"]["path"], context=cfg["server"]["context"], speed=speed)
    chat.up = False                       # as when bonsai starts: the model has to be loaded first
    from bonsai import readings
    chat.slot_save_path = cfg["server"]["slot_save_path"] = str(readings.Readings().ready())     # as web.run gives the real server
    runs = Model(cfg["model"]["path"], slots=2, context=cfg["ask"]["context"], speed=speed * 4)
    runs.up = False
    app = web.App(cfg, StandinServer(cfg, chat), Store(config.db_path()), None, None)
    app.run_server = lambda run_cfg, adapter_on: StandinServer(run_cfg, runs, name="ask-server", adapter_on=adapter_on, load_seconds=0.6)
    app.run_box = StandinBox
    app.box_ready = lambda: (True, "")
    app.model_servers = lambda: []            # no other model server is here, whatever this machine is running
    # Docker is not asked anything here: the box is said to be ready, and its test is a few canned checks
    from bonsai import runs as window_runs
    from bonsai.box.selftest import Check
    box = {**window_runs.box_state(ask_docker=False), "installed": True, "running": True, "built": True, "ready": True,
           "docker": "the stand-in for Docker", "checks": [], "checked_at": None}

    def check(on_check=None) -> dict:
        import datetime
        found = []
        for name, detail in STANDIN_CHECKS:
            time.sleep(0.25)
            found.append(Check(name, True, detail))
            if on_check:
                on_check(found[-1])
        box.update(checks=[{"name": c.name, "ok": c.ok, "detail": c.detail} for c in found], seconds=len(found) // 4,
                   checked_at=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), thorough=True)
        return box

    app.box = lambda ask_docker=False: box
    app.box_check = check
    return app, chat, runs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="bonsai's window with a stand-in for the model and the box.")
    ap.add_argument("--port", type=int, default=0, help="port for the page (default: a free one)")
    ap.add_argument("--home", default=None, help="the data folder to use (default: a new one that is removed afterwards)")
    ap.add_argument("--speed", type=float, default=60.0, help="tokens a second the stand-in writes (default: 60)")
    ap.add_argument("--window", type=int, nargs=2, metavar=("HIGH", "LOW"), default=None,
                    help="the window's trim marks, for a new data folder (default: 3000 1500)")
    args = ap.parse_args(argv)
    from bonsai import web

    kept = tempfile.TemporaryDirectory(prefix="bonsai-standin-") if args.home is None else None
    app, chat, runs = build(args.home or kept.name, args.speed, tuple(args.window) if args.window else None)
    httpd, url = web.serve(app, port=args.port)
    print(f"bonsai with a stand-in for the model is running at {url}", flush=True)
    app.load()
    try:
        while not app.shutdown_requested.wait(0.5):
            pass
    except KeyboardInterrupt:
        print()
    finally:
        app.stop_requested.set()
        httpd.shutdown()
        httpd.server_close()
        if app.session:
            app.session.wait()
        app.store.close()
        chat.close()
        runs.close()
        if kept:
            kept.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
