"""The browser front end: a small web server on this machine only, around one Session.

It serves the app's window (the page in gui/, see bonsai/window.py) at /, and the one-file page
that came before it at /classic. The server is up before the model is: the window shows that the
model is loading, or what is missing for it, and chats once it is there.

Safety, since this server can read and erase private chat history:
  - it listens on 127.0.0.1 only;
  - every request must name this server in its Host header, which blocks DNS-rebinding tricks;
  - every API call must carry a secret token that only the served page knows, sent in a custom
    header, so another web site open in the same browser cannot drive it.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__, ask, config, projects, readings, rlm, runs, window
from .box import lockdown
from .client import ServerError
from .energy import EnergyMeter
from .server import (Server, ServerStartError, abliterated_file, adapter_at_start, adapter_file, held_elsewhere, model_servers,
                     stop_recorded_server)
from .session import MessageTooLong, Session
from .store import Store
from .throttle import for_server

PAGE = Path(__file__).with_name("page.html")
MAX_BODY = 2 * 1024 * 1024

# There is room for one copy of the model in memory. What the window says when it would load the chat's next
# to a run of its own; next to another model server it says server.held_elsewhere (see App.model_elsewhere).
AT_WORK = "the model is at work on a run; chat waits until that ends"

# The window asks whether to keep what the model has read on disk ([chat] keep_reading = "ask") after a reply
# that had to wait while a conversation of at least this many tokens was read again: about 1.6 s of reading on
# the Mac this was built on. Under that, the wait is not worth a question.
OFFER_FROM_TOKENS = 400


class App:
    """Everything the request handlers share."""

    def __init__(self, cfg: dict, model_server, store: Store, session, meter: EnergyMeter | None):
        self.cfg = cfg
        self.model_server = model_server
        self.store = store
        self.session = session                    # None until the model is loaded (see load)
        self.meter = meter
        self.throttle = getattr(session, "throttle", None)
        self.token = secrets.token_urlsafe(24)
        self.generating = threading.Lock()        # held while a reply is being produced
        self.stop_requested = threading.Event()   # set by the Stop button
        self.shutdown_requested = threading.Event()
        self.allowed_hosts: set[str] = set()
        self.page = PAGE.read_text()
        self.loading = False                      # the model is being loaded right now
        self.problem: str | None = None           # why the last try to load it failed, in words for the reader
        self.unloaded = False                     # the model was unloaded (by the owner, or for a run); the next message loads it again
        self._loader: threading.Thread | None = None
        self.job: runs.Job | None = None          # the run of the assistant or the coding agent that is going on, or the last one
        self.run_server = runs.default_server     # what starts a run's own model server (a test puts a stand-in here) ...
        self.run_box = rlm.Box                    # ... the box its code runs in ...
        self.box_ready = lockdown.ready           # ... what says whether that box can be used ...
        self.box_check = runs.box_check           # ... and the box's own test
        self.model_servers = model_servers        # the model servers on this machine, the chat's own among them (a test puts a stand-in here)
        self._box: dict | None = None             # what Docker last said about the box; asking takes a moment
        self._box_lock = threading.Lock()
        self._projects: projects.Projects | None = None
        self._projects_lock = threading.Lock()
        # what the model has read of a conversation, kept on disk if the owner says so (bonsai/readings.py)
        self.readings = readings.Readings(max_mb=float(cfg["chat"].get("readings_max_mb") or 0))
        if session is not None:
            self._give_readings(session)

    def _give_readings(self, session) -> None:
        """Tell a session where readings are kept, and under which model and adapter one is made."""
        server = self.model_server
        if not (hasattr(session, "readings") and hasattr(server, "model_path")):
            return                            # a stand-in in a test that knows nothing of them
        session.readings = self.readings
        session.made_under = lambda: readings.stamp(self.cfg, server.model_path(), server.adapter())

    def _session(self, name: str, *args):
        """Ask the session for something to do with readings; a stand-in that knows nothing of them says None."""
        act = getattr(self.session, name, None)
        return act(*args) if act else None

    @property
    def projects(self) -> projects.Projects:
        """The assistant's places (General and the projects), opened when they are first asked for."""
        with self._projects_lock:
            if self._projects is None:
                self._projects = projects.Projects(projects.path_of(config.app_dir()))
            return self._projects

    def close(self) -> None:
        with self._projects_lock:
            if self._projects is not None:
                self._projects.close()
                self._projects = None

    def state(self) -> dict:
        s = self.session
        messages: list[dict] = []
        if s is not None:
            messages = self.store.conversation_messages(s.conversation_id)
            stats = self.store.reply_stats(s.conversation_id)
            for m in messages:
                if m["id"] in stats:
                    m["stats"] = stats[m["id"]]
        system_tokens = s.system_tokens if s is not None else 0
        budget = self.cfg["budget"]
        in_window = [m for m in messages if m["in_window"]]
        return {
            "version": __version__,
            "model": os.path.basename(self.cfg["model"]["path"]),
            "conversation_id": s.conversation_id if s is not None else None,
            "archived": s is not None and self.store.is_archived(s.conversation_id),     # it was opened from the archive
            "title": self.store.title(s.conversation_id) if s is not None else None,     # the name it was given, if any
            "messages": messages,
            "context": {
                "window_tokens": system_tokens + sum(m["tokens"] for m in in_window),
                "system_tokens": system_tokens,
                "window_high": budget["window_high"],
                "window_low": budget["window_low"],
                "model_limit": self.cfg["server"]["context"],
                "reply_max": budget["reply_max"],
                "long_max": budget["long_max"],
                "messages_in_window": len(in_window),
                "messages_total": len(messages),
            },
            "store": {"messages": self.store.message_count(), "conversations": self.store.conversation_count(),
                      "path": str(config.db_path())},
            "generating": self.generating.locked(),
            "energy_available": self.meter is not None,
            "adapter": self.adapter_state(),
            "abliterated": self.abliterated_state(),
        }

    def adapter_state(self) -> dict:
        path = adapter_file(self.cfg)
        return {"available": path is not None, "on": bool(getattr(self.model_server, "adapter_on", False)),
                "name": os.path.basename(path) if path else None}

    def abliterated_state(self) -> dict:
        """The second model file the chat can be switched to: whether it is there, whether it is the one loaded, its name."""
        path = abliterated_file(self.cfg)
        shown = window.model_shown(self.cfg, path) if path else {}
        return {"available": path is not None, "on": bool(getattr(self.model_server, "abliterated", False)),
                "name": shown.get("name"), "detail": shown.get("detail"), "file": shown.get("file")}

    def set_abliterated(self, on: bool) -> None:
        """Reload with the abliterated model, or with the config's first again, then re-read the conversation.
        The adapter was trained for the first model and goes off with the other."""
        self.session.wait()
        self.model_server.set_model(on)
        self._session("lost")
        self.unloaded = False
        self.session.model = self.abliterated_state()["file"] if on else None
        if on:
            self.session.adapter = None
        self.session.warm_in_background()

    def set_adapter(self, on: bool) -> None:
        """Reload the model with or without the trained adapter, then re-read the conversation."""
        if on and getattr(self.model_server, "abliterated", False):
            raise ServerStartError("the adapter was trained for the default model; switch back to it first")
        self.session.wait()
        self.model_server.set_adapter(on)
        self._session("lost")
        self.unloaded = False
        self.session.adapter = self.adapter_state()["name"] if on else None
        self.session.warm_in_background()

    def live(self) -> dict:
        busy = self.generating.locked()
        if busy:
            # The model is at work, and may be held still at this very moment to cool down. Asking it
            # how it is would wait for that to end, and then call a busy model one that does not answer.
            sleeping, reachable = False, True
        else:
            try:
                sleeping, reachable = bool(self.model_server.client.props().get("is_sleeping")), True
            except Exception:  # noqa: BLE001 - any failure means the model server is not answering
                sleeping, reachable = False, False
        return {"generating": busy, "model_reachable": reachable, "model_sleeping": sleeping,
                "machine": self.meter.latest() if self.meter else None,
                "loading": self.loading, "problem": self.problem, "unloaded": self.unloaded and not reachable,
                # what the model has read, kept on disk: it is written while the page does nothing, so it is said here
                "reading": self.readings.used(),
                "run": self.job.state() if self.job else None}

    def running(self) -> bool:
        """True while a run of the assistant or the coding agent is going on. It has the one model there is room for."""
        return self.job is not None and self.job.running

    def model_elsewhere(self) -> str | None:
        """Why the window cannot use the model just now, or None if it can: another model server is running.

        Two copies of the model do not fit in this Mac's memory, and whatever runs on the first stops with an
        error; all that loads the model asks first (server.model_servers). The chat's own server is not
        counted, which the window shares with the terminal's chat. Nor is a run of the window's own: it
        unloads the chat's model before it starts (runs.py), and what may be done during one is said where
        `running` is asked."""
        if self.running():
            return None
        others = self.model_servers()
        if others:                       # asked only then: finding the chat's own takes a look at the processes
            mine = self.model_server.pid()
            others = [p for p in others if p != mine]
        return held_elsewhere(others) if others else None

    def box(self, ask_docker: bool = False) -> dict:
        """What is known about the box. Docker is asked the first time and when `ask_docker` says so."""
        if not ask_docker:
            if self._box is None:
                # Nothing is known yet. The page is not kept waiting for Docker: it is told so, and asks again.
                self._box = {**runs.box_state(ask_docker=False), "known": False}
                threading.Thread(target=self.box, args=(True,), daemon=True).start()
            return self._box
        with self._box_lock:
            try:
                self._box = runs.box_state()
            except Exception as e:  # noqa: BLE001 - Docker can fail in many ways; the window says which
                self._box = {**runs.box_state(ask_docker=False), "why": str(e)}
            return self._box

    # ------------------------------------------------------------------ the model: loading it and letting it go

    def needs(self) -> dict:
        """The two things bonsai runs on, and whether this machine has them."""
        path = self.cfg["model"]["path"]
        return {"model": os.path.isfile(path), "engine": shutil.which("llama-server") is not None,
                "model_path": window.tilde(path)}

    def load(self, new_conversation: bool = False, on_done=None) -> None:
        """Load the model and open a conversation, without making the caller wait for it.

        Until it is done there is no session, and the window says that the model is loading. If it
        fails, `problem` says why and the window offers to try again. A second call while one is at
        work does nothing."""
        if self.loading:
            return
        self.loading, self.problem = True, None

        def work() -> None:
            try:
                # while a run has the model, the chat's is not loaded next to it; the window offers to try again
                busy = AT_WORK if self.running() else self.model_elsewhere()
                if busy:
                    raise ServerStartError(busy)
                self.model_server.ensure()
                self.unloaded = False
                if self.session is None:
                    resume = None if new_conversation else self.store.conversation_to_resume(
                        self.cfg["chat"]["resume_within_minutes"])
                    session = Session(self.cfg, self.store, self.model_server.client, self.meter, conversation_id=resume)
                    adapter = self.adapter_state()
                    session.adapter = adapter["name"] if adapter["on"] else None
                    other = self.abliterated_state()
                    session.model = other["file"] if other["on"] else None
                    self.throttle = session.throttle = for_server(self.cfg, self.model_server, self.meter)
                    self.throttle.start()
                    self._give_readings(session)
                    self.readings.tidy(self.store.conversation_ids())
                    self.session = session
                else:
                    self._session("lost")     # loaded again after an unload: the server holds nothing
                self.session.warm_in_background()
            except Exception as e:  # noqa: BLE001 - whatever went wrong, the window has to be able to say it
                self.problem = str(e) or type(e).__name__
            finally:
                self.loading = False
                if on_done:
                    on_done(self.problem)

        self._loader = threading.Thread(target=work, daemon=True)
        self._loader.start()

    def unload(self) -> bool:
        """Stop the model server, which frees its memory. The next message starts it again. True if it is gone."""
        if self.session is not None:
            self.session.wait()
            self._session("keep")             # what the model has read goes to disk first, if that is kept
            self._session("lost")
        self.model_server.stop()
        client = self.model_server.client
        if client.healthy():
            # a server that an earlier run left behind and this one only uses
            stop_recorded_server(getattr(self.model_server, "name", "server"))
            deadline = time.monotonic() + 5
            while client.healthy() and time.monotonic() < deadline:
                time.sleep(0.2)
        self.unloaded = not client.healthy()
        return self.unloaded

    # ------------------------------------------------------------------ what the app's window starts from

    def conversations(self, limit: int = 200, archived: int = 200) -> dict:
        """The stored conversations for the window's list, newest first, and how many more there are;
        and the same for those in the archive. Each is cut at its own number, which the window raises
        to reach the older ones."""
        listed = self.store.conversations(limit)
        put_away = self.store.conversations(archived, archived=True)
        return {"list": listed, "more": max(0, self.store.conversations_in_use(archived=False) - len(listed)),
                "archive": {"list": put_away,
                            "more": max(0, self.store.conversations_in_use(archived=True) - len(put_away))}}

    def settings(self) -> dict:
        shown = window.settings_shown(self.cfg)
        state = self.state()
        shown["store"] = {**state["store"], "path": window.tilde(state["store"]["path"])}
        shown["reading"] = {**shown["reading"], **self.readings.used(), "path": window.tilde(self.readings.folder)}
        shown["system_tokens"] = state["context"]["system_tokens"]
        return shown

    def start(self) -> dict:
        """Everything the window is drawn from when it opens. The page carries it, so nothing has to be asked for first."""
        return {"token": self.token, "config": self.settings(), "state": self.state(), "live": self.live(),
                "conversations": self.conversations(), "needs": self.needs(), "uses": window.uses(self.cfg),
                "first": not self.cfg["app"].get("uses"), "runs": runs.everything(), "box": self.box(),
                "projects": self.projects.listed(),
                "run": {**self.job.shown, "events": len(self.job.events)} if self.running() else None}

    def change_setting(self, section: str, key: str, value) -> dict:
        """Change one setting in the config file. What can take effect while bonsai runs does so at once."""
        new = config.change(section, key, value)
        # Only this one setting is taken over, into the dictionaries the session and the model server hold.
        # Whatever else was changed in the file by hand since bonsai started waits for the next start, as before.
        self.cfg.setdefault(section, {})[key] = new[section][key]
        if section == "cooling" and self.throttle is not None:
            c = self.cfg["cooling"]
            self.throttle.burst_s, self.throttle.rest_ratio = c["burst_seconds"], c["rest"]
            self.throttle.max_temp, self.throttle.max_fan_rpm = c["max_temp"], c["max_fan_rpm"]
            self.throttle.max_hold_s = c["max_hold_seconds"]
        if (section, key) == ("chat", "keep_reading"):
            if new[section][key] == "on":
                self._session("keep_when_quiet")      # the conversation that is open is kept too, not only from its next reply
            else:
                self.readings.forget_all()    # not kept means nothing of it stays on the disk
                self._session("lost_readings")
        return self.settings()


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "bonsai"

        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

        # ------------------------------------------------------------------ helpers

        def _json(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in app.allowed_hosts

        def _token_ok(self) -> bool:
            return hmac.compare_digest(self.headers.get("X-Bonsai-Token", ""), app.token)

        def _body(self) -> dict | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if length < 0 or length > MAX_BODY:
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return None
            return body if isinstance(body, dict) else None

        # ------------------------------------------------------------------ routes

        def do_GET(self) -> None:  # noqa: N802 - name fixed by the base class
            if not self._host_ok():
                return self._json(403, {"error": "unexpected Host header"})
            url = urllib.parse.urlsplit(self.path)
            path = url.path
            if path == "/":
                return self._window() if window.available() else self._page()
            if path == "/classic":
                return self._page()
            if path == "/api/ping":
                return self._json(200, {"app": "bonsai", "version": __version__})
            if not path.startswith("/api/"):
                found = window.file(path[1:])         # one of the window's own files, or nothing
                if found is None:
                    return self._json(404, {"error": "not found"})
                return self._bytes(found[0], found[1])
            if not self._token_ok():
                return self._json(403, {"error": "missing or wrong token"})
            if path == "/api/state":
                return self._json(200, app.state())
            if path == "/api/live":
                return self._json(200, app.live())
            if path == "/api/start":
                return self._json(200, app.start())
            asked = urllib.parse.parse_qs(url.query)
            if path == "/api/conversations":
                def upto(name: str) -> int:
                    said = (asked.get(name) or [""])[0]
                    return min(max(int(said), 1), 5000) if said.isdigit() else 200
                return self._json(200, app.conversations(upto("limit"), upto("archived")))
            if path == "/api/search":
                return self._json(200, app.store.search((asked.get("q") or [""])[0][:200]))
            if path == "/api/runs":
                return self._json(200, runs.everything())
            if path == "/api/projects":
                return self._json(200, app.projects.listed())
            if path == "/api/run":
                try:
                    return self._json(200, runs.one((asked.get("id") or [""])[0]))
                except runs.Refused as e:
                    return self._json(e.status, {"error": str(e)})
            if path == "/api/run/events":
                after = (asked.get("after") or ["0"])[0]
                return self._lines(app.job.read(int(after) if after.isdigit() else 0)) if app.job else self._json(
                    404, {"error": "no run is going on"})
            if path == "/api/box":
                return self._json(200, app.box(ask_docker=True))
            if path == "/api/log":
                try:
                    text = "".join(open(config.server_log_path(), errors="replace").readlines()[-200:])
                except OSError:
                    text = ""
                return self._json(200, {"text": text, "path": window.tilde(config.server_log_path())})
            return self._json(404, {"error": "not found"})

        def _lines(self, events) -> None:
            """Send events as they come, one line of JSON each. If the page goes away, what made them goes on."""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                for event in events:
                    self.wfile.write((json.dumps(event) + "\n").encode())
                    self.wfile.flush()
            except OSError:
                pass

        def _bytes(self, data: bytes, kind: str, policy: str | None = None) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if policy:
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", policy)
            self.end_headers()
            self.wfile.write(data)

        def _window(self) -> None:
            """The app's window, with what it starts from written into it."""
            try:
                html = window.page(app.start(), window.theme(app.cfg))
            except (OSError, RuntimeError):
                return self._page()                   # the window's files are not as expected: the page before it
            self._bytes(html, "text/html; charset=utf-8", window.POLICY)

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok():
                return self._json(403, {"error": "unexpected Host header"})
            if not self._token_ok():
                return self._json(403, {"error": "missing or wrong token"})
            body = self._body()
            if body is None:
                return self._json(400, {"error": "the request body must be a small JSON object"})
            path = self.path.split("?", 1)[0]
            if path == "/api/send":
                return self._send(body)
            if path == "/api/stop":
                app.stop_requested.set()
                if app.running():
                    app.job.stop.set()
                return self._json(200, {"ok": True})
            if path == "/api/quit":
                app.shutdown_requested.set()
                return self._json(200, {"ok": True})
            if path == "/api/load":
                app.load()                            # does nothing while a load is already going on
                return self._json(200, app.live())
            if path == "/api/setting":
                try:
                    return self._json(200, {"config": app.change_setting(str(body.get("section")), str(body.get("key")),
                                                                         body.get("value")),
                                            "uses": window.uses(app.cfg)})
                except config.NotChanged as e:
                    return self._json(400, {"error": str(e)[0].upper() + str(e)[1:] + "."})
                except OSError as e:
                    return self._json(500, {"error": f"The settings file could not be written: {e}"})
            if path in ("/api/adapter", "/api/model", "/api/new", "/api/reset", "/api/open", "/api/delete", "/api/archive", "/api/unload"):
                return self._while_idle(path, body)
            if path in ("/api/run", "/api/apply", "/api/source", "/api/choose", "/api/save-code"):
                return self._run(path, body)
            if path in ("/api/project", "/api/attach", "/api/detach"):
                return self._places(path, body)
            if path in ("/api/box/check", "/api/box/setup", "/api/docker/start"):
                return self._box(path)
            if path == "/api/reveal":
                return self._reveal(body)
            if path == "/api/rename":
                # A name for a conversation. It changes nothing the model reads, so it can be given at any time.
                if not isinstance(body.get("id"), int) or isinstance(body.get("id"), bool) or not isinstance(body.get("title"), str):
                    return self._json(400, {"error": "say which conversation, by its number, and its title"})
                if not app.store.has_conversation(body["id"]):
                    return self._json(404, {"error": "there is no such conversation"})
                app.store.set_title(body["id"], body["title"])
                return self._json(200, {"title": app.store.title(body["id"])})
            return self._json(404, {"error": "not found"})

        def _run(self, path: str, body: dict) -> None:
            """A run of the assistant or the coding agent: starting one, naming what it is about, writing its changes."""
            mode = body.get("mode") if body.get("mode") in runs.MODES else "ask"
            try:
                if path == "/api/run":
                    elsewhere = app.model_elsewhere()
                    if elsewhere:            # the other run's server would be taken for this one's, or stopped as one left behind
                        return self._json(409, {"error": elsewhere})
                    job = runs.start(app, body)
                    return self._json(200, {"id": job.shown["id"], "run": job.shown})
                if path == "/api/apply":
                    return self._json(200, {"applied": runs.apply(str(body.get("id") or ""))})
                if path == "/api/save-code":
                    saved = runs.save_code(body.get("text"), body.get("lang"))
                    return self._json(200, {"saved": saved} if saved else {"cancelled": True})
                if path == "/api/choose":
                    picked = runs.choose("folder" if mode == "code" or body.get("kind") == "folder" else "file",
                                         "Choose the project's folder" if mode == "code" else
                                         "Choose a folder to ask about" if body.get("kind") == "folder" else "Choose a file to ask about")
                    if picked is None:
                        return self._json(200, {"cancelled": True})
                    return self._json(200, {"source": runs.source(picked, mode)})
                return self._json(200, {"source": runs.source(str(body.get("path") or ""), mode)})
            except runs.Refused as e:
                said = str(e)
                return self._json(e.status, {"error": said[0].upper() + said[1:], "problems": e.problems})
            except ask.Unreadable as e:
                said = str(e)
                return self._json(400, {"error": said[0].upper() + said[1:]})

        def _places(self, path: str, body: dict) -> None:
            """The assistant's places: making and changing a project, attaching a file or folder, taking one away.
            Each answers with General and every project as they now are."""
            places = app.projects
            try:
                made = None
                if path == "/api/project":
                    do = body.get("do")
                    if do == "create":
                        made = places.create(body.get("name"))
                    elif do == "rename":
                        places.rename(body.get("id"), body.get("name"))
                    elif do == "note":
                        places.set_note(body.get("id"), body.get("note"))
                    elif do == "general":
                        places.use_in_general(body.get("id"), body.get("on"))
                    elif do == "delete":
                        places.delete(body.get("id"))
                    else:
                        return self._json(400, {"error": "Say what to do: create, rename, note, general or delete."})
                elif path == "/api/attach":
                    target = body.get("path")
                    if target is None:                # chosen in the Mac's own dialog, which bonsai opens
                        places.place(body.get("scope"))
                        folder = body.get("kind") == "folder"
                        target = runs.choose("folder" if folder else "file",
                                             "Choose a folder to attach" if folder else "Choose a file to attach")
                        if target is None:
                            return self._json(200, {**places.listed(), "cancelled": True})
                    places.attach(body.get("scope"), target)
                else:
                    places.detach(body.get("scope"), body.get("id"))
                return self._json(200, {**places.listed(), "made": made})
            except (projects.Refused, runs.Refused, ask.Unreadable) as e:
                said = str(e)
                return self._json(400, {"error": said[0].upper() + said[1:]})

        def _box(self, path: str) -> None:
            """The box: its own test, building its image, and starting Docker. Each can take a while."""
            if app.running():
                return self._json(409, {"error": "a run is using the box; wait until it ends"})
            if path == "/api/box/check":
                def events():
                    found: list[dict] = []
                    seen = threading.Condition()
                    state = {"done": False, "error": None}

                    def note(check) -> None:
                        with seen:
                            found.append({"type": "check", "i": len(found), "name": check.name, "ok": check.ok, "detail": check.detail})
                            seen.notify_all()

                    def work() -> None:
                        try:
                            app.box_check(note)
                        except Exception as e:  # noqa: BLE001 - Docker can fail in many ways; the window says which
                            state["error"] = str(e)
                        with seen:
                            state["done"] = True
                            seen.notify_all()

                    threading.Thread(target=work, daemon=True).start()
                    at = 0
                    while True:
                        with seen:
                            while at >= len(found) and not state["done"]:
                                seen.wait(timeout=1.0)
                            batch, at = found[at:], len(found)
                            done = state["done"] and at >= len(found)
                        yield from batch
                        if done:
                            break
                    if state["error"]:
                        yield {"type": "error", "message": state["error"]}
                    yield {"type": "done", "box": app.box(ask_docker=True)}
                return self._lines(events())
            try:
                if path == "/api/box/setup":
                    lockdown.build_image()
                else:
                    subprocess.run([lockdown.docker(), "desktop", "start"], capture_output=True, timeout=180)
            except (lockdown.DockerError, OSError) as e:
                return self._json(500, {"error": str(e)})
            except Exception as e:  # noqa: BLE001 - a start that timed out, a build that was interrupted
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            return self._json(200, app.box(ask_docker=True))

        def _reveal(self, body: dict) -> None:
            """Show one of bonsai's own files in the Finder, or open the settings file. The page names it; it never gives a path."""
            what = body.get("what")
            try:
                if what == "run":
                    _, target = runs.saved_path(str(body.get("id") or ""))
                elif what == "folder":
                    record = json.loads(runs.saved_path(str(body.get("id") or ""))[1].read_text())
                    if not (record.get("folder") or record.get("path")):      # a question asked in a place: there is no one folder
                        raise KeyError("folder")
                    target = Path(str(record.get("folder") or record.get("path")))
                else:
                    target = {"db": config.db_path(), "model": Path(app.cfg["model"]["path"]), "config": config.config_path(),
                              "log": config.server_log_path()}[what]
            except (KeyError, OSError, ValueError, runs.Refused):
                return self._json(404, {"error": "there is nothing of that name to show"})
            if not target.exists():
                return self._json(404, {"error": f"{window.tilde(target)} is not there"})
            subprocess.run(["open", "-t", str(target)] if what == "config" else ["open", str(target)] if what == "folder"
                           else ["open", "-R", str(target)], capture_output=True, timeout=20)
            return self._json(200, {"ok": True})

        def _while_idle(self, path: str, body: dict) -> None:
            """What may only be done while no reply is being written: it changes what the model holds or reads next."""
            if path == "/api/adapter" and not isinstance(body.get("on"), bool):
                return self._json(400, {"error": "say on: true or on: false"})
            if path == "/api/model" and not isinstance(body.get("abliterated"), bool):
                return self._json(400, {"error": "say abliterated: true or abliterated: false"})
            if path in ("/api/open", "/api/delete", "/api/archive") and (not isinstance(body.get("id"), int) or isinstance(body.get("id"), bool)):
                return self._json(400, {"error": "say which conversation, by its number"})
            if path == "/api/archive" and not isinstance(body.get("on"), bool):
                return self._json(400, {"error": "say on: true or on: false"})
            if app.session is None and path != "/api/unload":
                return self._json(409, {"error": "the model is not loaded yet"})
            if app.running() and path in ("/api/adapter", "/api/model", "/api/unload", "/api/reset"):
                return self._json(409, {"error": "a run is going on; stop it first"})
            # Another bonsai has the model for a run, and nothing here may load the chat's next to it. A switch
            # starts the chat's server again. The rest read the conversation into the chat's server if it is up,
            # and one that let its model go while idle loads it again for that. Unloading only frees memory.
            elsewhere = None if path == "/api/unload" else app.model_elsewhere()
            if elsewhere and (path in ("/api/adapter", "/api/model") or app.model_server.client.healthy()):
                return self._json(409, {"error": elsewhere})
            if not app.generating.acquire(blocking=False):
                return self._json(409, {"error": "a reply is being generated; stop it first"})
            answer = None
            try:
                if path == "/api/unload":
                    app.unload()
                    answer = app.live
                    return None
                if path == "/api/adapter":
                    app.set_adapter(body["on"])
                elif path == "/api/model":
                    app.set_abliterated(body["abliterated"])
                elif path == "/api/open":
                    if not app.store.has_conversation(body["id"]):
                        return self._json(404, {"error": "there is no such conversation"})
                    app.session.open(body["id"])
                    app.session.warm_in_background()
                elif path == "/api/archive":
                    # into the archive or back to the list; the one that is open is followed by a new, empty one
                    if not app.store.has_conversation(body["id"]):
                        return self._json(404, {"error": "there is no such conversation"})
                    app.store.set_archived(body["id"], body["on"])
                    if body["on"] and body["id"] == app.session.conversation_id:
                        app.session.new_conversation()
                        app.session.warm_in_background()
                elif path == "/api/delete":
                    # one conversation, with its text; the one that is open is followed by a new, empty one
                    if not app.store.has_conversation(body["id"]):
                        return self._json(404, {"error": "there is no such conversation"})
                    app.session.wait()
                    app.store.erase_conversation(body["id"])
                    app.readings.forget(body["id"])          # what the model had read of it goes with its text
                    if body["id"] == app.session.conversation_id:
                        app.session.new_conversation()
                        app.session.warm_in_background()
                else:
                    app.session.wait()
                    if path == "/api/reset":
                        app.store.erase_all()
                        app.readings.forget_all()
                        app._session("lost_readings")
                    # a conversation with nothing in it yet is the new one already
                    if path == "/api/reset" or app.store.message_count(app.session.conversation_id):
                        app.session.new_conversation()
                    app.session.warm_in_background()
                answer = app.state
                return None
            except (ServerError, ServerStartError) as e:
                answer = None
                return self._json(500, {"error": f"Model server problem: {e}"})
            finally:
                app.generating.release()
                if answer is not None:                # said once the lock is free, so that it does not read as busy
                    self._json(200, answer())

        def _page(self) -> None:
            nonce = secrets.token_urlsafe(16)
            html = app.page.replace("__TOKEN__", app.token).replace("__NONCE__", nonce).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            # nothing loads from anywhere else, and only the page's own script and style run
            self.send_header("Content-Security-Policy",
                             f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                             "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(html)

        def _send(self, body: dict) -> None:
            text = body.get("text")
            if not isinstance(text, str) or not text.strip():
                return self._json(400, {"error": "empty message"})
            think = bool(body.get("think"))
            long = bool(body.get("long")) and not think
            if app.session is None:
                return self._json(409, {"error": "the model is not loaded yet"})
            if app.running():
                return self._json(409, {"error": AT_WORK})
            elsewhere = app.model_elsewhere()
            if elsewhere:
                return self._json(409, {"error": elsewhere})
            if not app.generating.acquire(blocking=False):
                return self._json(409, {"error": "a reply is already being generated"})
            try:
                app.stop_requested.clear()
                if app.store.is_archived(app.session.conversation_id):       # written in again: it is back in the list
                    app.store.set_archived(app.session.conversation_id, False)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                gone = False  # the browser went away

                def emit(event: dict) -> None:
                    nonlocal gone
                    if gone:
                        return
                    try:
                        self.wfile.write((json.dumps(event) + "\n").encode())
                        self.wfile.flush()
                    except OSError:
                        gone = True

                def check() -> None:
                    # raised inside the model client's read loop, which treats it as "stop now"
                    if gone or app.stop_requested.is_set():
                        raise KeyboardInterrupt

                def on_text(piece: str) -> None:
                    check()
                    emit({"type": "text", "piece": piece})
                    check()

                def on_reasoning(piece: str) -> None:
                    check()
                    emit({"type": "reasoning", "piece": piece})
                    check()

                try:
                    client = app.model_server.client
                    # The model may be gone: unloaded, not answering, or let go while idle. Then the server holds
                    # nothing of the conversation, which is read again, or taken back from disk if its reading is kept.
                    away = "down" if not client.healthy() else "asleep" if client.sleeping() else None
                    kept = bool(away and app._session("kept"))
                    if away == "down":
                        emit({"type": "notice", "message":
                              "The model server was not answering, so it is being restarted." if not app.unloaded
                              else "Loading the model again, with what it had read of the conversation." if kept
                              else "Loading the model again and re-reading the conversation."})
                        app.model_server.ensure()
                        app.unloaded = False
                    elif away == "asleep":
                        emit({"type": "notice", "message": "The model was unloaded while idle. Reloading it, with what it "
                                                           "had read of the conversation." if kept else
                                                           "The model was unloaded while idle. Reloading it and "
                                                           "re-reading the conversation."})
                    back = None
                    before = app._session("window_tokens") or 0          # what there is to read again, the new message aside
                    if away:
                        app._session("lost")
                        back = app._session("restore")
                    result = app.session.send(
                        text.strip("\n"), think=think, on_text=on_text, on_reasoning=on_reasoning, long=long,
                        on_notice=lambda note: emit({"type": "notice", "message": note[0].upper() + note[1:] + "."}))
                    done = {"type": "done", "stop": result.stop, "state": app.state()}
                    stats = result.stats or {}
                    read = stats.get("read_tokens") or 0
                    if (away and back is None and min(before, read) >= OFFER_FROM_TOKENS
                            and app.cfg["chat"].get("keep_reading") == "ask"):
                        # The wait that a kept reading would have spared: the part of the reading that was the
                        # conversation as it stood. The window asks, and the answer is a setting.
                        again = min(before + app.session.system_tokens, read)
                        done["offer"] = {"read_tokens": again,
                                         "seconds": round((stats.get("read_ms") or 0) / 1000 * again / read, 1)}
                    emit(done)
                except MessageTooLong as e:
                    emit({"type": "error", "message": str(e)[0].upper() + str(e)[1:] + "."})
                except (ServerError, ServerStartError) as e:
                    emit({"type": "error", "message": f"Model server problem: {e}"})
            finally:
                app.generating.release()

    return Handler


def running_instance(host: str, port: int) -> bool:
    """True if a bonsai page is already being served on this port."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/ping", timeout=1.5) as r:
            return json.loads(r.read()).get("app") == "bonsai"
    except (OSError, ValueError, urllib.error.URLError):
        return False


def serve(app: App, host: str = "127.0.0.1", port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """Start answering requests for `app` in the background: (the server, the address of its page)."""
    try:
        httpd = ThreadingHTTPServer((host, port), make_handler(app))
    except OSError:
        # the port is taken by something else: let the system pick a free one
        httpd = ThreadingHTTPServer((host, 0), make_handler(app))
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    app.allowed_hosts = {f"{host}:{port}", f"localhost:{port}"}
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://{host}:{port}/"


def run(new_conversation: bool = False, open_browser: bool | None = None, port: int | None = None,
        adapter: bool | None = None, abliterated: bool = False) -> int:
    cfg = config.load()
    host = "127.0.0.1"
    port = port if port is not None else int(cfg["web"]["port"])
    open_browser = bool(cfg["web"]["open_browser"]) if open_browser is None else open_browser

    if running_instance(host, port):
        url = f"http://{host}:{port}/"
        print(f"bonsai is already running at {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        return 0

    if abliterated and not abliterated_file(cfg):
        print(f"no model file at {cfg['model'].get('abliterated') or '(not set in the config)'}; using the default model")
        abliterated = False
    adapter, missing = adapter_at_start(cfg, adapter, abliterated)    # None: as the config says, which is on
    if missing:
        print(missing)
    cfg["server"]["slot_save_path"] = str(readings.Readings().ready())    # where the server may write what it has read
    model_server = Server(cfg, adapter_on=adapter)
    model_server.abliterated = abliterated
    meter = store = httpd = app = None
    try:
        store = Store(config.db_path())
        if cfg["chat"]["measure_energy"]:
            meter = EnergyMeter()
            if not meter.start():
                meter = None
        # The page is served before the model is there: it shows that the model is loading, and on a
        # machine that lacks the model file or llama-server it says so and stays to be read.
        app = App(cfg, model_server, store, None, meter)
        httpd, url = serve(app, host, port)
        print(f"bonsai is running at {url}", flush=True)
        print("Ctrl-C here, or Shut down in the window, stops it.", flush=True)
        print("loading the model" + (" with the trained adapter" if adapter else "") + " ...", flush=True)
        app.load(new_conversation=new_conversation, on_done=lambda problem: print(
            f"{problem}\nThe window says what is missing." if problem else "the model is loaded", flush=True))
        if open_browser:
            webbrowser.open(url)
        try:
            while not app.shutdown_requested.wait(0.5):
                pass
        except KeyboardInterrupt:
            print()
        # stop a reply or a run in progress and let it finish writing to the store before closing anything
        app.stop_requested.set()
        if app.generating.acquire(timeout=15):
            app.generating.release()
        if app.running():
            app.job.stop.set()
            deadline = time.monotonic() + 30
            while app.running() and time.monotonic() < deadline:
                time.sleep(0.2)
        return 0
    finally:
        if httpd:
            httpd.shutdown()
            httpd.server_close()
        if app and app.session:
            app.session.wait()
            try:
                app._session("keep")          # bonsai ends: what the model has read is kept for the next start, if that is wanted
            except Exception:  # noqa: BLE001 - ending must not fail over it
                pass
        if app and app.throttle:
            app.throttle.close()
        if meter:
            meter.stop()
        if store:
            store.close()
        if app:
            app.close()
        model_server.stop()
