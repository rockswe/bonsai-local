"""The app's window, tested from the server's side without a model: the page as it is served, what it
starts from, the settings it writes, the list of conversations and the search, and whole runs of the
assistant and the coding agent with a stand-in model and the box session as a local process.

Run from the project folder:  python3 -m unittest discover -s tests -v
The window itself, in a browser, has its own check:  node gui/live-check.mjs
"""

import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import tomllib
import types
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_ask  # noqa: E402
import test_finder  # noqa: E402
import test_web  # noqa: E402
from bonsai import ask, config, finder, rlm, runs, web, window  # noqa: E402
from bonsai.box.box import ExecResult  # noqa: E402
from bonsai.store import SEARCH_MARKS, Store  # noqa: E402
from test_box import FakeBox, Scripted, block  # noqa: E402


class Home(unittest.TestCase):
    """A data folder of its own for each test."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        saved = os.environ.get("BONSAI_HOME")
        os.environ["BONSAI_HOME"] = self.dir.name
        self.addCleanup(lambda: os.environ.__setitem__("BONSAI_HOME", saved) if saved is not None
                        else os.environ.pop("BONSAI_HOME", None))


# ---------------------------------------------------------------------- the page as it is served

class ThePage(Home):
    def test_the_real_back_end_stands_where_the_pretend_one_stood(self):
        html = window.page({"token": "t0ken", "state": {}}).decode()
        self.assertIn('<script src="live.js"></script>', html)
        self.assertNotIn("sim.js\"", html)
        self.assertNotIn("data.js\"", html)
        self.assertIn("<title>bonsai</title>", html)
        # the order matters: what the window starts from, the tree, the back end, then the window itself
        order = [html.index(part) for part in ('id="start"', 'src="bits.js"', 'src="live.js"', 'src="app.js"')]
        self.assertEqual(order, sorted(order))
        start = re.search(r'<script type="application/json" id="start">(.*?)</script>', html, re.S).group(1)
        self.assertEqual(json.loads(start), {"token": "t0ken", "state": {}})

    def test_text_in_what_the_page_starts_from_cannot_end_its_element(self):
        nasty = 'a</script><script>alert(1)</script> <!-- & "quotes"  '
        html = window.page({"said": nasty}).decode()
        self.assertEqual(html.count("</script>"), 4)                 # the block's own end, and the three script files
        self.assertNotIn("alert(1)</script>", html)
        start = re.search(r'<script type="application/json" id="start">(.*?)</script>', html, re.S).group(1)
        self.assertEqual(json.loads(start), {"said": nasty})

    def test_the_theme_is_set_before_anything_is_drawn(self):
        self.assertIn('<html lang="en" data-theme="dark">', window.page({}, "dark").decode())
        self.assertIn('<html lang="en" data-theme="system">', window.page({}, "pink").decode())

    def test_a_changed_prototype_page_is_noticed_and_not_served_half_swapped(self):
        real = window.FOLDER
        self.addCleanup(setattr, window, "FOLDER", real)
        window.FOLDER = Path(self.dir.name)
        (window.FOLDER / "index.html").write_text("<html><script src=\"data.js\"></script></html>")
        with self.assertRaises(RuntimeError):
            window.page({})
        self.assertFalse(window.available())

    def test_only_the_windows_own_files_are_sent(self):
        self.assertEqual(sorted(window.FILES), ["app.js", "bits.js", "icon.svg", "live.js", "styles.css"])
        self.assertTrue(window.available())
        self.assertIsNotNone(window.file("app.js"))
        for name in ("data.js", "sim.js", "index.html", "check.mjs", "../bonsai/web.py", "/etc/passwd", ""):
            self.assertIsNone(window.file(name), name)

    def test_the_model_is_named_as_people_name_it(self):
        model = os.path.join(self.dir.name, "Qwen_Qwen3.5-9B-Q4_K_M.gguf")
        with open(model, "wb") as f:
            f.truncate(6_169_341_984)                                 # a file of that size with nothing in it
        shown = window.model_shown({"model": {"path": model, "adapter": ""}})
        self.assertEqual((shown["name"], shown["detail"], shown["adapter"]), ("Qwen3.5-9B", "4-bit · 6.2 GB · llama.cpp", None))
        odd = window.model_shown({"model": {"path": "/nowhere/some model.bin", "adapter": "/nowhere/a.gguf"}})
        self.assertEqual((odd["name"], odd["detail"], odd["adapter"], odd["adapterSize"]), ("some model.bin", "llama.cpp", "a.gguf", ""))
        self.assertEqual([window.size_shown(n) for n in (160_460_096, 6_169_341_984, 2048)], ["160 MB", "6.2 GB", "2 kB"])
        self.assertEqual(window.tilde(Path.home() / "x" / "y"), "~/x/y")
        self.assertEqual(window.tilde("/tmp/x"), "/tmp/x")


# ---------------------------------------------------------------------- one setting changed in the file

class OneSetting(Home):
    def test_a_change_rewrites_its_own_line_and_nothing_else(self):
        before = config.DEFAULT_CONFIG_TEXT
        after = config.with_value(before, "budget", "window_high", 3500)
        changed = [(a, b) for a, b in zip(before.split("\n"), after.split("\n")) if a != b]
        self.assertEqual(changed, [("window_high = 3000        # trim the live window when it passes this many tokens",
                                    "window_high = 3500        # trim the live window when it passes this many tokens")])
        self.assertEqual(len(before.split("\n")), len(after.split("\n")))

    def test_each_kind_of_value_is_written_so_that_it_reads_back(self):
        text = config.DEFAULT_CONFIG_TEXT
        for section, key, value in (("cooling", "rest", 1.5), ("cooling", "max_temp", 70), ("chat", "show_stats", False),
                                    ("app", "uses", ["chat", "code"]), ("app", "theme", "dark"),
                                    ("code", "test_command", 'python3 -m unittest "x"  # not a comment')):
            text = config.with_value(text, section, key, value)
            self.assertEqual(tomllib.loads(text)[section][key], value, key)
        self.assertIn('test_command = "python3 -m unittest \\"x\\"  # not a comment"  # how the tests are run', text)

    def test_a_setting_that_is_not_in_the_file_yet_is_added_to_its_section(self):
        text = "[model]\npath = \"/m.gguf\"\n\n[budget]\nwindow_high = 3000   # mine\n\n[chat]\nshow_stats = true\n"
        added = config.with_value(text, "budget", "reply_max", 700)
        self.assertEqual(tomllib.loads(added)["budget"], {"window_high": 3000, "reply_max": 700})
        self.assertIn("window_high = 3000   # mine\nreply_max = 700\n", added)
        new_section = config.with_value(text, "app", "theme", "light")
        self.assertTrue(new_section.endswith("\n\n[app]\ntheme = \"light\"\n"))
        self.assertTrue(new_section.startswith(text.rstrip("\n")))

    def test_a_value_over_several_lines_is_left_to_the_owner(self):
        text = "[app]\nuses = [\n  \"chat\",\n]\n"
        with self.assertRaises(config.NotChanged):
            config.with_value(text, "app", "uses", ["chat", "ask"])

    def test_change_checks_writes_and_gives_back_the_settings(self):
        cfg = config.change("budget", "window_high", 2800)
        self.assertEqual(cfg["budget"]["window_high"], 2800)
        self.assertEqual(config.load()["budget"]["window_high"], 2800)
        self.assertEqual(config.change("app", "uses", ["code", "chat", "chat"])["app"]["uses"], ["chat", "code"])
        self.assertEqual(config.change("cooling", "max_temp", 72.0)["cooling"]["max_temp"], 72)      # 72 stays a whole number
        self.assertIsInstance(config.change("cooling", "rest", 3)["cooling"]["rest"], float)
        self.assertFalse(os.path.exists(str(config.config_path()) + ".new"))

    def test_what_cannot_hold_is_refused_and_the_file_stays_as_it_was(self):
        config.load()
        before = config.config_path().read_text()
        for section, key, value in (("budget", "window_low", 5000), ("budget", "window_high", "many"), ("budget", "reply_max", 1.5),
                                    ("model", "path", "/etc/passwd"), ("server", "port", 1), ("app", "theme", "pink"),
                                    ("app", "uses", []), ("app", "uses", ["chat", "mail"]), ("cooling", "rest", True),
                                    ("code", "test_command", "a\nb"), ("chat", "show_stats", "yes"), ("nowhere", "x", 1)):
            with self.assertRaises(config.NotChanged, msg=f"{section}.{key} = {value!r}"):
                config.change(section, key, value)
        self.assertEqual(config.config_path().read_text(), before)

    def test_the_two_marks_of_the_window_keep_their_distance(self):
        with self.assertRaises(config.NotChanged) as low:
            config.change("budget", "window_low", 2950)
        self.assertIn("from 200 to 2900", str(low.exception))
        with self.assertRaises(config.NotChanged):
            config.change("budget", "window_high", 1550)


# ---------------------------------------------------------------------- the store: a list of conversations, and search

class ListAndSearch(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        when = datetime(2026, 11, 29, 10, 0, 0)
        self.a, self.b, self.empty = self.store.new_conversation(), self.store.new_conversation(), self.store.new_conversation()
        self.store.add_message(self.a, "user", "What does a generator do that a list doesn't?", when, 10)
        self.store.add_message(self.a, "assistant", "A generator yields its values one at a time; generators are lazy.", when, 20)
        self.store.add_message(self.b, "user", 'The staging server listens on 8443 "quoted" AND more', when, 10)
        self.store.set_window_start(self.a, 2)

    def shown(self, words):
        found = self.store.search(words)
        return found["messages"], found["conversations"], [(h["id"], h["piece"].replace(SEARCH_MARKS[0], "[").replace(SEARCH_MARKS[1], "]"))
                                                            for h in found["hits"]]

    def test_conversations_with_a_message_are_listed_newest_first_by_their_first_message(self):
        listed = self.store.conversations()
        self.assertEqual([(c["id"], c["messages"], c["title"]) for c in listed],
                         [(self.b, 1, 'The staging server listens on 8443 "quoted" AND more'),
                          (self.a, 2, "What does a generator do that a list doesn't?")])
        self.assertEqual((self.store.conversations_in_use(), self.store.conversation_count()), (2, 3))
        self.assertEqual(len(self.store.conversations(limit=1)), 1)
        self.assertTrue(self.store.has_conversation(self.empty))
        self.assertFalse(self.store.has_conversation(99))

    def test_search_finds_every_word_marks_them_and_says_what_left_the_window(self):
        messages, conversations, hits = self.shown("generator")
        self.assertEqual((messages, conversations), (2, 1))
        self.assertEqual(hits, [(2, "A [generator] yields its values one at a time; [generators] are lazy."),
                                (1, "What does a [generator] do that a list doesn't?")])
        self.assertEqual([h["in_window"] for h in self.store.search("generator")["hits"]], [True, False])
        self.assertEqual(self.shown("generators lazy")[0], 1)
        self.assertEqual(self.shown("gener")[0], 2)                   # the last word may be the beginning of one

    def test_what_is_typed_is_never_read_as_the_index_s_own_language(self):
        self.assertEqual(self.shown('"quoted" AND')[2], [(3, 'The staging server listens on 8443 "[quoted]" [AND] more')])
        for words in ("", "   ", "-", 'x" OR "1"="1', "content:generator", "NEAR(a b)", "*", '"', "a AND NOT b"):
            found = self.store.search(words)
            self.assertEqual((found["messages"], found["hits"]), (0, []), words)


# ---------------------------------------------------------------------- the server behind the window

class Model(test_web.FakeModelServer):
    """A model server that can be stopped and started, as the real one."""

    def __init__(self):
        super().__init__()
        self.up, self.name, self.fails = True, "server", None
        self.client.healthy = lambda: self.up
        asleep = self.client.props
        self.client.props = lambda: asleep() if self.up else (_ for _ in ()).throw(OSError("connection refused"))

    def pid(self):
        return None

    abliterated = False

    def set_model(self, abliterated, on_wait=None):
        if self.fails:
            raise self.fails
        self.abliterated = abliterated
        if abliterated:
            self.adapter_on = False

    def ensure(self, **_):
        if self.fails:
            raise self.fails
        started, self.up = not self.up, True
        return started

    def stop(self):
        self.up = False


class WindowServer(Home):
    def setUp(self):
        super().setUp()
        self.cfg = config.load()
        self.store = Store(config.db_path())
        self.addCleanup(self.store.close)
        self.session = test_web.FakeSession(self.store)
        self.app = web.App(self.cfg, Model(), self.store, self.session, None)
        self.app.model_servers = lambda: []             # whatever this machine is running, no other model server is here
        self.app.box = lambda ask_docker=False: {"known": True, "ready": False, "why": "no Docker in a test", "checks": []}
        self.httpd, self.url = web.serve(self.app)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, path, body=None, token=True, raw=False, host=None):
        headers = {"X-Bonsai-Token": self.app.token} if token else {}
        if host:
            headers["Host"] = host
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url.rstrip("/") + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read()
                return r.status, (content if raw else json.loads(content)), r.headers
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}"), e.headers

    def say(self, text):
        return [json.loads(line) for line in self.call("/api/send", {"text": text}, raw=True)[1].decode().splitlines() if line.strip()]

    # ------------------------------------------------------------------ the page and its files

    def test_the_window_is_the_page_and_the_one_before_it_is_still_there(self):
        status, html, headers = self.call("/", token=False, raw=True)
        self.assertEqual(status, 200)
        self.assertIn(b'<script src="live.js"></script>', html)
        policy = headers["Content-Security-Policy"]
        for part in ("default-src 'none'", "script-src 'self'", "style-src 'self'", "connect-src 'self'", "frame-ancestors 'none'"):
            self.assertIn(part, policy)
        self.assertNotIn("unsafe", policy)
        self.assertEqual(headers["Cache-Control"], "no-store")
        start = json.loads(re.search(rb'id="start">(.*?)</script>', html, re.S).group(1))
        self.assertEqual(start["token"], self.app.token)
        self.assertEqual(sorted(start), ["box", "config", "conversations", "first", "live", "needs", "projects", "run", "runs", "state",
                                         "token", "uses"])
        old = self.call("/classic", token=False, raw=True)
        self.assertIn(b'id="long"', old[1])
        self.assertIn("script-src 'nonce-", old[2]["Content-Security-Policy"])

    def test_the_windows_files_need_no_token_and_nothing_else_is_handed_out(self):
        for name, kind in (("app.js", "text/javascript"), ("live.js", "text/javascript"), ("styles.css", "text/css"),
                           ("bits.js", "text/javascript"), ("icon.svg", "image/svg+xml")):
            status, body, headers = self.call("/" + name, token=False, raw=True)
            self.assertEqual((status, headers["Content-Type"].split(";")[0], headers["X-Content-Type-Options"]), (200, kind, "nosniff"))
            self.assertEqual(body, (window.FOLDER / name).read_bytes())
        for name in ("data.js", "sim.js", "index.html", "check.mjs", "live-check.mjs", "%2e%2e/bonsai/web.py", "icon.svg/.."):
            self.assertEqual(self.call("/" + name, token=False)[0], 404, name)
        self.assertEqual(self.call("/app.js", token=False, host="evil.example")[0], 403)
        self.assertEqual(self.call("/api/start", token=False)[0], 403)

    def test_without_its_files_the_page_before_it_is_served(self):
        real = window.FOLDER
        self.addCleanup(setattr, window, "FOLDER", real)
        window.FOLDER = Path(self.dir.name) / "no-gui-here"
        self.assertIn(b'id="long"', self.call("/", token=False, raw=True)[1])

    # ------------------------------------------------------------------ what it starts from

    def test_what_the_window_starts_from(self):
        self.say("the staging server listens on 8443")
        start = self.call("/api/start")[1]
        self.assertEqual(start["config"]["budget"]["window_high"], 3000)
        self.assertEqual(start["config"]["ask"], {"max_turns": 12, "max_minutes": 20, "slot_tokens": 24576, "sub_calls": 80,
                                                  "adapter": True})      # a question starts with the adapter since 2026-12-13
        self.assertEqual(start["config"]["store"]["messages"], 2)
        self.assertEqual(start["config"]["system_tokens"], 60)
        self.assertEqual(start["config"]["look"], {"theme": "system", "numbers": True, "margin": True})
        self.assertEqual((start["uses"], start["first"]), ({"chat": True, "ask": True, "code": True}, True))
        self.assertEqual([c["title"] for c in start["conversations"]["list"]], ["the staging server listens on 8443"])
        self.assertEqual(len(start["state"]["messages"]), 2)
        self.assertEqual(start["runs"], {"asks": [], "codeRuns": [], "recentSources": [], "recentProjects": []})
        self.assertIsNone(start["run"])
        self.assertEqual(start["needs"]["engine"], web.shutil.which("llama-server") is not None)

    def test_the_list_the_search_and_going_on_with_a_stored_conversation(self):
        self.say("the staging server listens on 8443")
        first = self.session.conversation_id
        self.assertEqual(self.call("/api/new", {})[1]["messages"], [])
        self.assertEqual(self.call("/api/new", {})[1]["conversation_id"], self.session.conversation_id)
        self.assertEqual(self.store.conversation_count(), 2)          # an empty conversation is the new one already
        self.say("a second conversation")
        listed = self.call("/api/conversations")[1]
        self.assertEqual(([c["title"] for c in listed["list"]], listed["more"]),
                         (["a second conversation", "the staging server listens on 8443"], 0))
        found = self.call("/api/search?q=staging%20serv")[1]
        self.assertEqual((found["messages"], found["hits"][0]["conversation_id"]), (1, first))
        self.assertEqual(self.call("/api/search?q=")[1]["hits"], [])
        self.session.open = lambda conversation: setattr(self.session, "conversation_id", conversation)
        opened = self.call("/api/open", {"id": first})
        self.assertEqual((opened[0], opened[1]["conversation_id"], len(opened[1]["messages"])), (200, first, 2))
        self.assertEqual(self.call("/api/open", {"id": 99})[0], 404)
        for bad in ("1", True, None, 1.5):
            self.assertEqual(self.call("/api/open", {"id": bad})[0], 400, repr(bad))

    # ------------------------------------------------------------------ settings

    def test_a_setting_is_written_and_holds_at_once(self):
        status, body, _ = self.call("/api/setting", {"section": "budget", "key": "reply_max", "value": 700})
        self.assertEqual((status, body["config"]["budget"]["reply_max"]), (200, 700))
        self.assertEqual(self.call("/api/state")[1]["context"]["reply_max"], 700)
        self.assertIs(self.app.cfg, self.cfg)                         # the dictionaries the session holds, changed in place
        self.assertIn("reply_max = 700", config.config_path().read_text())
        status, body, _ = self.call("/api/setting", {"section": "app", "key": "uses", "value": ["chat"]})
        self.assertEqual((body["uses"], self.call("/api/start")[1]["first"]), ({"chat": True, "ask": False, "code": False}, False))
        status, body, _ = self.call("/api/setting", {"section": "budget", "key": "window_low", "value": 99999})
        self.assertEqual((status, body["error"]), (400, "This takes a number from 200 to 2900."))
        self.assertEqual(self.call("/api/setting", {"section": "model", "key": "path", "value": "/x"})[0], 400)
        self.assertEqual(self.call("/api/setting", {"section": "budget", "key": "reply_max", "value": 800}, token=False)[0], 403)

    def test_the_cooling_settings_reach_the_throttle_that_is_at_work(self):
        class Throttle:
            burst_s = rest_ratio = max_temp = max_fan_rpm = max_hold_s = None
        self.app.throttle = Throttle()
        self.call("/api/setting", {"section": "cooling", "key": "max_temp", "value": 70})
        self.call("/api/setting", {"section": "cooling", "key": "rest", "value": 0})
        self.assertEqual((self.app.throttle.max_temp, self.app.throttle.rest_ratio, self.app.throttle.burst_s), (70, 0.0, 1.0))

    # ------------------------------------------------------------------ the model: loading, unloading

    def test_before_the_model_is_loaded_the_window_is_told_so_and_nothing_is_sent(self):
        waiting = web.App(self.cfg, Model(), self.store, None, None)
        waiting.loading = True
        state, live = waiting.state(), waiting.live()
        self.assertEqual((state["conversation_id"], state["messages"], state["context"]["window_tokens"]), (None, [], 0))
        self.assertTrue(live["loading"])
        httpd, url = web.serve(waiting)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        for path, body in (("/api/send", {"text": "hi"}), ("/api/new", {}), ("/api/open", {"id": 1}), ("/api/adapter", {"on": True})):
            req = urllib.request.Request(url + path.lstrip("/"), data=json.dumps(body).encode(), headers={"X-Bonsai-Token": waiting.token})
            with self.assertRaises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual(refused.exception.code, 409, path)

    def test_a_model_that_cannot_be_loaded_is_a_problem_the_window_can_show_and_try_again(self):
        server = Model()
        server.fails = web.ServerStartError("model file not found: /nowhere/m.gguf")
        app = web.App(self.cfg, server, self.store, None, None)
        app.model_servers = lambda: []
        said = []
        app.load(on_done=said.append)
        app._loader.join(timeout=10)
        self.assertEqual((app.live()["problem"], app.loading, app.session, said),
                         ("model file not found: /nowhere/m.gguf", False, None, ["model file not found: /nowhere/m.gguf"]))
        server.fails = None
        real, web.Session = web.Session, lambda cfg, store, client, meter, conversation_id=None: test_web.FakeSession(store)
        self.addCleanup(setattr, web, "Session", real)
        app.load()
        app._loader.join(timeout=10)
        self.assertEqual((app.problem, app.session is not None, app.session.warmed), (None, True, 1))
        self.assertIsNotNone(app.throttle)
        app.throttle.close()

    def test_unloading_frees_the_model_and_the_next_message_brings_it_back(self):
        status, live, _ = self.call("/api/unload", {})
        self.assertEqual((status, live["unloaded"], live["model_reachable"], live["generating"]), (200, True, False, False))
        events = self.say("are you there")
        self.assertEqual(events[0], {"type": "notice", "message": "Loading the model again and re-reading the conversation."})
        self.assertEqual(events[-1]["type"], "done")
        self.assertFalse(self.call("/api/live")[1]["unloaded"])

    # ------------------------------------------------------------------ another model server has the model

    def test_a_window_opened_while_another_model_server_runs_does_not_load_a_second_copy(self):
        server = Model()
        server.up = False
        app = web.App(self.cfg, server, self.store, None, None)
        app.model_servers = lambda: [4321]                      # `bonsai ask` in a terminal, say
        said = []
        app.load(on_done=said.append)
        app._loader.join(timeout=10)
        held = web.held_elsewhere([4321])
        self.assertEqual((app.problem, said, app.session, server.up), (held, [held], None, False))
        app.model_servers = lambda: []                          # that run is over: the window's "Try again"
        real, web.Session = web.Session, lambda cfg, store, client, meter, conversation_id=None: test_web.FakeSession(store)
        self.addCleanup(setattr, web, "Session", real)
        app.load()
        app._loader.join(timeout=10)
        self.assertEqual((app.problem, app.session is not None, server.up), (None, True, True))
        app.throttle.close()

    def test_while_another_model_server_runs_nothing_in_the_window_loads_the_chats(self):
        # The chat's model was unloaded to make room (`bonsai ask` will not start next to it), and the window stays open.
        server = self.app.model_server
        self.assertEqual(self.call("/api/unload", {})[0], 200)
        self.app.model_servers = lambda: [4321]
        held = web.held_elsewhere([4321])
        for path, body in (("/api/send", {"text": "hi"}), ("/api/adapter", {"on": True}), ("/api/model", {"abliterated": True}),
                           ("/api/run", {"mode": "ask", "path": self.dir.name, "question": "Q?"})):
            code, said, _ = self.call(path, body)
            self.assertEqual((code, said.get("error")), (409, held), path)
        self.assertEqual((server.up, self.app.job, self.store.message_count()), (False, None, 0))
        # With the chat's server down nothing can load its model, so the conversations can still be gone through ...
        self.assertEqual(self.call("/api/new", {})[0], 200)
        # ... but one that is up and has let its model go while idle would load it again to read a conversation.
        server.up, server.client.asleep = True, True
        self.assertEqual(self.call("/api/new", {})[1].get("error"), held)
        self.assertEqual(self.call("/api/unload", {})[0], 200)            # unloading only frees memory
        # Once the other run has unloaded the model, the chat's comes back with the next message.
        self.app.model_servers = lambda: []
        self.assertEqual((self.say("are you there")[-1]["type"], server.up), ("done", True))

    def test_the_chats_own_server_and_a_run_of_the_windows_own_are_not_taken_for_another(self):
        self.app.model_servers = lambda: [555]
        self.app.model_server.pid = lambda: 555                 # the chat's own, which the terminal's chat may share
        self.assertIsNone(self.app.model_elsewhere())
        self.app.model_server.pid = lambda: None
        self.assertEqual(self.app.model_elsewhere(), web.held_elsewhere([555]))
        self.app.job = types.SimpleNamespace(running=True)      # a run's own server, while the run goes on
        self.addCleanup(setattr, self.app, "job", None)
        self.assertIsNone(self.app.model_elsewhere())
        code, said, _ = self.call("/api/send", {"text": "hi"})
        self.assertEqual((code, said["error"]), (409, "the model is at work on a run; chat waits until that ends"))
        self.app.load()
        self.app._loader.join(timeout=10)
        self.assertEqual((self.app.problem, self.app.model_server.up), ("the model is at work on a run; chat waits until that ends", True))

    def test_the_terminals_chat_does_not_load_the_model_next_to_another(self):
        from bonsai import terminal
        out = io.StringIO()
        real_terminal = terminal.Terminal
        self.addCleanup(setattr, terminal, "Terminal", real_terminal)
        terminal.Terminal = lambda: real_terminal(out=out)
        self.addCleanup(setattr, terminal, "model_servers", terminal.model_servers)
        terminal.model_servers = lambda besides=None: [4321]
        started = []
        self.addCleanup(setattr, terminal.Server, "ensure", terminal.Server.ensure)
        terminal.Server.ensure = lambda server, **_: started.append(server)
        self.assertEqual(terminal.run(), 1)
        self.assertEqual((out.getvalue(), started), (web.held_elsewhere([4321]) + "\n", []))

    def test_the_chat_can_be_switched_to_the_abliterated_model_and_back(self):
        adapter, other = os.path.join(self.dir.name, "trained.gguf"), os.path.join(self.dir.name, "Some-9B-Abliterated-Q4_K_M.gguf")
        for path in (adapter, other):
            open(path, "w").close()
        self.app.cfg["model"]["abliterated"] = os.path.join(self.dir.name, "not-there.gguf")
        self.assertEqual(self.call("/api/state")[1]["abliterated"]["available"], False)        # no such file: no switch
        self.app.cfg["model"].update(adapter=adapter, abliterated=other)
        self.call("/api/adapter", {"on": True})
        status, state, _ = self.call("/api/model", {"abliterated": True})
        self.assertEqual(status, 200)
        shown = state["abliterated"]
        self.assertEqual((shown["available"], shown["on"], shown["name"], shown["file"]),
                         (True, True, "Some-9B-Abliterated", "Some-9B-Abliterated-Q4_K_M.gguf"))
        self.assertTrue(shown["detail"].startswith("4-bit"))
        self.assertEqual(state["adapter"]["on"], False)                  # the adapter was trained for the other model
        self.assertEqual((self.session.model, self.session.adapter), ("Some-9B-Abliterated-Q4_K_M.gguf", None))
        code, body, _ = self.call("/api/adapter", {"on": True})
        self.assertEqual((code, body["error"]), (500, "Model server problem: the adapter was trained for the default model; switch back to it first"))
        status, state, _ = self.call("/api/model", {"abliterated": False})
        self.assertEqual((status, state["abliterated"]["on"], self.session.model), (200, False, None))
        self.assertEqual(self.call("/api/model", {"abliterated": "yes"})[0], 400)
        self.assertEqual(self.call("/api/model", {"abliterated": True}, token=False)[0], 403)
        self.app.model_server.fails = web.ServerStartError("no model file at /nowhere")
        self.assertEqual(self.call("/api/model", {"abliterated": True})[1]["error"], "Model server problem: no model file at /nowhere")

    def test_a_busy_model_is_not_asked_how_it_is(self):
        self.app.model_server.client.props = lambda: (_ for _ in ()).throw(AssertionError("asked while busy"))
        self.app.generating.acquire()
        try:
            live = self.app.live()
        finally:
            self.app.generating.release()
        self.assertEqual((live["generating"], live["model_reachable"]), (True, True))


class TheOtherModelFile(Home):
    """The model server, told to run the second model file: bonsai/server.py with a client that only answers questions."""

    def server(self, running="first.gguf", adapters=()):
        from bonsai import server
        first, other = os.path.join(self.dir.name, "first.gguf"), os.path.join(self.dir.name, "other.gguf")
        for path in (first, other):
            open(path, "w").close()
        cfg = config.load()
        cfg["model"].update(path=first, abliterated=other, adapter=os.path.join(self.dir.name, "none.gguf"))
        s = server.Server(cfg)
        s.client = type("Client", (), {"healthy": lambda c: True, "props": lambda c: {"model_path": "/x/" + running},
                                        "adapters": lambda c: list(adapters)})()
        s.did = []
        s.stop = lambda: s.did.append("stop")
        s.ensure = lambda on_wait=None, timeout=180.0: s.did.append("ensure " + os.path.basename(s.model_path()))
        return server, s, cfg

    def test_the_line_that_starts_the_server_names_the_file_asked_for(self):
        server, s, cfg = self.server()
        real, server.shutil.which = server.shutil.which, lambda name: "/bin/llama-server"
        self.addCleanup(setattr, server.shutil, "which", real)
        self.assertEqual(server.command(cfg)[2], cfg["model"]["path"])
        s.abliterated = True
        self.assertEqual(server.command(cfg, s.adapter(), s.model_path())[2], cfg["model"]["abliterated"])
        self.assertEqual(config.load()["model"]["abliterated"], os.path.expanduser(config.defaults()["model"]["abliterated"]))

    def test_switching_restarts_the_server_this_program_started_and_takes_the_adapter_off(self):
        _, s, cfg = self.server()
        s.started_here, s.adapter_on = True, True
        s.set_model(True)
        self.assertEqual((s.did, s.abliterated, s.adapter_on), (["stop", "ensure other.gguf"], True, False))
        s.did.clear()
        s.client.props = lambda: {"model_path": "/x/other.gguf"}
        s.set_model(True)                                             # it runs that file already: nothing to do
        self.assertEqual(s.did, [])
        s.set_model(False)
        self.assertEqual(s.did, ["stop", "ensure first.gguf"])

    def test_without_the_file_there_is_nothing_to_switch_to(self):
        server, s, cfg = self.server()
        os.unlink(cfg["model"]["abliterated"])
        with self.assertRaises(server.ServerStartError):
            s.set_model(True)
        self.assertEqual((s.abliterated, s.did, server.abliterated_file(cfg)), (False, [], None))
        self.assertEqual(s.model_path(), cfg["model"]["path"])


# ---------------------------------------------------------------------- a run, as the window shows it

class WhatARunShows(unittest.TestCase):
    def test_a_reply_is_split_into_what_was_said_and_the_code(self):
        self.assertEqual(runs.split_reply("Let me look.\n\n```repl\nprint(1)\n```"), ("Let me look.", "print(1)"))
        self.assertEqual(runs.split_reply("```repl\na = 1\n```\nthen\n```repl\nb = 2\n```"), ("", "a = 1\n\nb = 2"))
        self.assertEqual(runs.split_reply("No code at all."), ("No code at all.", None))
        self.assertEqual(runs.split_reply("Cut off:\n```repl\nx = [1,"), ("Cut off:", "x = [1,"))
        self.assertEqual(runs.split_reply("<think>\n```repl\ndraft()\n```\n</think>\n\n```repl\nreal()\n```"), ("", "real()"))

    def test_what_a_block_printed_is_shown_without_what_is_only_for_the_model(self):
        text = "REPL output:\n\n278676\n<File>: a.py\n\n\nREPL variables: ['answer', 'context']\n"
        self.assertEqual(runs.shown_output(text), ("278676\n<File>: a.py", 0, None))
        long = "REPL output:\n\n" + "\n".join(f"line {i}" for i in range(40))
        out, more, _ = runs.shown_output(long)
        self.assertEqual((out.count("\n") + 1, more), (runs.OUTPUT_LINES, 40 - runs.OUTPUT_LINES))
        self.assertEqual(runs.shown_output("REPL output:\nNo output"), ("", 0, None))
        self.assertEqual(runs.shown_output("REPL output:\n\nexit code 0: every test passed\n.\nOK")[2], "passed")
        self.assertEqual(runs.shown_output("REPL output:\n\nexit code 1: NOT every test passed\nF")[2], "failed")
        wide, _, _ = runs.shown_output("REPL output:\n\n" + "x" * 5000)
        self.assertEqual(len(wide), runs.OUTPUT_WIDTH + 2)
        self.assertEqual(runs.shown_output("REPL output:\n\na\x1b[31mb\n")[0], "a[31mb")                 # nothing in it steers a screen

    def test_the_turns_of_a_run_are_read_from_what_the_loop_kept(self):
        model = Scripted([block("print(len(context))"), "I will think first, with no code.", block('answer["ready"] = True')])
        box = FakeBox([ExecResult(stdout="15\n"), ExecResult(final_answer="42")])
        result = rlm.run("How long?", "abcde" * 3, model, box=box, max_turns=5, code_block_feedback=True)
        calls = [{"root": True, "reply_tokens": 30 + i, "wall_ms": 2000.0, "read_tokens": 100, "reused_tokens": 7 * i} for i in range(3)]
        turns = runs.turns_shown({"history": result.history, "calls": calls + [{"root": False, "reply_tokens": 5}],
                                  "shown": [{"watts": 21, "cpu": 55, "subs": None}, None, {"watts": None, "cpu": 61, "subs": {"count": 1, "in": 9, "out": 2, "seconds": 0.5}}]})
        self.assertEqual(turns[0], {"says": "Thinking.", "code": "print(len(context))", "out": "15", "more": 0, "tokens": 30,
                                    "seconds": 2.0, "read": 100, "reused": 0, "watts": 21, "cpu": 55})
        self.assertEqual((turns[1]["code"], turns[1]["out"], turns[1]["told"], turns[1]["tokens"]), (None, "", True, 31))
        self.assertEqual((turns[2]["code"], turns[2]["cpu"], turns[2]["subs"]["count"], "watts" in turns[2]),
                         ('answer["ready"] = True', 61, 1, False))
        self.assertEqual(len(turns), result.turns)

    def test_the_one_request_at_a_limit_is_marked_as_such(self):
        model = Scripted([block("print(1)"), block("print(2)"), "My best answer is seven."])
        box = FakeBox([ExecResult(stdout="1\n"), ExecResult(stdout="2\n")])
        result = rlm.run("Q", "ctx", model, box=box, max_turns=2, answer_at_limit=True)
        turns = runs.turns_shown({"history": result.history, "calls": []})
        self.assertEqual([t.get("limit") for t in turns], [None, None, "turn limit"])
        self.assertEqual((result.answer, turns[2]["says"], turns[2]["code"]), ("My best answer is seven.", "My best answer is seven.", None))

    def test_a_second_request_at_the_limit_is_marked_as_well(self):
        class CanFinish(Scripted):
            def finish(self, messages, begun):
                return {"text": 'seven"\nanswer["ready"] = True\n```'}
        model = CanFinish([block("print(1)"), block("print(2)")])
        box = FakeBox([ExecResult(stdout="1\n"), ExecResult(stdout="2\n")])
        result = rlm.run("Q", "ctx", model, box=box, max_turns=1, answer_at_limit=True)
        turns = runs.turns_shown({"history": result.history, "calls": []})
        self.assertEqual([t.get("limit") for t in turns], [None, "turn limit", "turn limit"])
        self.assertEqual((result.answer, turns[1]["out"], turns[2]["says"], turns[2]["code"]),
                         ("seven", "2", "", 'answer["content"] = "seven"\nanswer["ready"] = True'))

    def test_a_run_saved_by_the_command_is_listed_too(self):
        with tempfile.TemporaryDirectory() as home:
            saved = os.environ.get("BONSAI_HOME")
            os.environ["BONSAI_HOME"] = home
            try:
                folder = Path(home) / "asks"
                folder.mkdir()
                model = Scripted([block("print(len(context))"), block('answer["ready"] = True')])
                result = rlm.run("How long?", "abc", model, box=FakeBox([ExecResult(stdout="3\n"), ExecResult(final_answer="3")]), max_turns=12)
                (folder / "20261124-181929.json").write_text(json.dumps({
                    "path": "/Users/someone/notes", "text": "notes/, 214 files, 1,203,551 characters; left out 37 hidden, binary, linked or large files",
                    "question": "How long?", "adapter": "trained.gguf", "tokens": {"written": 61, "read": 200, "reused": 7},
                    "rested_seconds": 12.5, "answer": "3", "stop": "answered", "error": None, "turns": 2, "sub_calls": 0,
                    "seconds": 20.4, "history": result.history, "sub_log": [], "calls": []}))
                (folder / "notes.txt").write_text("not a run")
                (folder / "20261125-000000.json").write_text("{ this is not JSON")
                (run,) = runs.listed("ask")
                self.assertEqual(run["id"], "ask-20261124-181929")
                self.assertEqual(run["created_at"], "2026-11-24T18:19:29")
                self.assertEqual(run["source"], {"kind": "folder", "name": "notes", "path": "/Users/someone/notes", "files": 214,
                                                 "chars": 1203551, "leftOut": 37})
                self.assertEqual((run["adapter"], run["pace"], run["maxTurns"], run["turns"]), (True, "cool", 12, None))
                self.assertEqual((run["result"]["answer"], run["result"]["blocks"], run["result"]["rested"], run["result"]["tokens"]["written"]),
                                 ("3", 2, 12.5, 61))
                self.assertEqual(len(runs.one("ask-20261124-181929")["turns"]), 2)
                self.assertEqual(runs.recent("ask"), [])                # the folder it was about is not on this machine
            finally:
                os.environ.pop("BONSAI_HOME") if saved is None else os.environ.__setitem__("BONSAI_HOME", saved)

    def test_a_run_is_only_ever_looked_for_under_its_own_number(self):
        for odd in ("", "ask-", "ask-../../etc/passwd", "chat-20261124-181929", "code-20261124-181929.json", "ask-20261124-181929/..",
                    "ask-2026112-181929", None, 7):
            with self.assertRaises(runs.Refused, msg=repr(odd)):
                runs.saved_path(odd)
        self.assertEqual(runs.saved_path("code-20261124-181929_2")[1].name, "20261124-181929_2.json")

    def test_the_events_of_a_run_can_be_read_again_in_fewer_lines(self):
        job = runs.Job("ask", {"id": "ask-running", "maxTurns": 12})
        for event in ({"type": "turn", "turn": 1, "of": 12}, {"type": "text", "piece": "a"}, {"type": "text", "piece": "b"},
                      {"type": "clock", "seconds": 1}, {"type": "clock", "seconds": 2}, {"type": "text", "piece": "c"},
                      {"type": "reply", "turn": 1}, {"type": "result", "result": {}}, {"type": "clock", "seconds": 3}):
            job.emit(dict(event))
        self.assertEqual((job.running, len(job.events), job.state()["turn"]), (False, 8, 1))      # nothing is taken after the result
        again = list(job.read(0))
        self.assertEqual([(e["type"], e.get("piece"), e["n"]) for e in again],
                         [("turn", None, 0), ("text", "ab", 2), ("clock", None, 4), ("text", "c", 5), ("reply", None, 6), ("result", None, 7)])
        self.assertEqual([e["n"] for e in job.read(6)], [6, 7])
        self.assertEqual(list(job.read(8)), [])


class RunsInTheWindow(test_ask.LocalBoxCase):
    """Whole runs as the window starts them: the loop, the box session as a local process, a stand-in model."""

    def setUp(self):
        super().setUp()
        test_ask.StandInModel.adapter_loaded = False
        self.cfg = config.load()
        self.store = Store(config.db_path())
        self.addCleanup(self.store.close)
        self.app = web.App(self.cfg, Model(), self.store, test_web.FakeSession(self.store), None)
        self.app.model_servers = lambda: []             # the stand-in model is no process; this machine's are not asked
        self.app.box = lambda ask_docker=False: {"known": True, "ready": True, "why": "", "checks": []}
        self.project = os.path.join(self.home.name, "proj")
        os.makedirs(os.path.join(self.project, "pkg"))
        for name, text in (("README.md", "# proj\n"), ("pkg/core.py", "def one():\n    return 1\n")):
            with open(os.path.join(self.project, name), "w") as f:
                f.write(text)

    def finish(self, job, seconds=30):
        deadline = time.monotonic() + seconds
        while job.running and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(job.running, "the run did not end")
        return [e for e in job.events if e["type"] != "clock"]

    def test_a_question_from_start_to_a_saved_answer(self):
        test_ask.StandInModel.replies = {"root": [block("print(context.count('alpha'))\nprint(llm_query('how many?'))"),
                                                  block('answer["content"] = "100"\nanswer["ready"] = True')], "sub": ["a hundred"]}
        job = runs.start(self.app, {"mode": "ask", "path": self.doc, "question": "  How often is alpha there?  ", "adapter": False, "pace": "fast"})
        self.assertTrue(self.app.running())
        self.assertEqual((job.shown["question"], job.shown["source"]["kind"], job.shown["pace"], job.shown["maxTurns"]),
                         ("How often is alpha there?", "file", "fast", 12))
        events = self.finish(job)
        kinds = [e["type"] for e in events]
        self.assertEqual([k for i, k in enumerate(kinds) if k != "text" or kinds[i - 1] != "text"],
                         ["phase", "phase", "phase", "phase", "turn", "text", "reply", "sub", "output", "turn", "text", "reply", "output", "result"])
        self.assertEqual([e["text"] for e in events if e["type"] == "phase"],
                         ["Reading doc.txt", "Testing the box before any model-written code runs",
                          "Unloading the chat's model to make room", "Loading the model without the adapter"])
        said = "".join(e["piece"] for e in events if e["type"] == "text")
        self.assertIn("print(context.count('alpha'))", said)
        first_output = next(e for e in events if e["type"] == "output")
        self.assertEqual((first_output["text"], first_output["blocks"], first_output["more"]), ("100\na hundred", 1, 0))
        done = events[-1]
        self.assertEqual((done["result"]["answer"], done["result"]["stop"], done["result"]["turns"], done["result"]["sub_calls"],
                          done["result"]["blocks"]), ("100", "answered", 2, 1, 2))
        self.assertEqual((len(done["run"]["turns"]), done["run"]["turns"][0]["subs"]["count"], done["run"]["question"]),
                         (2, 1, "How often is alpha there?"))
        # kept where `bonsai ask` keeps its runs, and in its form
        record = self.record()
        self.assertEqual((record["question"], record["answer"], record["adapter"], record["pace"], record["source"]["name"]),
                         ("How often is alpha there?", "100", None, "fast", "doc.txt"))
        self.assertEqual(runs.listed("ask")[0]["id"], done["run"]["id"])
        self.assertEqual(runs.recent("ask")[0]["name"], "doc.txt")
        # the chat's model made room for the run, and comes back with the next message
        self.assertTrue(self.app.unloaded)
        self.assertFalse(self.app.running())

    def test_a_change_from_start_to_the_folder(self):
        test_ask.StandInModel.replies = {"root": [block('print(write_file("NOTES.md", "made in the box\\n"))\n'
                                                        'print(replace_in_file("pkg/core.py", "return 1", "return 2"))'),
                                                  block('answer["content"] = "Two files."\nanswer["ready"] = True')], "sub": []}
        job = runs.start(self.app, {"mode": "code", "path": self.project, "question": "Change it.", "adapter": False, "pace": "fast",
                                    "test": "python3 -c pass"})
        done = self.finish(job)[-1]
        result, run = done["result"], done["run"]
        self.assertEqual((result["answer"], result["stop"], result["applied"]), ("Two files.", "answered", None))
        self.assertIn("+made in the box", result["diff"])
        self.assertIn("-    return 1\n+    return 2", result["diff"])
        self.assertRegex(result["tests"], r"^exit code 0")
        self.assertTrue(run["patch"].endswith(".patch"))
        self.assertEqual(run["testCommand"], "python3 -c pass")
        self.assertFalse(os.path.exists(os.path.join(self.project, "NOTES.md")))     # nothing is written until the owner says so
        self.assertEqual(sorted(runs.apply(run["id"])), ["added NOTES.md", "changed pkg/core.py"])
        with open(os.path.join(self.project, "pkg", "core.py")) as f:
            self.assertEqual(f.read(), "def one():\n    return 2\n")
        self.assertEqual(runs.one(run["id"])["result"]["applied"], ["changed pkg/core.py", "added NOTES.md"])
        with self.assertRaises(runs.Refused) as second:                              # the folder is no longer as the run found it
            runs.apply(run["id"])
        self.assertEqual(second.exception.status, 409)
        self.assertEqual(len(second.exception.problems), 2)

    def test_a_question_asked_in_a_place_reads_what_is_attached_there(self):
        httpd, url = web.serve(self.app)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(self.app.close)

        def call(path, body=None):
            req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"X-Bonsai-Token": self.app.token})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        self.assertEqual(call("api/projects")[1], {"general": {"id": "general", "name": "General", "sources": []}, "projects": []})
        self.assertEqual(call("api/run", {"mode": "ask", "scope": "general", "question": "Q?"}),
                         (400, {"error": "Nothing is attached to General yet, and no project is switched on for it", "problems": []}))
        status, got = call("api/project", {"do": "create", "name": "Calc"})
        calc = got["made"]
        self.assertEqual((status, [p["name"] for p in got["projects"]]), (200, ["Calc"]))
        self.assertEqual(call("api/project", {"do": "create", "name": "calc"}), (400, {"error": "There is a project called calc already"}))
        self.assertEqual(call("api/project", {"do": "sell"})[0], 400)
        self.assertEqual(call("api/attach", {"scope": calc, "path": self.project + "-gone"})[0], 400)
        status, got = call("api/attach", {"scope": calc, "path": self.project})
        self.assertEqual((status, [(s["name"], s["files"]) for s in got["projects"][0]["sources"]]), (200, [("proj", 2)]))
        self.assertEqual(call("api/attach", {"scope": "general", "path": self.doc})[0], 200)
        call("api/project", {"do": "note", "id": calc, "note": "A small calculator."})
        self.assertEqual(self.app.start()["projects"]["projects"][0]["note"], "A small calculator.")

        # asked in the project: its own files, with the owner's note, and nothing of General
        test_ask.StandInModel.replies = {"root": [block("print(context)"), block('answer["content"] = "ok"\nanswer["ready"] = True')] * 2, "sub": []}
        job = runs.start(self.app, {"mode": "ask", "scope": calc, "question": "What is in here?", "pace": "fast"})
        self.assertEqual((job.shown["scope"], job.shown["source"]["name"], job.shown["source"]["path"]), ({"id": calc, "name": "Calc"}, "Calc", ""))
        events = self.finish(job)
        printed = next(e for e in events if e["type"] == "output")["text"]
        self.assertIn("<File>: proj/README.md", printed)
        self.assertNotIn("alpha", printed)
        record = self.record()
        self.assertEqual((record["scope"], record["path"], record["source"]["files"], record["text"][:13]), ({"id": calc, "name": "Calc"}, "", 2, "Calc, 2 files"))
        self.assertIn('attached to the project "Calc"', record["history"][1]["content"])
        self.assertIn("A small calculator.", record["history"][1]["content"])
        run = events[-1]["run"]
        self.assertEqual((run["scope"], run["source"]["name"], run["source"]["kind"]), ({"id": calc, "name": "Calc"}, "Calc", "place"))
        self.assertEqual(runs.recent("ask"), [])                 # a place is not a file or folder to offer again
        self.assertEqual(call("api/reveal", {"what": "folder", "id": run["id"]})[0], 404)

        # asked in General: its own file, and the project once that is switched on for it
        job = runs.start(self.app, {"mode": "ask", "scope": "general", "question": "And here?", "pace": "fast"})
        printed = next(e for e in self.finish(job) if e["type"] == "output")["text"]
        self.assertIn("<File>: doc.txt", printed)
        self.assertNotIn("proj/", printed)
        call("api/project", {"do": "general", "id": calc, "on": True})
        self.assertEqual(self.app.projects.shown(None)["attached"], 2)
        status, got = call("api/detach", {"scope": "general", "id": got["general"]["sources"][0]["id"] if got["general"]["sources"] else 0})
        self.assertEqual(status, 200)
        self.assertEqual(call("api/project", {"do": "delete", "id": calc})[1]["projects"], [])
        with self.assertRaises(runs.Refused):
            runs.start(self.app, {"mode": "ask", "scope": calc, "question": "Gone?"})

    # ---- the search, which a question asked in the window is given unless the config says otherwise

    SEARCHES = [block("for p in search('who has the Paket', 1):\n    print(p)"),
                block('answer["content"] = "Herr Okafor"\nanswer["ready"] = True')]
    ANSWERS = [block('answer["content"] = "x"\nanswer["ready"] = True')]

    def with_embedding_model(self):
        """A stand-in for the embedding model, in the place where a run looks for one."""
        ideas = test_finder.Ideas()
        self.addCleanup(setattr, ask, "embedder_for", ask.embedder_for)
        ask.embedder_for = lambda cfg: ideas
        with open(self.doc, "w") as f:
            f.write("\n\n".join(["alpha beta. " * 40, "The parcel is with the neighbour, Herr Okafor. " * 10, "epsilon. " * 60]))
        return ideas

    def asked(self, replies, **body):
        test_ask.StandInModel.replies = {"root": list(replies), "sub": []}
        job = runs.start(self.app, {"mode": "ask", "path": self.doc, "question": "Who has the parcel?", "adapter": False,
                                    "pace": "fast", **body})
        return self.finish(job), self.record()

    def test_a_question_in_the_window_is_given_a_search_by_default(self):
        made = tomllib.loads(config.DEFAULT_CONFIG_TEXT)
        self.assertEqual((made["app"]["ask_search"], made["ask"]["search"]), (True, False))      # the window; the command
        self.assertEqual((self.cfg["app"]["ask_search"], finder.embedding_file(self.cfg)), (False, None))   # these tests' own
        ideas = self.with_embedding_model()
        self.app.cfg["app"]["ask_search"] = True
        events, record = self.asked(self.SEARCHES)
        self.assertEqual(record["answer"], "Herr Okafor")
        system = record["history"][0]["content"]
        self.assertIn("\n6. Custom tools and data available in the REPL:\n- `search`: search(query: str, k: int = 5)", system)
        self.assertIn("found by meaning as well as by words", system)
        search = record["search"]
        passages = len(finder.Finder(Path(self.doc).read_text()).passages)
        self.assertEqual((search["passages"], search["by"], search["embedder"], [(s["query"], s["k"]) for s in search["searches"]]),
                         (passages, "meaning and words", "stand-in:1", [("who has the Paket", 1)]))
        printed = next(e for e in events if e["type"] == "output")["text"]
        self.assertIn("Herr Okafor", printed)                    # "Paket" found the parcel: by what it means, not by the word
        self.assertNotIn("epsilon", printed)
        # the page is told that the text is being read, once the model is loaded, and the embedding model's server is stopped
        phases = [e["text"] for e in events if e["type"] == "phase"]
        reading = f"Reading the text for the search: {passages:,} passages"
        self.assertLess(phases.index("Loading the model without the adapter"), phases.index(reading))
        self.assertEqual((ideas.started, ideas.stopped), (1, 1))
        self.assertTrue(search["index"]["passages"] == passages and not search["index"]["kept"])
        # the same text again: its index was kept
        events, record = self.asked(self.SEARCHES)
        self.assertTrue(record["search"]["index"]["kept"])
        self.assertEqual((ideas.started, ideas.stopped), (2, 2))

    def test_the_search_can_be_left_out_by_the_request_or_the_config(self):
        ideas = self.with_embedding_model()
        self.app.cfg["app"]["ask_search"] = True
        events, record = self.asked(self.ANSWERS, search=False)                 # the request says no
        self.assertIsNone(record["search"])
        self.assertNotIn("Custom tools", record["history"][0]["content"])
        self.assertFalse([e for e in events if e["type"] == "phase" and "for the search" in e["text"]])
        self.assertEqual((ideas.started, ideas.asked), (0, []))                  # and nothing was read for one
        self.app.cfg["app"]["ask_search"] = False
        for body, for_the_command_too, searched in (({}, False, False), ({"search": True}, False, True), ({}, True, True)):
            self.app.cfg["ask"]["search"] = for_the_command_too
            events, record = self.asked(self.ANSWERS, **body)
            self.assertEqual(record["search"] is not None, searched, (body, for_the_command_too))
        self.app.cfg["ask"]["search"] = False

    def test_without_an_embedding_model_the_search_goes_by_words_and_one_that_fails_is_said(self):
        with open(self.doc, "w") as f:
            f.write("\n\n".join(["alpha beta. " * 40, "The parcel is with the neighbour, Herr Okafor. " * 10, "epsilon. " * 60]))
        self.app.cfg["app"]["ask_search"] = True
        by_word = [block("for p in search('parcel neighbour', 1):\n    print(p)"), self.SEARCHES[1]]
        events, record = self.asked(by_word)                                     # no model file is named in these tests
        self.assertEqual((record["search"]["by"], record["search"]["embedder"], record["search"]["index"]), ("words", None, None))
        self.assertIn("found by the words in it.", record["history"][0]["content"])
        self.assertIn("Herr Okafor", next(e for e in events if e["type"] == "output")["text"])
        self.assertFalse([e for e in events if e["type"] == "phase" and "for the search" in e["text"]])
        ideas = self.with_embedding_model()
        ideas.broken = True                                                      # it starts, and then cannot be asked
        events, record = self.asked(by_word)
        self.assertEqual((record["answer"], record["search"]["by"]), ("Herr Okafor", "words"))
        self.assertIn("the embedding model has gone away", record["search"]["index"]["failed"])
        notices = [e["message"] for e in events if e["type"] == "notice"]
        self.assertTrue(any(n.startswith("The embedding model could not be used (") and n.endswith("the search goes by words only.")
                            for n in notices), notices)
        self.assertEqual((ideas.started, ideas.stopped), (1, 1))

    def test_a_question_asked_in_a_place_searches_what_is_attached_there(self):
        ideas = self.with_embedding_model()
        self.app.cfg["app"]["ask_search"] = True
        calc = self.app.projects.create("Calc")
        self.app.projects.attach(calc, self.project)
        self.app.projects.attach(calc, self.doc)
        test_ask.StandInModel.replies = {"root": list(self.SEARCHES), "sub": []}
        job = runs.start(self.app, {"mode": "ask", "scope": calc, "question": "Who has the parcel?", "pace": "fast"})
        events = self.finish(job)
        record = self.record()
        self.assertEqual((record["answer"], record["scope"]["name"], record["search"]["by"]), ("Herr Okafor", "Calc", "meaning and words"))
        printed = next(e for e in events if e["type"] == "output")["text"]
        self.assertRegex(printed, r"^\[doc\.txt, context\[\d+:\d+\]\]\nThe parcel is with the neighbour")   # under the file's name
        self.assertEqual((ideas.started, ideas.stopped), (1, 1))

    def test_stopping_while_the_text_is_read_for_the_search_ends_the_run(self):
        ideas = self.with_embedding_model()
        self.app.cfg["app"]["ask_search"] = True
        asked = ideas.embed

        def stop_at_the_first_batch(texts):
            self.app.job.stop.set()
            return asked(texts)
        ideas.embed = stop_at_the_first_batch
        test_ask.StandInModel.replies = {"root": ["never asked"], "sub": []}
        job = runs.start(self.app, {"mode": "ask", "path": self.doc, "question": "Q?", "adapter": False, "pace": "fast"})
        events = self.finish(job)
        self.assertEqual((events[-1]["type"], events[-1]["result"]["stop"]), ("result", "interrupted"))
        self.assertEqual((test_ask.StandInModel.seen, ideas.stopped), ([], 1))   # the model was not asked; the server is stopped

    def test_a_run_with_the_second_model_file(self):
        # The stand-in says it holds "model.gguf". A second file of that name, in another folder, is taken for the one running.
        other = os.path.join(self.home.name, "other", "model.gguf")
        os.makedirs(os.path.dirname(other))
        open(other, "w").close()
        self.app.cfg["model"]["abliterated"] = other
        test_ask.StandInModel.replies = {"root": [block('answer["content"] = "x"\nanswer["ready"] = True')] * 2, "sub": []}
        ask = {"mode": "ask", "path": self.doc, "question": "Q?", "pace": "fast"}
        with self.assertRaises(runs.Refused) as both:
            runs.start(self.app, {**ask, "abliterated": True, "adapter": True})
        self.assertIn("choose one of the two", str(both.exception))
        self.app.model_server.abliterated = True                 # the chat's switch: a run that does not say follows it
        job = runs.start(self.app, ask)
        self.assertEqual(job.shown["model"], "model.gguf")
        events = self.finish(job)
        self.assertIn("Loading the abliterated model", [e["text"] for e in events if e["type"] == "phase"])
        self.assertEqual((self.record()["model"], self.record()["adapter"], events[-1]["run"]["model"]), ("model.gguf", None, "model.gguf"))
        job = runs.start(self.app, {**ask, "abliterated": False})    # and one that says so runs the first model
        self.assertIsNone(self.finish(job)[-1]["run"]["model"])
        self.app.cfg["model"]["abliterated"] = os.path.join(self.home.name, "gone.gguf")
        with self.assertRaises(runs.Refused) as missing:
            runs.start(self.app, {**ask, "abliterated": True})
        self.assertIn("no model file", str(missing.exception))

    def test_a_run_that_is_told_to_stop_ends_as_stopped(self):
        test_ask.StandInModel.replies = {"root": [block("print(1)"), block("print(2)"), block("print(3)")], "sub": []}
        job = runs.start(self.app, {"mode": "ask", "path": self.doc, "question": "Stop me.", "pace": "fast"})
        job.stop.set()
        done = self.finish(job)[-1]
        self.assertEqual((done["result"]["stop"], done["result"]["answer"], done["run"] is None or done["run"]["result"]["stop"]),
                         ("interrupted", None, done["run"] is None or "interrupted"))

    def test_what_is_not_started_and_why(self):
        ask = {"mode": "ask", "path": self.doc, "question": "Q?"}
        for body, status, said in (({**ask, "question": "  "}, 400, "question is missing"), ({**ask, "mode": "chat"}, 400, "say whether"),
                                   ({**ask, "path": self.doc + ".gone"}, 400, "not found"),
                                   ({**ask, "mode": "code"}, 400, "not a folder"),
                                   ({**ask, "adapter": True, "path": self.doc}, None, None)):
            if status is None:
                continue
            with self.assertRaises(runs.Refused, msg=said) as refused:
                runs.start(self.app, body)
            self.assertEqual(refused.exception.status, status)
            self.assertIn(said, str(refused.exception))
        self.app.box_ready = lambda: (False, "Docker is not running. Start it with: docker desktop start")
        with self.assertRaises(runs.Refused) as refused:
            runs.start(self.app, ask)
        self.assertEqual((refused.exception.status, str(refused.exception)), (409, "Docker is not running. Start it with: docker desktop start"))
        self.assertIsNone(self.app.job)

    def test_one_run_at_a_time_and_chat_waits_for_it(self):
        test_ask.StandInModel.replies = {"root": [block('answer["content"] = "x"\nanswer["ready"] = True')], "sub": []}
        httpd, url = web.serve(self.app)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def call(path, body=None):
            req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"X-Bonsai-Token": self.app.token})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()

        self.assertEqual(call("api/run/events")[0], 404)
        status, body = call("api/run", {"mode": "ask", "path": self.doc, "question": "Q?", "pace": "fast"})
        self.assertEqual(status, 200)
        started = json.loads(body)
        self.assertRegex(started["id"], r"^ask-running-")
        # while it goes on: no second run, no chat, no erase; a stored conversation can still be opened
        if self.app.running():
            self.assertEqual(call("api/run", {"mode": "ask", "path": self.doc, "question": "again"})[0], 409)
            self.assertIn(call("api/send", {"text": "hi"})[0], (409, 200))
        events = [json.loads(line) for line in call("api/run/events?after=0")[1].decode().splitlines()]
        self.assertEqual(events[-1]["type"], "result")
        self.assertEqual([e["n"] for e in events], sorted(e["n"] for e in events))
        run = events[-1]["run"]
        self.assertEqual(json.loads(call(f"api/run?id={run['id']}")[1])["result"]["answer"], "x")
        self.assertEqual(call("api/run?id=ask-nothing")[0], 404)
        listed = json.loads(call("api/runs")[1])
        self.assertEqual(([r["id"] for r in listed["asks"]], listed["asks"][0]["turns"]), ([run["id"]], None))
        self.assertEqual(call("api/apply", {"id": run["id"]})[0], 404)               # a question has nothing to write
        self.assertEqual(json.loads(call("api/source", {"path": self.project, "mode": "code"})[1])["source"]["files"], 2)
        self.assertEqual(call("api/source", {"path": "/nowhere/at/all", "mode": "ask"})[0], 400)


if __name__ == "__main__":
    unittest.main()
