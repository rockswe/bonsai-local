"""The browser front end's server, tested without a model: a stand-in Session produces the replies.

Run from the project folder:  python3 -m unittest discover -s tests -v
"""

import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bonsai import config, web  # noqa: E402
from bonsai.session import MessageTooLong, TurnResult  # noqa: E402
from bonsai.store import Store  # noqa: E402


class FakeClient:
    def __init__(self):
        self.asleep = False

    def healthy(self):
        return True

    def sleeping(self):
        return self.asleep

    def props(self):
        return {"is_sleeping": self.asleep}


class FakeModelServer:
    def __init__(self):
        self.client = FakeClient()
        self.adapter_on = False
        self.switches = []
        self.fail_with = None

    def ensure(self, **_):
        return False

    def set_adapter(self, on, on_wait=None):
        if self.fail_with:
            raise self.fail_with
        self.switches.append(on)
        self.adapter_on = on


class FakeSession:
    """Replies with the pieces it is given, slowly enough that a test can interrupt it."""

    system_tokens = 60

    def __init__(self, store):
        self.store = store
        self.conversation_id = store.new_conversation()
        self.pieces = ["Hello", " there", "."]
        self.delay = 0.0

    adapter = None
    warmed = 0

    def wait(self):
        pass

    def warm_in_background(self, turn_id=None):
        self.warmed += 1

    def new_conversation(self):
        self.conversation_id = self.store.new_conversation()

    def open(self, conversation_id):
        self.conversation_id = conversation_id

    def send(self, text, think=False, on_text=None, on_reasoning=None, long=False, on_notice=None):
        self.asked_long = long
        if on_notice and text == "hot":
            on_notice("holding the model still to cool down (78 °C, fans 0 rpm)")
        if text == "too long":
            raise MessageTooLong("that message is 9,000 tokens; the most that fits is 7,000")
        now = datetime.now().replace(microsecond=0)
        user_id = self.store.add_message(self.conversation_id, "user", text, now, 10)
        got, stop = [], "eos"
        try:
            if think and on_reasoning:
                on_reasoning("thinking it over")
            for p in self.pieces:
                time.sleep(self.delay)
                on_text(p)
                got.append(p)
        except KeyboardInterrupt:
            stop = "interrupted"
        answer = "".join(got)
        assistant_id = self.store.add_message(self.conversation_id, "assistant", answer, now, 5, stop != "eos") if answer else None
        turn = self.store.log_turn(conversation_id=self.conversation_id, user_message_id=user_id,
                                   assistant_message_id=assistant_id, created_at=now, think=int(think),
                                   prompt_tokens=100, read_tokens=20, first_token_ms=300.0, reply_tokens=len(got),
                                   reply_ms=100.0, wall_ms=400.0, stop=stop, energy_j=12.0)
        return TurnResult(text=answer, reasoning="", stop=stop, cut_off=stop != "eos", trimmed=False, turn_id=turn)


class WebServer(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        os.environ["BONSAI_HOME"] = self.dir.name
        cfg = config.load()
        self.store = Store(config.db_path())
        self.session = FakeSession(self.store)
        self.app = web.App(cfg, FakeModelServer(), self.store, self.session, None)
        self.app.model_servers = lambda: []             # whatever this machine is running, no other model server is here
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(self.app))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.app.allowed_hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.close()
        self.dir.cleanup()
        del os.environ["BONSAI_HOME"]

    def call(self, path, body=None, token=True, host=None, raw=False):
        headers = {}
        if token:
            headers["X-Bonsai-Token"] = self.app.token if token is True else token
        if host:
            headers["Host"] = host
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                content = r.read()
                return r.status, (content if raw else json.loads(content)), r.headers
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}"), e.headers

    def stream(self, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/send", data=json.dumps(body).encode(),
                                     headers={"X-Bonsai-Token": self.app.token, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return [json.loads(line) for line in r.read().decode().splitlines() if line.strip()]

    # ------------------------------------------------------------------ the page and its guards

    def test_page_carries_the_token_and_a_strict_policy(self):
        status, html, headers = self.call("/classic", token=False, raw=True)
        self.assertEqual(status, 200)
        self.assertIn(self.app.token.encode(), html)
        self.assertNotIn(b"__TOKEN__", html)
        self.assertNotIn(b"__NONCE__", html)
        policy = headers["Content-Security-Policy"]
        self.assertIn("default-src 'none'", policy)
        self.assertIn("script-src 'nonce-", policy)
        self.assertNotIn("unsafe-inline", policy)

    def test_api_needs_the_token(self):
        self.assertEqual(self.call("/api/state", token=False)[0], 403)
        self.assertEqual(self.call("/api/state", token="wrong")[0], 403)
        self.assertEqual(self.call("/api/reset", body={}, token=False)[0], 403)
        self.assertEqual(self.call("/api/state")[0], 200)

    def test_requests_for_another_host_name_are_refused(self):
        # what a DNS-rebinding page would send
        self.assertEqual(self.call("/", token=False, host="evil.example:%d" % self.port)[0], 403)
        self.assertEqual(self.call("/classic", token=False, host="evil.example:%d" % self.port)[0], 403)
        self.assertEqual(self.call("/app.js", token=False, host="evil.example:%d" % self.port, raw=True)[0], 403)
        self.assertEqual(self.call("/api/state", host="evil.example")[0], 403)
        self.assertEqual(self.call("/api/state", host=f"localhost:{self.port}")[0], 200)

    def test_ping_identifies_the_app_without_a_token(self):
        status, body, _ = self.call("/api/ping", token=False)
        self.assertEqual((status, body["app"]), (200, "bonsai"))
        self.assertTrue(web.running_instance("127.0.0.1", self.port))

    def test_bad_bodies_are_rejected(self):
        self.assertEqual(self.call("/api/send", body={"text": "   "})[0], 400)
        self.assertEqual(self.call("/api/send", body={"text": 5})[0], 400)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/send", data=b"[1, 2]",
                                     headers={"X-Bonsai-Token": self.app.token})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(cm.exception.code, 400)

    # ------------------------------------------------------------------ chatting

    def test_send_streams_pieces_then_the_new_state(self):
        events = self.stream({"text": "hi"})
        self.assertEqual([e["piece"] for e in events if e["type"] == "text"], ["Hello", " there", "."])
        done = events[-1]
        self.assertEqual((done["type"], done["stop"]), ("done", "eos"))
        messages = done["state"]["messages"]
        self.assertEqual([(m["role"], m["content"]) for m in messages], [("user", "hi"), ("assistant", "Hello there.")])
        self.assertEqual(messages[1]["stats"]["read_tokens"], 20)
        context = done["state"]["context"]
        self.assertEqual(context["window_tokens"], 60 + 10 + 5)  # system prompt + both messages
        self.assertEqual((context["messages_in_window"], context["messages_total"]), (2, 2))

    def test_thinking_arrives_as_separate_events(self):
        events = self.stream({"text": "hi", "think": True})
        self.assertEqual([e["type"] for e in events], ["reasoning", "text", "text", "text", "done"])

    def test_a_trimmed_message_is_marked_as_outside_the_window(self):
        self.stream({"text": "first"})
        self.stream({"text": "second"})
        ids = [m["id"] for m in self.store.conversation_messages(self.session.conversation_id)]
        self.store.set_window_start(self.session.conversation_id, ids[2])
        state = self.call("/api/state")[1]
        self.assertEqual([m["in_window"] for m in state["messages"]], [False, False, True, True])
        self.assertEqual(state["context"]["window_tokens"], 60 + 15)

    def test_stop_interrupts_a_reply_and_keeps_what_arrived(self):
        self.session.pieces = ["a"] * 200
        self.session.delay = 0.02
        result = {}
        t = threading.Thread(target=lambda: result.update(events=self.stream({"text": "go"})))
        t.start()
        time.sleep(0.3)
        self.assertEqual(self.call("/api/send", body={"text": "second"})[0], 409)  # one reply at a time
        self.assertEqual(self.call("/api/new", body={})[0], 409)
        self.assertEqual(self.call("/api/stop", body={})[0], 200)
        t.join(timeout=10)
        done = result["events"][-1]
        self.assertEqual(done["stop"], "interrupted")
        kept = done["state"]["messages"][-1]
        self.assertTrue(0 < len(kept["content"]) < 200 and kept["cut_off"])
        self.assertFalse(self.app.generating.locked())

    def test_a_message_that_is_too_long_is_reported_not_crashed(self):
        events = self.stream({"text": "too long"})
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("9,000 tokens", events[-1]["message"])
        self.assertFalse(self.app.generating.locked())

    def test_a_sleeping_model_is_announced(self):
        self.app.model_server.client.asleep = True
        events = self.stream({"text": "hi"})
        self.assertEqual(events[0]["type"], "notice")
        self.assertTrue(self.call("/api/live")[1]["model_sleeping"])

    # ------------------------------------------------------------------ new conversation and erase

    def test_new_conversation_keeps_the_old_one_in_the_store(self):
        self.stream({"text": "hi"})
        state = self.call("/api/new", body={})[1]
        self.assertEqual(state["messages"], [])
        self.assertEqual((state["store"]["messages"], state["store"]["conversations"]), (2, 2))

    def test_erase_removes_everything_including_the_search_index(self):
        self.stream({"text": "the staging server listens on 8443"})
        self.assertTrue(self.store.db.execute(
            "select count(*) from messages_fts where messages_fts match 'staging'").fetchone()[0])
        state = self.call("/api/reset", body={})[1]
        self.assertEqual((state["store"]["messages"], state["messages"]), (0, []))
        self.assertEqual(state["store"]["conversations"], 1)  # just the fresh, empty one
        for table in ("messages", "turns"):
            self.assertEqual(self.store.db.execute(f"select count(*) from {table}").fetchone()[0], 0)
        self.assertEqual(self.store.db.execute(
            "select count(*) from messages_fts where messages_fts match 'staging'").fetchone()[0], 0)
        # gone from the files on disk, not just unlinked inside them
        for suffix in ("", "-wal"):
            path = str(config.db_path()) + suffix
            if os.path.exists(path):
                with open(path, "rb") as f:
                    self.assertFalse(b"staging server listens" in f.read(), f"erased text still in {path}")
        # and the store still works afterwards
        self.assertEqual(self.stream({"text": "hello again"})[-1]["type"], "done")

    def test_one_conversation_is_deleted_and_the_others_stay(self):
        self.stream({"text": "the staging server listens on 8443"})
        first = self.app.session.conversation_id
        self.call("/api/new", body={})
        self.stream({"text": "the lighthouse keeper waters the plants"})
        second = self.app.session.conversation_id
        self.assertEqual(self.call("/api/delete", body={})[0], 400)
        self.assertEqual(self.call("/api/delete", body={"id": 9999})[0], 404)
        # one that is not open: what is open stays as it is
        status, state, _ = self.call("/api/delete", body={"id": first})
        self.assertEqual(status, 200)
        self.assertEqual((state["conversation_id"], len(state["messages"]), state["store"]["messages"]), (second, 2, 2))
        self.assertEqual([c["id"] for c in self.call("/api/conversations")[1]["list"]], [second])
        self.assertEqual(self.store.db.execute("select count(*) from turns").fetchone()[0], 1)
        found = lambda word: self.call(f"/api/search?q={word}")[1]["messages"]  # noqa: E731
        self.assertEqual((found("staging"), found("lighthouse")), (0, 1))
        self.assertEqual(self.store.db.execute(
            "select count(*) from messages_fts where messages_fts match 'staging'").fetchone()[0], 0)
        # gone from the files on disk, not just unlinked inside them; what was kept is still there
        held = b""
        for suffix in ("", "-wal"):
            path = str(config.db_path()) + suffix
            if os.path.exists(path):
                with open(path, "rb") as f:
                    held += f.read()
        self.assertFalse(b"staging server listens" in held)
        self.assertTrue(b"lighthouse keeper" in held)
        # the one that is open: a new, empty conversation follows it
        state = self.call("/api/delete", body={"id": second})[1]
        self.assertEqual((state["messages"], state["store"]["messages"]), ([], 0))
        self.assertTrue(self.store.has_conversation(state["conversation_id"]))
        self.assertEqual(self.call("/api/conversations")[1]["list"], [])
        self.assertEqual(self.stream({"text": "hello again"})[-1]["type"], "done")

    def test_a_conversation_goes_to_the_archive_and_comes_back(self):
        self.stream({"text": "the staging server listens on 8443"})
        first = self.app.session.conversation_id
        self.call("/api/new", body={})
        self.stream({"text": "the lighthouse keeper waters the plants"})
        second = self.app.session.conversation_id
        ids = lambda: (lambda got: ([c["id"] for c in got["list"]], [c["id"] for c in got["archive"]["list"]]))(  # noqa: E731
            self.call("/api/conversations")[1])
        self.assertEqual(ids(), ([second, first], []))
        self.assertEqual(self.call("/api/archive", body={"id": first})[0], 400)
        self.assertEqual(self.call("/api/archive", body={"id": 9999, "on": True})[0], 404)
        # one that is not open: it leaves the list, nothing of it is lost, and a search still finds it
        state = self.call("/api/archive", body={"id": first, "on": True})[1]
        self.assertEqual((state["conversation_id"], state["archived"], state["store"]["messages"]), (second, False, 4))
        self.assertEqual(ids(), ([second], [first]))
        hit = self.call("/api/search?q=staging")[1]["hits"][0]
        self.assertEqual((hit["conversation_id"], hit["archived"]), (first, True))
        self.assertFalse(self.call("/api/search?q=lighthouse")[1]["hits"][0]["archived"])
        # it is not the one a new start goes on with, however recent
        self.store.set_archived(second, True)
        self.assertIsNone(self.store.conversation_to_resume(60))
        self.store.set_archived(second, False)
        self.assertEqual(self.store.conversation_to_resume(60), second)
        # opened from the archive it says so, and a message written in it brings it back to the list
        self.assertTrue(self.call("/api/open", body={"id": first})[1]["archived"])
        self.assertEqual(self.stream({"text": "and what about port 8080?"})[-1]["type"], "done")
        self.assertFalse(self.call("/api/state")[1]["archived"])
        self.assertEqual(ids(), ([first, second], []))
        # the one that is open: a new, empty conversation follows it; and it can be put back
        state = self.call("/api/archive", body={"id": first, "on": True})[1]
        self.assertEqual((state["messages"], state["archived"]), ([], False))
        self.assertEqual(ids(), ([second], [first]))
        self.call("/api/archive", body={"id": first, "on": False})
        self.assertEqual(ids(), ([first, second], []))

    def test_a_conversation_is_given_a_name_and_can_lose_it_again(self):
        self.stream({"text": "the staging server listens on 8443"})
        c = self.app.session.conversation_id
        title = lambda: self.call("/api/conversations")[1]["list"][0]["title"]  # noqa: E731
        self.assertEqual((title(), self.call("/api/state")[1]["title"]), ("the staging server listens on 8443", None))
        self.assertEqual(self.call("/api/rename", body={"id": c})[0], 400)
        self.assertEqual(self.call("/api/rename", body={"id": 9999, "title": "x"})[0], 404)
        self.assertEqual(self.call("/api/rename", body={"id": c, "title": "  Ports of\n the staging box  "})[1],
                         {"title": "Ports of the staging box"})
        self.assertEqual((title(), self.call("/api/state")[1]["title"]), ("Ports of the staging box", "Ports of the staging box"))
        # the messages are as they were, and a search goes through them, not through the name
        self.assertEqual(self.call("/api/state")[1]["messages"][0]["content"], "the staging server listens on 8443")
        self.assertEqual((self.call("/api/search?q=staging%20server")[1]["messages"], self.call("/api/search?q=Ports")[1]["messages"]), (1, 0))
        # it can be given while a reply is written; and an empty name gives the first message back
        self.assertTrue(self.app.generating.acquire(blocking=False))
        try:
            self.assertEqual(self.call("/api/rename", body={"id": c, "title": "x" * 300})[1], {"title": "x" * 200})
        finally:
            self.app.generating.release()
        self.assertEqual(self.call("/api/rename", body={"id": c, "title": "   "})[1], {"title": None})
        self.assertEqual(title(), "the staging server listens on 8443")

    def test_the_list_is_cut_at_a_number_the_window_can_raise(self):
        for n in range(3):
            self.stream({"text": f"conversation number {n}"})
            self.call("/api/new", body={})
        self.store.set_archived(1, True)
        got = self.call("/api/conversations?limit=1")[1]
        self.assertEqual((len(got["list"]), got["more"], len(got["archive"]["list"]), got["archive"]["more"]), (1, 1, 1, 0))
        got = self.call("/api/conversations?limit=2&archived=1")[1]
        self.assertEqual((len(got["list"]), got["more"]), (2, 0))
        self.assertEqual(len(self.call("/api/conversations?limit=nonsense")[1]["list"]), 2)

    def test_what_is_erased_is_erased_from_the_copies_made_before_a_change_of_layout(self):
        self.stream({"text": "the staging server listens on 8443"})
        first = self.app.session.conversation_id
        self.call("/api/new", body={})
        self.stream({"text": "the lighthouse keeper waters the plants"})
        copy = str(config.db_path()) + ".before-v4"
        with open(copy + "-wal", "wb"):                    # a side file of a copy is not taken for a copy
            pass
        other = sqlite3.connect(copy)
        with other:
            self.store.db.backup(other)
        other.close()

        def held() -> bytes:
            found = b""
            for end in ("", "-wal"):
                if os.path.exists(copy + end):
                    with open(copy + end, "rb") as f:
                        found += f.read()
            return found
        self.assertTrue(b"staging server listens" in held())
        self.assertEqual(self.call("/api/delete", body={"id": first})[0], 200)
        self.assertFalse(b"staging server listens" in held())
        self.assertTrue(b"lighthouse keeper" in held())       # the rest of the copy is as it was
        self.assertEqual(self.call("/api/reset", body={})[0], 200)
        self.assertFalse(os.path.exists(copy))

    def test_no_conversation_is_deleted_while_a_reply_is_written(self):
        self.stream({"text": "hi"})
        self.assertTrue(self.app.generating.acquire(blocking=False))
        try:
            self.assertEqual(self.call("/api/delete", body={"id": self.app.session.conversation_id})[0], 409)
        finally:
            self.app.generating.release()
        self.assertEqual(self.store.message_count(), 2)

    def test_a_second_start_opens_the_running_page_instead_of_starting_again(self):
        opened = []
        real_open, web.webbrowser.open = web.webbrowser.open, opened.append
        try:
            self.assertEqual(web.run(port=self.port), 0)
            self.assertEqual(web.run(port=self.port, open_browser=False), 0)
        finally:
            web.webbrowser.open = real_open
        self.assertEqual(opened, [f"http://127.0.0.1:{self.port}/"])

    def test_a_long_reply_can_be_asked_for_and_a_cooling_hold_is_announced(self):
        self.stream({"text": "write a game", "long": True})
        self.assertTrue(self.session.asked_long)
        self.stream({"text": "hi"})
        self.assertFalse(self.session.asked_long)
        self.stream({"text": "hi", "long": True, "think": True})              # thinking has its own budget
        self.assertFalse(self.session.asked_long)
        events = self.stream({"text": "hot"})
        self.assertIn({"type": "notice", "message": "Holding the model still to cool down (78 °C, fans 0 rpm)."}, events)
        self.assertEqual(self.call("/api/state")[1]["context"]["long_max"], 4000)
        self.assertIn('id="long"', self.call("/classic", raw=True)[1].decode())

    def test_the_adapter_switch(self):
        adapter = os.path.join(self.dir.name, "trained.gguf")
        open(adapter, "w").close()
        self.app.cfg["model"]["adapter"] = adapter
        _, state, _ = self.call("/api/state")
        self.assertEqual(state["adapter"], {"available": True, "on": False, "name": "trained.gguf"})
        code, state, _ = self.call("/api/adapter", {"on": True})
        self.assertEqual((code, state["adapter"]["on"]), (200, True))
        self.assertEqual((self.app.model_server.switches, self.session.adapter, self.session.warmed),
                         ([True], "trained.gguf", 1))
        code, state, _ = self.call("/api/adapter", {"on": False})
        self.assertEqual((code, state["adapter"]["on"], self.session.adapter), (200, False, None))

    def test_the_adapter_switch_refuses_bad_requests_and_reports_failures(self):
        self.assertEqual(self.call("/api/adapter", {"on": "yes"})[0], 400)
        self.assertEqual(self.call("/api/adapter", {"on": True}, token=False)[0], 403)
        self.app.generating.acquire()
        try:
            self.assertEqual(self.call("/api/adapter", {"on": True})[0], 409)
        finally:
            self.app.generating.release()
        self.app.model_server.fail_with = web.ServerStartError("no adapter file at /nowhere")
        code, body, _ = self.call("/api/adapter", {"on": True})
        self.assertEqual((code, body["error"]), (500, "Model server problem: no adapter file at /nowhere"))
        self.assertFalse(self.app.generating.locked())

    def test_without_an_adapter_file_the_switch_is_not_offered(self):
        self.app.cfg["model"]["adapter"] = os.path.join(self.dir.name, "missing.gguf")
        self.assertEqual(self.call("/api/state")[1]["adapter"], {"available": False, "on": False, "name": None})
        page = self.call("/classic", raw=True)[1].decode()
        self.assertIn('id="adapter-section" hidden', page)

    def test_quit_sets_the_shutdown_flag(self):
        self.assertEqual(self.call("/api/quit", body={})[0], 200)
        self.assertTrue(self.app.shutdown_requested.is_set())


if __name__ == "__main__":
    unittest.main()
