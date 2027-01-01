"""Tests for the trained adapter in the chat: how the model server is started and replaced, the
record of which adapter wrote a reply, and bringing an older database up to date."""

import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bonsai import config, server  # noqa: E402
from bonsai.session import Session  # noqa: E402
from bonsai.store import SCHEMA_VERSION, Store  # noqa: E402


class FakeClient:
    """Counts tokens by length and answers with a fixed reply."""

    def __init__(self, adapters=(), healthy=True):
        self._adapters = list(adapters)
        self._healthy = healthy

    def healthy(self):
        return self._healthy

    def adapters(self):
        if self._adapters == "error":
            raise OSError("no such endpoint")
        return self._adapters

    def count(self, text):
        return len(text) // 4 + 1

    def warm(self, text):
        return {}

    def generate(self, prompt, max_tokens, sampling=None, on_text=None):
        self.max_tokens = max_tokens
        self.sampling = sampling
        return {"text": "A reply.", "stop": "eos", "prompt_tokens": 50, "read_tokens": 10, "reused_tokens": 40,
                "read_ms": 5.0, "reply_tokens": 3, "reply_ms": 100.0, "first_token_ms": 20.0, "wall_ms": 130.0}


class InTempHome(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        os.environ["BONSAI_HOME"] = self.dir.name
        self.adapter = os.path.join(self.dir.name, "trained.gguf")
        open(self.adapter, "w").close()
        self.cfg = config.load({"model": {"adapter": self.adapter}})

    def tearDown(self):
        del os.environ["BONSAI_HOME"]
        self.dir.cleanup()


class HowAChatStarts(InTempHome):
    """The adapter is on when a chat starts, since 2026-12-13, unless the config or the command line says otherwise."""

    def test_the_defaults_have_the_adapter_on_for_the_chat_and_for_a_question(self):
        cfg = config.defaults()
        self.assertIs(cfg["chat"]["adapter"], True)
        self.assertIs(cfg["app"]["ask_adapter"], True)

    def test_with_nothing_said_the_chat_starts_with_the_adapter(self):
        self.assertEqual(server.adapter_at_start(self.cfg), (True, None))
        self.assertEqual(server.adapter_at_start(self.cfg, None), (True, None))

    def test_the_config_can_say_no(self):
        self.cfg["chat"]["adapter"] = False
        self.assertEqual(server.adapter_at_start(self.cfg), (False, None))
        self.assertEqual(server.adapter_at_start(self.cfg, True), (True, None))        # --adapter still says yes

    def test_plain_on_the_command_line_says_no(self):
        self.assertEqual(server.adapter_at_start(self.cfg, False), (False, None))

    def test_without_the_file_the_chat_starts_plain_and_says_nothing_of_it(self):
        self.cfg["model"]["adapter"] = self.adapter + ".missing"
        self.assertEqual(server.adapter_at_start(self.cfg), (False, None))

    def test_a_missing_file_is_spoken_of_when_the_adapter_was_asked_for_by_name(self):
        self.cfg["model"]["adapter"] = self.adapter + ".missing"
        on, line = server.adapter_at_start(self.cfg, True)
        self.assertFalse(on)
        self.assertIn("no adapter file at", line)
        self.assertIn("using the plain model", line)

    def test_it_is_off_with_the_other_model_which_it_was_not_trained_for(self):
        self.assertEqual(server.adapter_at_start(self.cfg, None, abliterated=True), (False, None))
        self.assertEqual(server.adapter_at_start(self.cfg, True, abliterated=True), (False, None))

    def test_the_command_line_passes_on_what_was_said(self):
        from bonsai import __main__ as entry, terminal, web
        said = []
        real = web.run, terminal.run
        web.run = lambda **kw: said.append(("window", kw["adapter"])) or 0
        terminal.run = lambda **kw: said.append(("terminal", kw["adapter"])) or 0
        try:
            for words in ([], ["--plain"], ["--adapter"], ["--terminal"], ["--terminal", "--plain"]):
                self.assertEqual(entry.main(words), 0)
            with self.assertRaises(SystemExit):                 # both at once is refused
                import contextlib, io
                with contextlib.redirect_stderr(io.StringIO()):
                    entry.main(["--plain", "--adapter"])
        finally:
            web.run, terminal.run = real
        self.assertEqual(said, [("window", None), ("window", False), ("window", True), ("terminal", None),
                                ("terminal", False)])


class StartingTheServer(InTempHome):
    def test_the_adapter_setting_is_expanded_and_only_counts_if_the_file_exists(self):
        self.assertFalse(config.load()["model"]["adapter"].startswith("~"))
        self.assertEqual(server.adapter_file(self.cfg), self.adapter)
        self.cfg["model"]["adapter"] = self.adapter + ".missing"
        self.assertIsNone(server.adapter_file(self.cfg))

    def test_the_command_line_names_the_adapter_only_when_asked(self):
        real, server.shutil.which = server.shutil.which, lambda name: "/usr/bin/llama-server"
        try:
            plain = server.command(self.cfg)
            trained = server.command(self.cfg, self.adapter)
        finally:
            server.shutil.which = real
        self.assertNotIn("--lora", plain)
        self.assertEqual(trained[trained.index("--lora") + 1], self.adapter)
        self.assertEqual(server.Server(self.cfg).adapter(), None)
        self.assertEqual(server.Server(self.cfg, adapter_on=True).adapter(), self.adapter)

    def test_a_running_server_is_used_only_if_it_has_the_wanted_setting(self):
        ours = [{"id": 0, "path": "/x/trained.gguf", "scale": 1.0}]
        cases = [(False, [], True), (False, ours, False), (True, ours, True), (True, [], False),
                 (True, [{"id": 0, "path": "/x/other.gguf", "scale": 1.0}], False),
                 (True, [{"id": 0, "path": "/x/trained.gguf", "scale": 0.0}], False),
                 (False, [{"id": 0, "path": "/x/trained.gguf", "scale": 0.0}], True),
                 (False, "error", True)]
        for wanted_on, loaded, expected in cases:
            s = server.Server(self.cfg, adapter_on=wanted_on)
            s.client = FakeClient(loaded)
            self.assertEqual(s._adapter_matches(), expected, (wanted_on, loaded))

    def test_switching_restarts_the_server_unless_it_already_matches(self):
        s = server.Server(self.cfg)
        s.client = FakeClient([])
        calls = []
        s.stop = lambda: calls.append("stop")
        s.ensure = lambda on_wait=None, timeout=180.0: calls.append("start")
        s.set_adapter(False)
        self.assertEqual(calls, [])                       # the plain model is what is running
        s.set_adapter(True)
        self.assertEqual((calls, s.adapter_on), (["stop", "start"], True))

    def test_switching_on_without_a_file_is_refused(self):
        self.cfg["model"]["adapter"] = self.adapter + ".missing"
        s = server.Server(self.cfg)
        with self.assertRaises(server.ServerStartError) as caught:
            s.set_adapter(True)
        self.assertIn("no adapter file at", str(caught.exception))
        self.assertFalse(s.adapter_on)

    def test_a_server_from_an_earlier_session_that_cannot_be_stopped_is_reported(self):
        s = server.Server(self.cfg, adapter_on=True)
        s.client = FakeClient([])                         # healthy, plain model, and no recorded process to stop
        real_sleep, real_clock = server.time.sleep, server.time.monotonic
        ticks = iter(range(0, 1000, 5))
        server.time.sleep, server.time.monotonic = lambda s_: None, lambda: next(ticks)
        try:
            with self.assertRaises(server.ServerStartError) as caught:
                s.ensure()
        finally:
            server.time.sleep, server.time.monotonic = real_sleep, real_clock
        self.assertIn("is running without the trained adapter and could not be replaced", str(caught.exception))


class RecordedServer(InTempHome):
    def test_a_recorded_process_id_only_counts_if_it_is_still_a_model_server(self):
        self.assertIsNone(server.recorded_pid("ask-server"))                 # nothing recorded
        config.server_pid_path("ask-server").write_text(str(os.getpid()))    # this test, not a llama-server
        self.assertIsNone(server.recorded_pid("ask-server"))
        self.assertIn("is no longer a llama-server; nothing stopped", server.stop_recorded_server("ask-server"))
        self.assertFalse(config.server_pid_path("ask-server").exists())
        self.assertEqual(server.stop_recorded_server("ask-server"), "no recorded server")
        self.assertIsNone(server.Server(self.cfg, name="ask-server").pid())

    def test_every_model_server_on_the_machine_is_found_but_the_embedding_one_and_the_one_set_aside(self):
        listing = ("    1 /sbin/launchd\n"
                   "  501 /opt/homebrew/bin/llama-server -m /m/model.gguf -c 8192 --port 8719\n"            # a chat
                   "  502 /opt/homebrew/bin/llama-server -m /m/model.gguf -c 49152 --port 8721 -np 2\n"     # a run
                   "  503 /opt/homebrew/bin/llama-server -m /m/embed.gguf --embedding --pooling last\n"    # a run's search
                   "  504 llama-server -m /tmp/check/model.gguf --port 8790\n"                              # a test's, elsewhere
                   "  505 /usr/bin/grep llama-server\n"
                   "  506 python3 measure/box_check.py --model llama-server\n")
        real = server.subprocess.run
        self.addCleanup(setattr, server.subprocess, "run", real)
        server.subprocess.run = lambda *a, **k: type("Listed", (), {"stdout": listing})()
        self.assertEqual(server.model_servers(), [501, 502, 504])
        self.assertEqual(server.model_servers(besides=501), [502, 504])
        said = server.held_elsewhere([502, 504])
        self.assertTrue(said.startswith("Another model server is running (process 502, 504): "), said)
        self.assertTrue(said.endswith("bin/bonsai --stop-server, or else kill -9 502 504"), said)


class WhichAdapterWroteAReply(InTempHome):
    def test_each_reply_is_logged_with_the_adapter_in_use(self):
        store = Store(os.path.join(self.dir.name, "t.db"))
        self.addCleanup(store.close)
        session = Session(self.cfg, store, FakeClient())
        session.send("first")
        session.adapter = "trained.gguf"
        result = session.send("second")
        self.assertEqual(result.stats["adapter"], "trained.gguf")
        stats = store.reply_stats(session.conversation_id)
        self.assertEqual([stats[k]["adapter"] for k in sorted(stats)], [None, "trained.gguf"])


class FakeThrottle:
    def __init__(self):
        self.calls = []

    def working(self, rest_ratio=None, say=None):
        from contextlib import nullcontext
        self.calls.append((rest_ratio, say))
        return nullcontext()


class LongReplies(InTempHome):
    def test_a_long_reply_gets_more_room_and_is_paced_and_a_normal_one_only_has_the_temperature_limit(self):
        store = Store(os.path.join(self.dir.name, "t.db"))
        self.addCleanup(store.close)
        client = FakeClient()
        session = Session(self.cfg, store, client)
        session.throttle = FakeThrottle()
        note = lambda text: None  # noqa: E731
        session.send("hello", on_notice=note)
        self.assertEqual((client.max_tokens, session.throttle.calls[-1]), (self.cfg["budget"]["reply_max"], (0, note)))
        self.assertEqual(client.sampling["presence_penalty"], 1.5)             # chat: do not repeat yourself
        session.send("write me a game", long=True)
        self.assertEqual((client.max_tokens, session.throttle.calls[-1]), (self.cfg["budget"]["long_max"], (None, None)))
        self.assertEqual((client.sampling["presence_penalty"], client.sampling["temperature"]), (0.0, 0.6))   # code must
        session.send("think about it", think=True, long=True)                  # thinking has its own budget
        self.assertEqual(client.max_tokens, self.cfg["budget"]["think_max"])

    def test_the_cooling_settings_reach_the_throttle(self):
        from bonsai.throttle import for_server
        s = server.Server(self.cfg)
        t = for_server(self.cfg, s, meter=None)
        self.assertEqual((t.burst_s, t.rest_ratio, t.max_temp, t.max_fan_rpm, t.max_hold_s), (1.0, 2.0, 75, 3000, 180))
        self.assertFalse(t.enabled)                                            # no server process yet
        self.assertGreater(self.cfg["budget"]["long_max"], self.cfg["budget"]["reply_max"])


class OlderDatabase(unittest.TestCase):
    def test_a_version_1_database_gains_the_column_and_a_copy_of_the_old_file_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pocket.db")
            when = datetime(2026, 11, 21, 12, 0, 0)
            store = Store(path)
            c = store.new_conversation(when)
            u = store.add_message(c, "user", "kept through the change", when, 5)
            store.log_turn(conversation_id=c, user_message_id=u, created_at=when, reply_tokens=7)
            store.close()
            db = sqlite3.connect(path)                    # make it look as version 1 wrote it
            db.executescript("alter table turns drop column adapter; alter table turns drop column model; "
                             "alter table conversations drop column archived_at; "
                             "alter table conversations drop column title; pragma user_version = 1;")
            db.close()

            store = Store(path)
            try:
                self.assertEqual(store.db.execute("pragma user_version").fetchone()[0], SCHEMA_VERSION)
                self.assertEqual([m["content"] for m in store.conversation_messages(c)], ["kept through the change"])
                a = store.add_message(c, "assistant", "new reply", when, 3)
                store.log_turn(conversation_id=c, user_message_id=u, assistant_message_id=a, created_at=when,
                               adapter="trained.gguf", model="other.gguf")
                self.assertEqual(store.reply_stats(c)[a]["adapter"], "trained.gguf")
                self.assertEqual(store.reply_stats(c)[a]["model"], "other.gguf")
            finally:
                store.close()
            old = sqlite3.connect(f"{path}.before-v{SCHEMA_VERSION}")
            try:
                self.assertEqual(old.execute("pragma user_version").fetchone()[0], 1)
                self.assertEqual(old.execute("select content from messages").fetchall(), [("kept through the change",)])
            finally:
                old.close()

    def test_a_database_from_a_newer_version_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pocket.db")
            Store(path).close()
            db = sqlite3.connect(path)
            db.execute(f"pragma user_version = {SCHEMA_VERSION + 1}")
            db.commit()
            db.close()
            with self.assertRaises(RuntimeError):
                Store(path)


if __name__ == "__main__":
    unittest.main()
