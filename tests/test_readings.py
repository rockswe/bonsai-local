"""What the model has read of a conversation, kept on disk (bonsai/readings.py): the files and their
notes, when a session writes one and when it takes one back, and what the window says and removes.

No model is needed: the stand-in of measure/standin.py speaks llama-server's interface, the calls
that write a slot to a file and take it back among them, and forgets what it held when it is
unloaded or let go while idle, as the real one does.

Run from the project folder:  python3 -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "measure"))

import standin  # noqa: E402
from bonsai import config, readings, web  # noqa: E402
from bonsai.client import Client  # noqa: E402
from bonsai.session import Session  # noqa: E402
from bonsai.store import Store  # noqa: E402

LONG = "Tell me about the lighthouse. " + "It stood on the last rock before the open sea. " * 60      # about 730 tokens


class Home(unittest.TestCase):
    """A data folder of its own for each test."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        saved = os.environ.get("BONSAI_HOME")
        os.environ["BONSAI_HOME"] = self.dir.name
        self.addCleanup(lambda: os.environ.__setitem__("BONSAI_HOME", saved) if saved is not None
                        else os.environ.pop("BONSAI_HOME", None))


# ---------------------------------------------------------------------- the files and their notes

class TheFiles(Home):
    def setUp(self):
        super().setUp()
        self.kept = readings.Readings(min_free_mb=0)
        self.under = {"model": ["m.gguf", 10, 1], "adapter": None, "extra_args": []}

    def write(self, conversation, text, size=1000, under=None):
        name = self.kept.begin(conversation)
        (self.kept.folder / name).write_bytes(b"x" * size)
        return self.kept.written(conversation, text, under or self.under, tokens=len(text) // 4)

    def test_a_reading_is_found_for_a_prompt_that_starts_with_its_text(self):
        self.write(3, "system\nhello\nhi there")
        self.assertEqual(self.kept.find(3, "system\nhello\nhi there\nand more", self.under)["chars"], 21)
        self.assertEqual(self.kept.find(3, "system\nhello\nhi there", self.under)["chars"], 21)

    def test_it_is_not_found_for_another_text_model_or_conversation(self):
        self.write(3, "system\nhello\nhi there")
        self.assertIsNone(self.kept.find(3, "system\nhello\nhi THERE and more", self.under))     # the text differs inside it
        self.assertIsNone(self.kept.find(3, "system\nhello", self.under))                         # the prompt is shorter than it
        self.assertIsNone(self.kept.find(3, "system\nhello\nhi there", {**self.under, "model": ["m.gguf", 11, 1]}))
        self.assertIsNone(self.kept.find(3, "system\nhello\nhi there", {**self.under, "adapter": ["a.gguf", 5, 1]}))
        self.assertIsNone(self.kept.find(4, "system\nhello\nhi there", self.under))

    def test_the_stamp_follows_the_model_file_the_adapter_and_the_server_settings(self):
        cfg = config.load()
        model = Path(self.dir.name) / "model.gguf"
        model.write_bytes(b"1234")
        first = readings.stamp(cfg, str(model), None)
        self.assertEqual(first, readings.stamp(cfg, str(model), None))
        model.write_bytes(b"12345")
        self.assertNotEqual(first, readings.stamp(cfg, str(model), None))                    # the file was replaced
        self.assertNotEqual(readings.stamp(cfg, str(model), None), readings.stamp(cfg, str(model), str(model)))
        cfg["server"]["extra_args"] = ["-ctk", "q8_0"]
        self.assertEqual(readings.stamp(cfg, str(model), None)["extra_args"], ["-ctk", "q8_0"])

    def test_a_reading_cut_short_leaves_the_older_one_in_place(self):
        self.write(3, "system\nhello")
        name = self.kept.begin(3)
        (self.kept.folder / name).write_bytes(b"half")                # the server stopped mid-way: no `written`
        self.assertEqual(self.kept.find(3, "system\nhello\nmore", self.under)["chars"], 12)
        self.kept.abandon(3)
        self.assertEqual(sorted(p.name for p in self.kept.folder.iterdir()), ["c3.bin", "c3.json"])

    def test_a_file_without_its_note_counts_as_not_there(self):
        self.kept.ready()
        (self.kept.folder / "c3.bin").write_bytes(b"x")
        self.assertIsNone(self.kept.note(3))
        self.write(5, "text")
        (self.kept.folder / "c5.bin").unlink()
        self.assertIsNone(self.kept.note(5))                           # and a note without its file likewise

    def test_past_the_size_limit_the_ones_used_longest_ago_go_first(self):
        self.kept.max_mb = 2500 / (1024 * 1024)                        # room for two of 1,000 bytes
        for n in (1, 2):
            self.write(n, f"text {n}")
            os.utime(self.kept.folder / f"c{n}.bin", (1000 + n, 1000 + n))
        self.write(3, "text 3")
        self.assertEqual(self.kept.used()["files"], 2)
        self.assertIsNone(self.kept.note(1))                           # the oldest went
        self.kept.used_now(2)                                          # taken back just now: 3 is the older one then
        os.utime(self.kept.folder / "c3.bin", (1500, 1500))
        self.write(4, "text 4")
        self.assertEqual([n for n in (2, 3, 4) if self.kept.note(n)], [2, 4])

    def test_one_larger_than_the_limit_is_not_kept(self):
        self.kept.max_mb = 500 / (1024 * 1024)
        self.write(1, "text", size=1000)
        self.assertEqual(self.kept.used(), {"files": 0, "bytes": 0})

    def test_no_reading_is_begun_on_a_full_disk(self):
        full = readings.Readings(min_free_mb=10 ** 12)
        self.assertIsNone(full.begin(1))

    def test_forgetting_removes_the_file_and_its_note(self):
        self.write(1, "one")
        self.write(2, "two")
        self.kept.forget(1)
        self.assertEqual(sorted(p.name for p in self.kept.folder.iterdir()), ["c2.bin", "c2.json"])
        self.kept.forget_all()
        self.assertEqual(list(self.kept.folder.iterdir()), [])

    def test_tidying_removes_what_belongs_to_no_stored_conversation_and_what_is_not_whole(self):
        for n in (1, 2, 3):
            self.write(n, f"text {n}")
        (self.kept.folder / "c3.json").unlink()
        (self.kept.folder / "c9.new.bin").write_bytes(b"x")
        (self.kept.folder / "stray.txt").write_text("x")
        self.kept.tidy({2, 3})
        self.assertEqual(sorted(p.name for p in self.kept.folder.iterdir()), ["c2.bin", "c2.json"])

    def test_only_this_user_may_read_them(self):
        self.write(1, "one")
        self.assertEqual(os.stat(self.kept.folder).st_mode & 0o777, 0o700)
        self.assertEqual(os.stat(self.kept.folder / "c1.bin").st_mode & 0o777, 0o600)


# ---------------------------------------------------------------------- a session writes one and takes one back

class ASession(Home):
    def setUp(self):
        super().setUp()
        self.cfg = config.load()
        self.cfg["chat"]["keep_reading"] = "on"
        self.store = Store(config.db_path())
        self.addCleanup(self.store.close)
        self.model = standin.Model("model.gguf", speed=4000)
        self.addCleanup(self.model.close)
        self.kept = readings.Readings(min_free_mb=0)
        self.model.slot_save_path = str(self.kept.ready())
        self.under = {"model": ["model.gguf", 1, 1], "adapter": None, "extra_args": []}
        self.session = self.new_session()

    def new_session(self, conversation=None):
        session = Session(self.cfg, self.store, Client(self.model.url), conversation_id=conversation)
        session.readings, session.made_under = self.kept, lambda: self.under
        session.keep_after = 3600                                       # nothing is written by itself unless a test says so
        self.addCleanup(session._quiet)
        return session

    def unload(self):
        """The model goes and comes back, as after an unload: the server holds nothing."""
        self.model.cached = {}
        self.session.lost()

    def test_a_reply_is_kept_and_taken_back_so_the_next_turn_reads_only_what_is_new(self):
        first = self.session.send(LONG)
        self.assertGreater(first.stats["read_tokens"], 700)
        note = self.session.keep()
        self.assertEqual(note["tokens"], standin.count(self.model.cached[0]))
        self.assertTrue((self.kept.folder / f"c{self.session.conversation_id}.bin").is_file())
        self.unload()
        self.assertTrue(self.session.kept())
        back = self.session.restore()
        self.assertEqual(back["tokens"], note["tokens"])
        second = self.session.send("And who kept it?")
        self.assertLess(second.stats["read_tokens"], 40)                # the new message, and nothing of what came before
        self.assertGreater(second.stats["reused_tokens"], 700)

    def test_without_it_the_whole_conversation_is_read_again(self):
        self.cfg["chat"]["keep_reading"] = "off"
        self.session.send(LONG)
        self.assertIsNone(self.session.keep())
        self.unload()
        self.assertFalse(self.session.kept())
        self.assertIsNone(self.session.restore())
        self.assertGreater(self.session.send("And who kept it?").stats["read_tokens"], 700)
        self.assertEqual(self.kept.used()["files"], 0)

    def test_not_decided_yet_counts_as_not_kept(self):
        self.cfg["chat"]["keep_reading"] = "ask"
        self.session.send(LONG)
        self.assertIsNone(self.session.keep())
        self.assertEqual(self.model.saves, 0)

    def test_it_is_written_once_and_again_only_after_the_next_reply(self):
        self.session.send(LONG)
        self.assertIsNotNone(self.session.keep())
        self.assertIsNone(self.session.keep())
        self.assertEqual(self.model.saves, 1)
        self.session.send("more")
        self.assertIsNotNone(self.session.keep())
        self.assertEqual(self.model.saves, 2)

    def test_it_is_written_by_itself_once_the_conversation_has_been_quiet(self):
        self.session.keep_after = 0.15
        self.session.send(LONG)
        self.assertEqual(self.model.saves, 0)
        deadline = time.monotonic() + 5
        while not self.session.kept() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.model.saves, 1)
        self.assertTrue(self.session.kept())

    def test_it_is_written_before_the_server_lets_the_model_go_by_itself(self):
        self.cfg["server"]["sleep_idle_seconds"] = 30                   # less than half a minute of quiet is left: at once
        self.session.keep_after = 3600
        self.session.send(LONG)
        deadline = time.monotonic() + 5
        while self.model.saves == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.model.saves, 1)

    def test_a_message_that_is_refused_does_not_stop_a_reading_that_waits(self):
        self.session.send(LONG)
        self.session.keep_after = 0.15
        with self.assertRaises(Exception):
            self.session.send("x" * 200_000)                            # too long for the window
        deadline = time.monotonic() + 5
        while self.model.saves == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.model.saves, 1)

    def test_a_reply_that_thought_first_is_not_kept(self):
        # the reasoning is in the slot and not in the next prompt, so the server could not go on from it
        self.session.send("What is 17 plus 26?", think=True)
        self.assertIsNone(self.session.keep())
        self.assertEqual(self.model.saves, 0)

    def test_a_reply_that_was_stopped_is_not_kept(self):
        def stop(piece):
            raise KeyboardInterrupt
        self.session.send("Tell me a story", on_text=stop)
        self.assertIsNone(self.session.keep())

    def test_what_was_read_ahead_is_kept_too_when_the_model_is_about_to_go(self):
        # asked of the real model on 2026-12-13: after such a slot was taken back, the next turn read 43 tokens
        self.session.send(LONG)
        self.session.keep()
        self.unload()
        self.kept.forget(self.session.conversation_id)
        self.session.warm_in_background()                               # nothing to take back: the conversation is read ahead
        self.session.wait()
        self.assertEqual(self.model.restores, 0)
        self.assertIsNotNone(self.session.keep())
        self.unload()
        self.assertIsNotNone(self.session.restore())
        self.assertLess(self.session.send("And who kept it?").stats["read_tokens"], 40)

    def test_a_conversation_that_was_only_opened_and_left_is_not_written(self):
        self.session.send(LONG)
        first = self.session.conversation_id
        self.session.new_conversation()
        self.assertEqual(self.model.saves, 1)                           # a reply ended it: written on leaving
        self.kept.forget(first)
        self.unload()
        self.session.open(first)
        self.session.warm_in_background()                               # read ahead, and looked at
        self.session.wait()
        self.session.new_conversation()
        self.assertEqual(self.model.saves, 1)                           # nothing was said in it: not written on leaving

    def test_after_a_trim_the_window_that_was_read_again_is_kept(self):
        self.cfg["budget"].update(window_high=900, window_low=300)
        self.session.send(LONG)
        self.assertTrue(self.session.send("Another thing. " + LONG).trimmed)
        self.session.wait()                                             # the shorter window is read again in the background
        self.assertIsNotNone(self.session.keep())
        self.unload()
        self.assertIsNotNone(self.session.restore())
        self.assertLess(self.session.send("And who kept it?").stats["read_tokens"], 40)

    def test_an_empty_conversation_is_not_kept(self):
        self.assertIsNone(self.session.keep())

    def test_opening_another_conversation_keeps_the_one_that_is_left_and_coming_back_takes_it_back(self):
        self.session.send(LONG)
        first = self.session.conversation_id
        self.session.new_conversation()
        self.assertEqual(self.model.saves, 1)
        self.session.warm_in_background()
        self.session.wait()
        self.session.send("Something else altogether")
        self.session.open(first)
        self.assertEqual(self.model.saves, 2)                           # the second one was kept on leaving it, too
        self.session.warm_in_background()
        self.session.wait()
        self.assertEqual(self.model.restores, 1)
        self.assertLess(self.session.send("And who kept it?").stats["read_tokens"], 40)

    def test_a_new_start_takes_the_reading_back_in_place_of_reading(self):
        self.session.send(LONG)
        self.session.keep()
        self.model.cached = {}                                          # bonsai ended and was started again
        again = self.new_session(self.session.conversation_id)
        again.warm_in_background()
        again.wait()
        self.assertEqual(self.model.restores, 1)
        self.assertLess(again.send("And who kept it?").stats["read_tokens"], 40)

    def test_a_reading_made_under_another_model_is_read_again_and_written_anew(self):
        self.session.send(LONG)
        self.session.keep()
        self.unload()
        self.under = {**self.under, "adapter": ["adapter.gguf", 5, 5]}  # the adapter was switched on meanwhile
        self.assertFalse(self.session.kept())
        self.assertIsNone(self.session.restore())
        self.assertGreater(self.session.send("And who kept it?").stats["read_tokens"], 700)
        self.assertEqual(self.session.keep()["stamp"], self.under)

    def test_after_a_trim_the_old_reading_no_longer_fits_and_is_not_used(self):
        self.cfg["budget"].update(window_high=900, window_low=300)
        self.session.send(LONG)
        self.session.keep()
        result = self.session.send("Another thing. " + LONG)            # past the high mark: the oldest exchange leaves
        self.assertTrue(result.trimmed)
        self.session.wait()
        self.assertFalse(self.session.kept())
        self.unload()
        self.assertIsNone(self.session.restore())

    def test_a_server_started_without_the_folder_keeps_nothing_and_says_nothing(self):
        self.session.send(LONG)
        self.model.slot_save_path = None
        self.assertIsNone(self.session.keep())
        self.assertEqual(self.kept.used()["files"], 0)

    def test_a_slot_that_something_else_used_meanwhile_is_not_written_under_this_conversation(self):
        self.session.send(LONG)
        self.session.keep()
        self.session.send("more")
        self.model.cached[0] = "another chat's short prompt"            # the terminal's chat shares the server with the window's
        before = self.kept.note(self.session.conversation_id)
        self.assertIsNone(self.session.keep())
        self.assertEqual(self.kept.note(self.session.conversation_id), before)
        self.assertTrue(self.session.kept())                            # the older reading is still there, and still fits

    def test_a_file_the_server_cannot_use_is_removed_and_the_conversation_read_again(self):
        self.session.send(LONG)
        self.session.keep()
        (self.kept.folder / f"c{self.session.conversation_id}.bin").write_text("not a reading")
        self.unload()
        self.assertIsNone(self.session.restore())
        self.assertEqual(self.kept.used()["files"], 0)
        self.assertGreater(self.session.send("And who kept it?").stats["read_tokens"], 700)

    def test_nothing_is_asked_of_a_model_that_was_let_go_while_idle(self):
        self.session.send(LONG)
        self.model.asleep = True
        self.assertIsNone(self.session.keep())                          # writing it now would load the model again, for nothing
        self.assertTrue(self.model.asleep)

    def test_a_model_let_go_while_idle_is_woken_by_taking_the_reading_back(self):
        self.session.send(LONG)
        self.session.keep()
        self.model.asleep = True
        self.session.lost()
        self.assertIsNotNone(self.session.restore())
        self.assertFalse(self.model.asleep)
        self.assertLess(self.session.send("And who kept it?").stats["read_tokens"], 40)


# ---------------------------------------------------------------------- the window: what it says, asks and removes

class TheWindow(Home):
    def setUp(self):
        super().setUp()
        self.app, self.model, runs = standin.build(self.dir.name, speed=4000)
        self.app.model_server.load_seconds = 0.0
        self.addCleanup(self.model.close)
        self.addCleanup(runs.close)
        self.addCleanup(self.app.store.close)
        self.addCleanup(self.app.close)
        self.httpd, self.url = web.serve(self.app)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.app.load()
        deadline = time.monotonic() + 10
        while (self.app.session is None or self.app.loading) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.app.session.wait()
        self.app.session.keep_after = 3600
        self.addCleanup(lambda: self.app.session._quiet())

    def call(self, path, body=None):
        req = urllib.request.Request(self.url.rstrip("/") + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"X-Bonsai-Token": self.app.token, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return [json.loads(line) for line in r.read().decode().splitlines() if line.strip()]

    def say(self, text):
        return self.call("/api/send", {"text": text})

    def setting(self, value):
        return self.call("/api/setting", {"section": "chat", "key": "keep_reading", "value": value})[0]

    def test_the_window_asks_once_a_reply_had_to_wait_for_the_reading(self):
        self.assertNotIn("offer", self.say(LONG)[-1])                   # nothing was lost, so there is nothing to ask
        self.model.asleep = True
        events = self.say("And who kept it?")
        self.assertIn("re-reading the conversation", events[0]["message"])
        self.assertGreater(events[-1]["offer"]["read_tokens"], 700)
        self.assertEqual(self.model.saves, 0)                           # not decided yet: nothing is written

    def test_a_short_conversation_is_not_worth_the_question(self):
        self.say("hi")
        self.model.asleep = True
        self.assertNotIn("offer", self.say("And who kept it?")[-1])

    def test_said_yes_the_next_idle_unload_costs_no_reading(self):
        self.say(LONG)
        self.assertEqual(self.setting("on")["config"]["reading"]["keep"], "on")
        self.app.session.keep()                                         # as the quiet after the reply would
        self.model.asleep = True
        events = self.say("And who kept it?")
        self.assertIn("with what it had read", events[0]["message"])
        self.assertNotIn("offer", events[-1])
        self.assertLess(events[-1]["state"]["messages"][-1]["stats"]["read_tokens"], 40)

    def test_said_no_the_window_does_not_ask_again(self):
        self.say(LONG)
        self.setting("off")
        self.model.asleep = True
        events = self.say("And who kept it?")
        self.assertNotIn("offer", events[-1])
        self.assertGreater(events[-1]["state"]["messages"][-1]["stats"]["read_tokens"], 700)

    def test_unloading_writes_the_reading_first_and_the_next_message_takes_it_back(self):
        self.setting("on")
        self.say(LONG)
        self.call("/api/unload", {})
        self.assertEqual(self.model.saves, 1)
        events = self.say("And who kept it?")
        self.assertIn("with what it had read", events[0]["message"])
        self.assertLess(events[-1]["state"]["messages"][-1]["stats"]["read_tokens"], 40)

    def test_the_settings_say_how_many_there_are_and_where(self):
        self.setting("on")
        self.say(LONG)
        self.app.session.keep()
        shown = self.call("/api/start")[0]["config"]["reading"]
        self.assertEqual((shown["keep"], shown["files"]), ("on", 1))
        self.assertGreater(shown["bytes"], 0)
        self.assertTrue(shown["path"].endswith("readings"))

    def test_switching_it_off_removes_every_file(self):
        self.setting("on")
        self.say(LONG)
        self.app.session.keep()
        self.assertEqual(self.app.readings.used()["files"], 1)
        self.setting("off")
        self.assertEqual(list(self.app.readings.folder.iterdir()), [])
        self.setting("on")
        self.assertIsNotNone(self.app.session.keep())                   # and switched on again, it is written anew

    def test_deleting_a_conversation_removes_its_reading(self):
        self.setting("on")
        self.say(LONG)
        self.app.session.keep()
        gone = self.app.session.conversation_id
        self.call("/api/delete", {"id": gone})
        self.assertIsNone(self.app.readings.note(gone))
        self.assertEqual(list(self.app.readings.folder.iterdir()), [])

    def test_erasing_all_history_removes_every_reading(self):
        self.setting("on")
        self.say(LONG)
        self.call("/api/new", {})                                       # leaving it writes its reading
        self.assertEqual(self.app.readings.used()["files"], 1)
        self.call("/api/reset", {})
        self.assertEqual(list(self.app.readings.folder.iterdir()), [])

    def test_a_run_keeps_no_readings_of_its_own(self):
        from bonsai import ask
        self.assertIn("slot_save_path", self.app.cfg["server"])
        self.assertNotIn("slot_save_path", ask.server_config(self.app.cfg)["server"])


class TheServersCommand(Home):
    def test_the_chats_server_is_given_the_folder_and_no_other_is(self):
        from bonsai import server
        cfg = config.load()
        found = server.shutil.which
        server.shutil.which = lambda name: "/usr/bin/true"
        self.addCleanup(lambda: setattr(server.shutil, "which", found))
        self.assertNotIn("--slot-save-path", server.command(cfg))
        cfg["server"]["slot_save_path"] = "/tmp/readings"
        line = server.command(cfg)
        self.assertEqual(line[line.index("--slot-save-path") + 1], "/tmp/readings")


if __name__ == "__main__":
    unittest.main()
