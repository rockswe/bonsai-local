"""Unit tests that need no model: prompt text, trimming, the think splitter, the store.

Run from the project folder:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bonsai import config, prompt  # noqa: E402
from bonsai.store import Store  # noqa: E402

WHEN = datetime(2026, 11, 21, 21, 40)


class PromptText(unittest.TestCase):
    def test_pieces_match_the_model_template(self):
        # the shapes below were read off the model's own chat template (see docs/harness.md)
        self.assertEqual(prompt.system_piece("S"), "<|im_start|>system\nS<|im_end|>\n")
        self.assertEqual(prompt.user_piece("hi", WHEN), "<|im_start|>user\n(Sat 2026-11-21 21:40) hi<|im_end|>\n")
        self.assertEqual(prompt.generation_prompt(False), "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(prompt.generation_prompt(True), "<|im_start|>assistant\n<think>\n")

    def test_a_past_reply_continues_the_prompt_that_produced_it(self):
        # the whole point of keeping the think block: prompt + reply is a prefix of the next prompt
        before = prompt.system_piece("S") + prompt.user_piece("hi", WHEN)
        generated = "Hello there.\n"
        cached = before + prompt.generation_prompt(False) + generated
        next_prompt = before + prompt.assistant_piece(generated, keep_think_block=True) + prompt.user_piece("more", WHEN)
        self.assertTrue(next_prompt.startswith(cached))

    def test_without_the_think_block_it_does_not(self):
        before = prompt.system_piece("S") + prompt.user_piece("hi", WHEN)
        cached = before + prompt.generation_prompt(False) + "Hello."
        next_prompt = before + prompt.assistant_piece("Hello.", keep_think_block=False)
        self.assertFalse(next_prompt.startswith(cached))

    def test_a_whole_conversation_as_one_prompt(self):
        messages = [{"role": "system", "content": "Rules.\n"}, {"role": "user", "content": "  Question?\n\n"},
                    {"role": "assistant", "content": "Reply one.\n"}, {"role": "user", "content": "REPL output:\n\n5\n"}]
        self.assertEqual(prompt.conversation(messages),
                         "<|im_start|>system\nRules.<|im_end|>\n"                       # trimmed, as the template does
                         "<|im_start|>user\nQuestion?<|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n\n</think>\n\nReply one.\n<|im_end|>\n"   # exactly as generated
                         "<|im_start|>user\nREPL output:\n\n5<|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(prompt.conversation([{"role": "user", "content": "hi"}]),
                         prompt.plain_user_piece("hi") + prompt.generation_prompt(False))

    def test_a_conversation_prompt_only_grows_at_the_end(self):
        messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
        earlier = None
        for turn, reply in enumerate(["first reply", "second\n```repl\nx = 1\n```", "cut off mid-wor", "\nodd start \n"]):
            now = prompt.conversation(messages)
            if earlier:
                self.assertTrue(now.startswith(earlier), turn)
            earlier = now + reply                 # what the model server holds after it has written the reply
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"REPL output {turn}\n"},
                         {"role": "user", "content": f"Turn {turn + 2}/12:"}]

    def test_a_conversation_prompt_refuses_what_it_cannot_write(self):
        for bad in ([{"role": "tool", "content": "x"}], [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
                    [{"role": "user", "content": "q"}, {"role": "system", "content": "late"}]):
            with self.assertRaises(ValueError):
                prompt.conversation(bad)

    def test_split_thinking(self):
        self.assertEqual(prompt.split_thinking("step one\nstep two\n</think>\n\nThe answer."), ("step one\nstep two", "The answer."))
        self.assertEqual(prompt.split_thinking("never finished thinking"), ("never finished thinking", ""))


class Trimming(unittest.TestCase):
    def window(self, sizes):
        out, i = [], 1
        for user, assistant in sizes:
            out.append((i, "user", user)); out.append((i + 1, "assistant", assistant)); i += 2
        return out

    def test_no_trim_below_the_high_mark(self):
        self.assertIsNone(prompt.choose_window_start(self.window([(100, 400)] * 5), 3000, 1500))

    def test_trims_whole_exchanges_down_to_the_low_mark(self):
        w = self.window([(100, 400)] * 7)  # 3500 tokens
        keep = prompt.choose_window_start(w, 3000, 1500)
        kept = [m for m in w if m[0] >= keep]
        self.assertEqual(kept[0][1], "user")
        self.assertLessEqual(sum(t for _, _, t in kept), 1500)
        self.assertEqual(sum(t for _, _, t in kept), 1500)  # 3 exchanges of 500

    def test_always_keeps_the_newest_exchange(self):
        w = self.window([(100, 400), (100, 5000)])
        self.assertEqual(prompt.choose_window_start(w, 3000, 1500), 3)

    def test_a_single_oversized_exchange_is_left_alone(self):
        self.assertIsNone(prompt.choose_window_start(self.window([(100, 5000)]), 3000, 1500))


class Splitter(unittest.TestCase):
    def run_chunks(self, chunks):
        reasoning, answer = [], []
        s = prompt.ThinkSplitter(reasoning.append, answer.append)
        for c in chunks:
            s.feed(c)
        s.close()
        return "".join(reasoning), "".join(answer)

    def test_tag_in_one_chunk(self):
        self.assertEqual(self.run_chunks(["think a bit", "</think>\n\n", "Answer", " here."]), ("think a bit", "Answer here."))

    def test_tag_split_across_chunks(self):
        self.assertEqual(self.run_chunks(["think", " more</th", "ink>\n", "\nFinal."]), ("think more", "Final."))

    def test_every_split_point_gives_the_same_result(self):
        raw = "first idea\nsecond idea\n</think>\n\nThe answer is 42."
        for cut in range(1, len(raw)):
            reasoning, answer = self.run_chunks([raw[:cut], raw[cut:]])
            self.assertEqual((reasoning, answer), ("first idea\nsecond idea\n", "The answer is 42."), cut)

    def test_no_closing_tag(self):
        self.assertEqual(self.run_chunks(["still ", "thinking"]), ("still thinking", ""))


class StoreBehaviour(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.dir.name, "t.db"))

    def tearDown(self):
        self.store.close()
        self.dir.cleanup()

    def test_window_follows_the_start_pointer_and_rows_are_kept(self):
        c = self.store.new_conversation(WHEN)
        ids = [self.store.add_message(c, role, f"m{i}", WHEN, 10) for i, role in enumerate(["user", "assistant"] * 3)]
        self.assertEqual([m.id for m in self.store.window(c)], ids)
        self.store.set_window_start(c, ids[2])
        self.assertEqual([m.id for m in self.store.window(c)], ids[2:])
        self.assertEqual(self.store.message_count(c), 6)  # trimming never deletes

    def test_content_round_trips_exactly(self):
        c = self.store.new_conversation(WHEN)
        text = "  leading space, trailing newline\n\n"
        self.store.add_message(c, "assistant", text, WHEN, 5, cut_off=True)
        m = self.store.window(c)[0]
        self.assertEqual((m.content, m.cut_off, m.created_at), (text, True, WHEN))

    def test_full_text_index_sees_trimmed_messages(self):
        c = self.store.new_conversation(WHEN)
        first = self.store.add_message(c, "user", "The staging box listens on 8443 behind nginx.", WHEN, 10)
        second = self.store.add_message(c, "user", "Remind me to buy oat milk.", WHEN, 10)
        self.store.set_window_start(c, second)
        hits = self.store.db.execute(
            "select rowid from messages_fts where messages_fts match ? order by bm25(messages_fts)",
            ('"staging" OR "listening"',)).fetchall()  # 'listening' matches 'listens' through stemming
        self.assertEqual([h[0] for h in hits], [first])

    def test_resume_only_when_recent(self):
        c = self.store.new_conversation(WHEN)
        self.store.add_message(c, "user", "hello", WHEN, 3)
        self.assertEqual(self.store.conversation_to_resume(60, now=WHEN + timedelta(minutes=30)), c)
        self.assertIsNone(self.store.conversation_to_resume(60, now=WHEN + timedelta(minutes=90)))

    def test_turn_log_and_summary(self):
        c = self.store.new_conversation(WHEN)
        u = self.store.add_message(c, "user", "q", WHEN, 3)
        t = self.store.log_turn(conversation_id=c, user_message_id=u, created_at=WHEN, prompt_tokens=100,
                                read_tokens=20, first_token_ms=300.0, reply_tokens=50, reply_ms=2000.0, energy_j=400.0)
        self.store.log_rewarm(t, 1500, 5800.0)
        s = self.store.turn_summary()
        self.assertEqual((s["turns"], s["reply_tokens"], s["energy_j"]), (1, 50, 400.0))
        with self.assertRaises(ValueError):
            self.store.log_turn(conversation_id=c, user_message_id=u, created_at=WHEN, nonsense=1)


class SavingCode(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        os.environ["BONSAI_HOME"] = self.dir.name
        self.addCleanup(self.dir.cleanup)
        self.addCleanup(os.environ.pop, "BONSAI_HOME", None)

    def reply(self, text):
        from bonsai import config as cfg
        store = Store(cfg.db_path())
        c = store.new_conversation(WHEN)
        store.add_message(c, "user", "build it", WHEN, 3)
        store.add_message(c, "assistant", text, WHEN, 9)
        store.close()

    def run_it(self, target):
        import contextlib
        import io

        from bonsai.__main__ import main
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["--save-code", target])
        return code, out.getvalue()

    def test_the_longest_block_of_the_newest_reply_is_saved_and_nothing_is_overwritten(self):
        self.reply("Here it is:\n\n```sh\nopen game.html\n```\n\n```html\n<!DOCTYPE html>\n<html>\n<body>hi</body>\n</html>\n```\nEnjoy.")
        target = os.path.join(self.dir.name, "game.html")
        code, said = self.run_it(target)
        self.assertEqual(code, 0, said)
        with open(target) as f:
            self.assertEqual(f.read(), "<!DOCTYPE html>\n<html>\n<body>hi</body>\n</html>\n")
        self.assertIn("saved 4 lines", said)
        self.assertIn("open it in your browser with: open", said)
        code, said = self.run_it(target)
        self.assertEqual(code, 1)
        self.assertIn("already exists", said)

    def test_a_reply_cut_off_in_the_middle_of_the_code_is_saved_with_a_warning(self):
        self.reply("```html\n<html>\n<script>\nlet x = 1;")
        target = os.path.join(self.dir.name, "cut.html")
        code, said = self.run_it(target)
        self.assertEqual(code, 0)
        self.assertIn("the reply stopped before the code ended", said)
        with open(target) as f:
            self.assertEqual(f.read(), "<html>\n<script>\nlet x = 1;\n")

    def test_a_page_written_without_code_block_markers_is_still_found(self):
        self.reply("Sure.\n<!DOCTYPE html>\n<html>\n<body><script>let a = 1;</script></body>\n</html>\nHave fun!")
        target = os.path.join(self.dir.name, "bare.html")
        code, said = self.run_it(target)
        self.assertEqual(code, 0, said)
        with open(target) as f:
            self.assertEqual(f.read(), "<!DOCTYPE html>\n<html>\n<body><script>let a = 1;</script></body>\n</html>\n")
        self.assertNotIn("stopped before the code ended", said)
        self.reply("<html>\n<body>\n<script>\nlet b = 2;")
        code, said = self.run_it(os.path.join(self.dir.name, "cut2.html"))
        self.assertEqual(code, 0)
        self.assertIn("the reply stopped before the code ended", said)

    def test_no_code_or_no_history_is_said_plainly(self):
        code, said = self.run_it(os.path.join(self.dir.name, "x.html"))
        self.assertEqual((code, said.strip()), (1, "there is no chat history yet"))
        self.reply("I would rather talk about the weather.")
        code, said = self.run_it(os.path.join(self.dir.name, "x.html"))
        self.assertEqual((code, said.strip()), (1, "the newest reply has no code block in it"))
        self.assertFalse(os.path.exists(os.path.join(self.dir.name, "x.html")))


class Settings(unittest.TestCase):
    def test_defaults_parse_and_file_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["BONSAI_HOME"] = d
            try:
                cfg = config.load()
                self.assertTrue(config.config_path().exists())  # written on first run
                self.assertEqual(cfg["budget"]["window_high"], 3000)
                config.config_path().write_text("[budget]\nwindow_high = 1234\n")
                cfg = config.load()
                self.assertEqual(cfg["budget"]["window_high"], 1234)
                self.assertEqual(cfg["budget"]["window_low"], 1500)  # untouched keys keep defaults
                self.assertEqual(config.load({"budget": {"window_low": 7}})["budget"]["window_low"], 7)
                ask = cfg["ask"]                                       # a file without the newer keys still gets them
                self.assertEqual((ask["code_block_feedback"], ask["history"], ask["orchestrator"]), (True, "auto", False))
                self.assertEqual((ask["orchestrator_sub_chars"], ask["orchestrator_batch"]), (40000, 8))
                self.assertFalse(cfg["model"]["path"].startswith("~"))
            finally:
                del os.environ["BONSAI_HOME"]


if __name__ == "__main__":
    unittest.main()
