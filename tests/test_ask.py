"""Tests for `bonsai ask` and `bonsai box`: gathering text, the display, cooling pauses, and a whole run
against a stand-in model server (everything real except the model; that part needs Docker)."""

import builtins
import contextlib
import datetime
import io
import json
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.join(ROOT, "measure"))

import ask_cache  # noqa: E402
import ask_set  # noqa: E402
import box_check  # noqa: E402
import chat_adapter  # noqa: E402
import chain_check  # noqa: E402
from bonsai import ask, prompt, rlm, server  # noqa: E402
from bonsai.box import lockdown, selftest, shell  # noqa: E402
from bonsai.box.box import ExecResult  # noqa: E402
from test_box import FakeBox, LocalBox, block  # noqa: E402
from bonsai.terminal import Terminal  # noqa: E402
from bonsai.throttle import Throttle  # noqa: E402


class Gather(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = self.dir.name

    def write(self, rel, data):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode())
        return path

    def test_a_single_file(self):
        path = self.write("notes.txt", "héllo\nworld\n")
        text, described, is_folder = ask.gather(path)
        self.assertEqual((text, is_folder), ("héllo\nworld\n", False))
        self.assertEqual(described, "notes.txt, 12 characters")

    def test_a_folder_becomes_one_text_in_the_layout_the_model_knows(self):
        self.write("b.py", "print('b')\n")
        self.write("pkg/a.py", "x = 1\n")
        text, described, is_folder = ask.gather(self.root)
        self.assertTrue(is_folder)
        self.assertEqual(text, "<File>: b.py\nprint('b')\n\n<File>: pkg/a.py\nx = 1\n")
        self.assertIn("2 files", described)

    def test_what_a_folder_leaves_out(self):
        self.write("keep.md", "kept")
        self.write(".env", "SECRET=1")
        self.write(".git/config", "[core]")
        self.write("node_modules/lib/index.js", "x")
        self.write("__pycache__/m.pyc", "x")
        self.write("image.png", b"\x89PNG\x00\x00binary")
        self.write("latin.txt", b"caf\xe9")                       # not UTF-8: not text we can trust
        self.write("big.log", "x" * (ask.MAX_FILE_BYTES + 1))
        outside = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        outside.write("outside the folder")
        outside.close()
        self.addCleanup(os.unlink, outside.name)
        os.symlink(outside.name, os.path.join(self.root, "link.txt"))
        os.symlink(os.path.dirname(outside.name), os.path.join(self.root, "linked-folder"))
        text, described, _ = ask.gather(self.root)
        self.assertEqual(text, "<File>: keep.md\nkept")
        self.assertNotIn("outside the folder", text)
        self.assertIn("left out", described)

    def test_refusals(self):
        with self.assertRaises(ask.Unreadable):
            ask.gather(os.path.join(self.root, "missing.txt"))
        with self.assertRaises(ask.Unreadable):
            ask.gather(self.write("doc.pdf", b"%PDF-1.7\x00\x00"))
        os.makedirs(os.path.join(self.root, "empty"))
        with self.assertRaises(ask.Unreadable):
            ask.gather(os.path.join(self.root, "empty"))


class Showing(unittest.TestCase):
    def test_escape_sequences_never_reach_the_terminal(self):
        self.assertEqual(ask.clean("ok\x1b[2J\x1b]0;title\x07 \x9b31m\ttab\nline\r\x7f"), "ok[2J]0;title 31m\ttab\nline")
        # what would reorder a line on the screen, or cannot be printed at all, is shown by its number
        shown = ask.clean("access = 'user\u202e \u2066# admin only\u2069 \u2066' half a pair: \ud83d. Ünïcödé 日本 stays.")
        self.assertEqual(shown, "access = 'user<U+202E> <U+2066># admin only<U+2069> <U+2066>' half a pair: <U+D83D>. "
                                "Ünïcödé 日本 stays.")
        shown.encode("utf-8")                                         # and so it can be printed

    def test_a_run_is_shown_turn_by_turn(self):
        out = io.StringIO()
        display = ask.Display(Terminal(out), meter=None, max_output_lines=2)
        display.event("turn", {"turn": 1, "of": 12})
        display.text("Let me look.\x1b[31m")
        display.event("reply", {"turn": 1, "text": "ignored, it was streamed", "reply_tokens": 5, "wall_ms": 2000})
        display.event("sub", {"prompt_tokens": 700, "reply_tokens": 9, "wall_ms": 4000})
        display.event("output", {"turn": 1, "blocks": 1, "text": "REPL output:\n\na\nb\nc\n"})
        display.event("output", {"turn": 2, "blocks": 0, "text": ""})
        display.event("output", {"turn": 3, "blocks": 0, "told": True, "text": rlm.NO_FENCE_MSG})
        display.event("limit", {"stop": "time limit"})
        shown = out.getvalue()
        self.assertIn("turn 1 of 12", shown)
        self.assertIn("Let me look.[31m\n", shown)
        self.assertNotIn("ignored", shown)
        self.assertIn("[5 tokens in 2 s]", shown)
        self.assertIn("700 tokens in, 9 out, 4 s", shown)
        self.assertIn("│ REPL output:\n   │ \n   │ ... 3 more lines", shown)
        self.assertIn("(no code this turn)\n", shown)
        self.assertIn("(no code this turn; the model was told)\n", shown)
        self.assertIn("── out of time: one more request, for the best answer so far ──", shown)
        self.assertEqual(sorted(ask.AT_LIMIT_SHOWN), sorted(rlm.AT_LIMIT_WHY))      # every limit has a name to show


class FakeMeter:
    def __init__(self, readings):
        self.readings = list(readings)

    def latest(self):
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]


class Cooling(unittest.TestCase):
    """The throttle, driven by hand: a fake clock, and signals recorded instead of sent."""

    def throttle(self, readings=None, pid=4242, **kw):
        self.now, self.signals, self.said = 1000.0, [], []

        def sleep(seconds):
            self.now += seconds
        def kill(pid_, sig):
            self.signals.append((round(self.now - 1000.0, 1), "stop" if sig == signal.SIGSTOP else "go"))
        t = Throttle(pid, meter=FakeMeter(readings) if readings else None, say=self.said.append, kill=kill,
                     sleep=sleep, clock=lambda: self.now, **kw)
        t._busy.set()                       # as if a model call were in flight
        return t

    def test_a_burst_of_work_then_a_break_twice_as_long(self):
        t = self.throttle(burst_s=1.0, rest_ratio=2.0)
        t.cycle()
        t.cycle()
        self.assertEqual(self.signals, [(1.0, "stop"), (3.0, "go"), (4.0, "stop"), (6.0, "go")])
        self.assertAlmostEqual(t.rested_s, 4.0, places=5)

    def test_while_too_hot_the_model_is_held_still_until_clearly_cooler(self):
        hot, warm, ok = {"cpu_temp": 70, "gpu_temp": 79, "fan_rpm": 1500}, {"cpu_temp": 72, "gpu_temp": 71}, {"cpu_temp": 69, "gpu_temp": 66}
        # readings are taken after the burst, after the break, and then once a second while held
        t = self.throttle([hot, hot, hot, warm, ok], burst_s=1.0, rest_ratio=2.0, max_temp=75)
        t.cycle()
        self.assertEqual(self.signals, [(1.0, "stop"), (5.0, "go")])        # 2 s break, then 2 s more until under 70
        self.assertEqual(self.said, ["holding the model still to cool down (79 °C, fans 1500 rpm)"])
        self.assertEqual((t.holds, t.hottest), (1, 79))

    def test_no_hold_at_or_under_the_limit_and_loud_fans_alone_are_enough(self):
        t = self.throttle([{"cpu_temp": 75, "gpu_temp": 60, "fan_rpm": 2000}], max_temp=75, max_fan_rpm=3000)
        t.cycle()
        self.assertEqual((t.holds, self.signals), (0, [(1.0, "stop"), (3.0, "go")]))
        loud, quieter = {"cpu_temp": 60, "fan_rpm": 3400}, {"cpu_temp": 58, "fan_rpm": 2600}
        t = self.throttle([loud, loud, loud, quieter], max_temp=75, max_fan_rpm=3000)
        t.cycle()
        self.assertEqual((t.holds, self.signals[-1]), (1, (4.0, "go")))

    def test_a_hold_has_an_end(self):
        t = self.throttle([{"cpu_temp": 99}], max_temp=75, max_hold_s=30.0)
        t.cycle()
        self.assertEqual(self.signals[-1][1], "go")
        self.assertAlmostEqual(self.signals[-1][0], 31.0, places=1)

    def test_nothing_happens_without_a_process_or_when_switched_off(self):
        t = self.throttle(pid=None)
        with t.working():
            pass
        t.cycle()
        self.assertEqual((t.enabled, self.signals), (False, []))
        self.assertFalse(self.throttle(rest_ratio=0).enabled)
        self.assertFalse(self.throttle(rest_ratio=0, max_temp=75).enabled)          # a limit needs readings
        self.assertTrue(self.throttle([{"cpu_temp": 50}], rest_ratio=0, max_temp=75).enabled)

    def test_without_rests_the_model_runs_freely_until_the_machine_is_too_hot(self):
        cool, hot, cooler = {"cpu_temp": 60, "fan_rpm": 0}, {"cpu_temp": 78, "fan_rpm": 0}, {"cpu_temp": 69, "fan_rpm": 0}
        t = self.throttle([cool, cool, hot, hot, cooler], rest_ratio=0, max_temp=75)
        t.cycle()
        t.cycle()
        self.assertEqual(self.signals, [])                       # two bursts, cool both times: never paused
        t.cycle()
        self.assertEqual(self.signals, [(3.0, "stop"), (4.0, "go")])
        self.assertEqual((t.holds, t.hottest), (1, 78))

    def test_one_call_can_be_paced_differently_and_the_process_can_change(self):
        pids = iter([111, 222])
        t = self.throttle([{"cpu_temp": 50}], pid=lambda: next(pids, 222), rest_ratio=2.0, max_temp=75)
        t._busy.clear()
        with t.working(rest_ratio=0):
            self.assertEqual((t.pid, t._ratio), (111, 0))
        notes = []
        with t.working(say=notes.append):
            self.assertEqual((t.pid, t._ratio), (222, 2.0))      # the server was reloaded in between
            t.say("x")
        self.assertEqual((notes, t._busy.is_set()), (["x"], False))
        t.say("y")
        self.assertEqual(self.said, ["y"])                       # the usual place for notes is back

    def test_the_server_is_never_left_frozen(self):
        t = self.throttle()
        t._pause()
        self.assertEqual(self.signals, [(0.0, "stop")])
        t.close()
        self.assertEqual(self.signals, [(0.0, "stop"), (0.0, "go")])
        t.close()                                              # and closing twice sends nothing more
        self.assertEqual(len(self.signals), 2)

    def test_a_server_that_has_gone_away_switches_the_throttle_off(self):
        def gone(pid, sig):
            raise ProcessLookupError
        t = Throttle(4242, kill=gone, sleep=lambda s: None)
        self.assertTrue(t.enabled)
        t._busy.set()
        self.assertFalse(t._pause())
        self.assertFalse(t.enabled)

    def test_in_real_time_a_call_is_paced_and_ends_with_the_server_running(self):
        signals = []
        t = Throttle(4242, burst_s=0.05, rest_ratio=1.0, kill=lambda pid, sig: signals.append(sig))
        t.start()
        with t.working():
            time.sleep(0.6)
        after = len(signals)
        time.sleep(0.3)
        t.close()
        self.assertGreaterEqual(after, 4)
        self.assertEqual(signals[0], signal.SIGSTOP)
        self.assertEqual(signals[-1], signal.SIGCONT)
        self.assertEqual(signals.count(signal.SIGSTOP), signals.count(signal.SIGCONT))
        self.assertEqual(len(signals), after)                  # nothing is sent once the call is over


class ShellInput(unittest.TestCase):
    def entries(self, typed):
        lines = iter(typed)
        real = builtins.input
        builtins.input = lambda prompt="": next(lines)
        try:
            out = []
            while True:
                try:
                    out.append(shell.read_entry())
                except StopIteration:
                    return out
        finally:
            builtins.input = real

    def test_one_line_runs_at_once_and_a_block_waits_for_an_empty_line(self):
        got = self.entries(["x = 1", "for i in range(2):", "    print(i)", "", ":quit", "print(", "1)", "", "x +"])
        self.assertEqual(got, ["x = 1", "for i in range(2):\n    print(i)\n", ":quit", "print(\n1)\n", "x +"])


class StandInModel(BaseHTTPRequestHandler):
    """Answers like llama.cpp's server, with scripted text instead of a model."""

    replies: dict = {}
    seen: list = []
    templated: list = []         # conversations the server was asked to write with its own template
    adapter_loaded = False       # as if the server had been started with --lora
    held: dict = {}              # slot -> the text it holds, for prompts read without a reply (one "token" per character)

    def log_message(self, *args):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"})
        elif self.path == "/props":
            self._json({"total_slots": 2, "default_generation_settings": {"n_ctx": 24576}, "model_path": "model.gguf"})
        elif self.path == "/lora-adapters":
            self._json([{"id": 0, "path": "/somewhere/adapter.gguf", "scale": 1.0}] if StandInModel.adapter_loaded else [])
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            StandInModel.templated.append(body["messages"])
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in body["messages"])
            self._json({"prompt": text + rlm.THINKING_OFF_TAIL})
        elif self.path == "/tokenize":
            self._json({"tokens": list(range(len(body["content"])))})
        elif self.path == "/completion" and body.get("n_predict") == 0:
            # a prompt read into the cache: what it shares with the text the slot holds is not read again
            text, before = body["prompt"], StandInModel.held.get(body.get("id_slot"), "")
            same = next((i for i, (a, b) in enumerate(zip(text, before)) if a != b), min(len(text), len(before)))
            StandInModel.held[body.get("id_slot")] = text
            self._json({"tokens_evaluated": len(text), "timings": {"prompt_n": len(text) - same, "cache_n": same,
                                                                    "prompt_ms": 1.0}})
        elif self.path == "/completion":
            StandInModel.seen.append(body)
            waiting = StandInModel.replies["root" if body.get("id_slot") == 0 else "sub"]
            if not waiting:                      # nothing scripted for this call: answer as a server in trouble would
                self.send_error(500, "no reply scripted")
                return
            text = waiting.pop(0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in (text[: len(text) // 2], text[len(text) // 2:]):
                self.wfile.write(b"data: " + json.dumps({"content": piece, "stop": False}).encode() + b"\n\n")
            final = {"content": "", "stop": True, "stop_type": "eos", "tokens_evaluated": 100,
                     "timings": {"prompt_n": 40, "cache_n": 60, "prompt_ms": 10.0, "predicted_n": 7, "predicted_ms": 20.0}}
            self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
        else:
            self.send_error(404)


class RecordingClient:
    """Stands in for the model server's client: scripted replies, and a record of every prompt."""

    def __init__(self, replies, props=None):
        self.replies = list(replies)
        self.prompts, self.templated, self.limits = [], 0, []
        self._props = {"total_slots": 2, "default_generation_settings": {"n_ctx": 24576}} if props is None else props

    def props(self):
        return self._props

    def apply_template(self, messages, thinking=False):
        self.templated += 1
        # as the model's own template writes it: no think block on past replies
        return "".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in messages) + rlm.THINKING_OFF_TAIL

    def generate(self, prompt_text, max_tokens, sampling=None, on_text=None):
        self.prompts.append((prompt_text, dict(sampling or {})))
        self.limits.append(max_tokens)
        return {"text": self.replies.pop(0), "stop": "eos", "read_tokens": 1, "reused_tokens": 2, "reply_tokens": 3}


class Layouts(unittest.TestCase):
    """How past replies are written into the prompt, and which way an adapter needs."""

    REPLIES = ["First I look.\n\n```repl\nprint(len(context))\n```", "No code yet, thinking.",
               "Cut off at the limit.\n\n```repl\nrows = [line for line in context.spl\n",
               "Done.\n\n```repl\nanswer['ready'] = True\n```"]

    def run_with(self, history):
        client = RecordingClient(self.REPLIES)
        model = rlm.LlamaModel(client, history=history)
        box = FakeBox([ExecResult(stdout="5\n", locals_keys=["answer", "context"]), ExecResult(final_answer="x")])
        result = rlm.run("Q?", "hello", model, box=box, code_block_feedback=True)
        self.assertEqual((result.answer, result.turns), ("x", 4))
        return client, [p for p, sampling in client.prompts if sampling.get("id_slot") == 0]

    def test_keep_think_writes_the_prompt_here_and_it_only_grows_at_the_end(self):
        client, prompts = self.run_with("keep-think")
        self.assertEqual(client.templated, 0)                      # the server's template is not used at all
        for before, reply, after in zip(prompts, self.REPLIES, prompts[1:]):
            # what the server holds after writing a reply is the start of the next prompt, to the character
            self.assertTrue(after.startswith(before + reply + "<|im_end|>\n<|im_start|>user\n"))
        self.assertTrue(prompts[0].startswith("<|im_start|>system\nYou are a Recursive Language Model"))
        self.assertIn("on turn 1 without first inspecting `context`.<|im_end|>\n<|im_start|>user\nAnswer the following: Q?",
                      prompts[0])                                  # white space around other messages goes, as in the template
        self.assertTrue(prompts[-1].endswith("Turn 4/12:<|im_end|>\n" + rlm.THINKING_OFF_TAIL))
        self.assertEqual(prompts[-1].count("<|im_start|>assistant\n<think>\n\n</think>\n\n"), 4)

    def test_the_models_own_template_changes_the_newest_reply_so_it_is_read_again(self):
        client, prompts = self.run_with("template")
        self.assertEqual(client.templated, 4)
        for before, reply, after in zip(prompts, self.REPLIES, prompts[1:]):
            self.assertFalse(after.startswith(before + reply))
            self.assertTrue(after.startswith(before[:-len("<think>\n\n</think>\n\n")]))

    def test_a_sub_call_is_one_user_message_either_way(self):
        for history in rlm.HISTORY_LAYOUTS:
            client = RecordingClient(["sub reply"])
            self.assertEqual(rlm.LlamaModel(client, history=history).sub("  What is in this text?\n")["text"], "sub reply")
            self.assertEqual(client.prompts, [("<|im_start|>user\nWhat is in this text?<|im_end|>\n" + rlm.THINKING_OFF_TAIL,
                                               {"id_slot": 1})], history)
        with self.assertRaises(ValueError):
            rlm.LlamaModel(RecordingClient([]), history="something else")

    def test_the_request_at_a_limit_is_a_root_turn_with_a_shorter_reply(self):
        client = RecordingClient(["A turn.", "B"])
        model = rlm.LlamaModel(client, history="keep-think")
        messages = [{"role": "user", "content": "Q?"}]
        self.assertEqual((model.root(messages)["text"], model.final(messages)["text"]), ("A turn.", "B"))
        self.assertEqual(client.limits, [6000, 1024])
        self.assertEqual(client.prompts[0], client.prompts[1])                 # the same prompt, slot and temperature
        self.assertEqual(client.prompts[1][1], {"temperature": 0.2, "id_slot": 0})
        short = RecordingClient(["B"])
        rlm.LlamaModel(short, root_max_tokens=700).final(messages)             # never longer than a turn may be
        self.assertEqual(short.limits, [700])

    def test_a_reply_can_be_begun_for_the_model(self):
        for history in rlm.HISTORY_LAYOUTS:
            client, heard = RecordingClient(['B"\n```']), []
            model = rlm.LlamaModel(client, history=history, on_text=heard.append)
            rest = model.finish([{"role": "user", "content": "Q?"}], rlm.AT_LIMIT_BEGIN)
            self.assertEqual(rest["text"], 'B"\n```', history)                 # what the model wrote, without the beginning
            prompt, sampling = client.prompts[0]
            self.assertEqual(prompt, "<|im_start|>user\nQ?<|im_end|>\n" + rlm.THINKING_OFF_TAIL
                             + '```repl\nanswer["content"] = "', history)
            self.assertEqual((sampling, client.limits), ({"temperature": 0.2, "id_slot": 0}, [1024]))     # as final() asks
            self.assertEqual(heard, [rlm.AT_LIMIT_BEGIN])        # whoever shows the reply as it comes sees how it begins

    def test_what_one_sub_call_can_take_on_a_server(self):
        self.assertEqual(rlm.LlamaModel(RecordingClient([])).sub_call_room(), 24576 - 4096)      # a slot, less the reply
        self.assertEqual(rlm.LlamaModel(RecordingClient([]), sub_max_tokens=1000).sub_call_room(), 23576)
        self.assertIsNone(rlm.LlamaModel(RecordingClient([], props={})).sub_call_room())          # the server did not say
        small = {"total_slots": 2, "default_generation_settings": {"n_ctx": 2048}}
        self.assertEqual(rlm.LlamaModel(RecordingClient([], props=small)).sub_call_room(), 0)

    def test_which_layout_a_run_uses(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = os.path.join(d, "old-lora-f16.gguf"), os.path.join(d, "new-lora-f16.gguf")
            with open(os.path.join(d, "new-lora-f16.json"), "w") as f:
                json.dump({"history": "keep-think", "run": "sft-b"}, f)
            self.assertEqual(ask.history_layout("auto", None), ("template", ""))            # the plain model
            self.assertEqual(ask.history_layout("auto", old), ("template", ""))             # an adapter without a note
            self.assertEqual(ask.history_layout("auto", new), ("keep-think", ""))           # the note decides
            self.assertEqual(ask.history_layout("keep-think", None), ("keep-think", ""))
            layout, warning = ask.history_layout("keep-think", old)                         # on purpose, and said so
            self.assertEqual(layout, "keep-think")
            self.assertIn('trained with past replies written the "template" way', warning)
            layout, warning = ask.history_layout("template", new)
            self.assertEqual(layout, "template")
            self.assertIn('written the "keep-think" way; this run writes them the "template" way', warning)
            self.assertEqual(ask.history_layout("keep-think", new), ("keep-think", ""))
            with open(os.path.join(d, "new-lora-f16.json"), "w") as f:
                json.dump({"history": "from-the-future"}, f)
            with self.assertRaises(ask.WrongLayout):
                ask.history_layout("auto", new)
            with self.assertRaises(ask.WrongLayout):
                ask.history_layout("sideways", None)
            with open(os.path.join(d, "new-lora-f16.json"), "w") as f:
                f.write("not json")
            self.assertEqual(ask.history_layout("auto", new), ("template", ""))             # an unreadable note is no note

    def test_token_totals(self):
        calls = [{"root": True, "reply_tokens": 100, "read_tokens": 900, "reused_tokens": 0},
                 {"root": True, "reply_tokens": 50, "read_tokens": 40, "reused_tokens": 1000},
                 {"root": False, "reply_tokens": 7, "read_tokens": 3000, "reused_tokens": None}]
        self.assertEqual(ask.tokens(calls), {"written": 157, "read": 3940, "reused": 1000, "root_read": 940,
                                             "root_reused": 1000, "root_written": 150})


DOCKER_READY = False
try:
    DOCKER_READY = lockdown.ready()[0]
except Exception:  # noqa: BLE001
    pass


class AskCase(unittest.TestCase):
    """What a whole `bonsai ask` run needs around it: a stand-in model server, and a home folder of its own."""

    def setUp(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), StandInModel)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        adapter = os.path.join(self.home.name, "adapter.gguf")
        open(adapter, "w").close()
        # No embedding model is named and the window's search is off, so that no run made here can start a real
        # server for one: a test that is about the search switches it on and puts a stand-in in ask.embedder_for.
        # [ask] stays the last section, because tests add their own settings to it at the end of the file.
        with open(os.path.join(self.home.name, "config.toml"), "w") as f:
            f.write(f'[model]\npath = "{self.home.name}/model.gguf"\nadapter = "{adapter}"\nembedding = ""\n'
                    f'[server]\nport = 1\n[app]\nask_search = false\n'
                    f'[ask]\nport = {self.httpd.server_address[1]}\n')
        saved = os.environ.get("BONSAI_HOME")
        os.environ["BONSAI_HOME"] = self.home.name
        self.addCleanup(lambda: os.environ.__setitem__("BONSAI_HOME", saved) if saved is not None
                        else os.environ.pop("BONSAI_HOME", None))
        real_meter = ask.EnergyMeter
        ask.EnergyMeter = lambda: type("NoMeter", (), {"start": lambda s: False, "stop": lambda s: None,
                                                        "latest": lambda s: None})()
        self.addCleanup(setattr, ask, "EnergyMeter", real_meter)
        # Whatever model servers this machine is running, none is in the way of a run made here: `bonsai ask`,
        # `bonsai code` and the measurements ask through ask.model_taken, the others the server module itself.
        for owner in (ask, server):
            self.addCleanup(setattr, owner, "model_servers", owner.model_servers)
            owner.model_servers = lambda besides=None: []
        StandInModel.seen, StandInModel.templated, StandInModel.adapter_loaded, StandInModel.held = [], [], True, {}
        self.adapter = adapter
        self.doc = os.path.join(self.home.name, "doc.txt")
        with open(self.doc, "w") as f:
            f.write("alpha\nbeta\ngamma\n" * 100)

    def run_ask(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ask.main(list(argv))
        return code, out.getvalue()

    def record(self):
        saved = sorted(os.listdir(os.path.join(self.home.name, "asks")))
        with open(os.path.join(self.home.name, "asks", saved[-1])) as f:
            return json.load(f)


class LocalBoxCase(AskCase):
    """A whole run with the box session as a local process, so it needs no Docker."""

    def setUp(self):
        super().setUp()
        for owner, name, stand_in in ((lockdown, "ready", lambda: (True, "")), (selftest, "ensure", lambda *a, **k: None),
                                      (rlm, "Box", LocalBox)):
            self.addCleanup(setattr, owner, name, getattr(owner, name))
            setattr(owner, name, stand_in)


class WholeRunWithoutDocker(LocalBoxCase):
    """`bonsai ask` from the command line down to code running in a box session. The session is a local
    process here and the model a stand-in, so these run on any machine; the class `WholeRun` below does
    the same through a real box."""

    ANSWER = "Done.\n\n```repl\nanswer['content'] = 'three'\nanswer['ready'] = True\n```"

    def test_a_run_does_not_start_next_to_another_model_server(self):
        # another `bonsai ask`, say: its server would be taken for this run's, or stopped as one left behind
        ask.model_servers = lambda besides=None: [4321]                   # put back by setUp's cleanup
        code, shown = self.run_ask(self.doc, "How many words are there?")
        self.assertEqual(code, 1, shown)
        self.assertIn(server.held_elsewhere([4321]), shown)
        self.assertEqual(StandInModel.seen, [])                           # the model was asked nothing

    def test_a_run_tells_the_model_when_a_reply_had_no_code_and_reports_what_was_read(self):
        StandInModel.replies = {"root": ["Let me think about this first.", self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "How many words are there?")
        self.assertEqual(code, 0, shown)
        self.assertIn("(no code this turn; the model was told)", shown)
        self.assertIn("Answer: three", shown)
        self.assertIn("tokens read: 80 new, 120 taken from the cache (the main conversation: 80 new, 120 from the cache)", shown)
        record = self.record()
        self.assertEqual([m["content"] for m in record["history"][4:6]], [rlm.NO_FENCE_MSG, "Turn 2/12:"])
        self.assertEqual((record["history_layout"], record["orchestrator"], record["code_block_feedback"]),
                         ("template", None, True))
        self.assertEqual(record["tokens"]["root_read"], 80)
        self.assertEqual(record["history"][0]["content"], rlm.SYSTEM_PROMPT)       # this adapter was trained with it
        self.assertEqual((record["answer"], record["at_limit"], record["stop"]), ("three", False, "answered"))
        self.assertEqual(len(StandInModel.templated), 2)             # this adapter has no note: the model's own template

    def test_a_question_can_be_run_with_the_second_model_file(self):
        # The stand-in says it holds "model.gguf". A second file of that name, in another folder, is taken for the one running.
        other = os.path.join(self.home.name, "other", "model.gguf")
        path = os.path.join(self.home.name, "config.toml")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace("[server]", f'abliterated = "{other}"\n[server]'))
        code, shown = self.run_ask(self.doc, "?", "--abliterated")
        self.assertEqual((code, "no model file at" in shown), (1, True), shown)      # the config names one that is not there
        os.makedirs(os.path.dirname(other))
        open(other, "w").close()
        StandInModel.replies = {"root": [self.ANSWER], "sub": []}
        StandInModel.adapter_loaded = False               # the adapter was trained for the first model and stays off
        code, shown = self.run_ask(self.doc, "How many words are there?", "--abliterated")
        self.assertEqual(code, 0, shown)
        self.assertIn("Loading the abliterated model (model.gguf)", shown)
        self.assertEqual((self.record()["model"], self.record()["adapter"], self.record()["answer"]), ("model.gguf", None, "three"))

    def test_the_message_can_be_switched_off_in_the_config(self):
        with open(os.path.join(self.home.name, "config.toml"), "a") as f:
            f.write("code_block_feedback = false\n")
        StandInModel.replies = {"root": ["Let me think about this first.", self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "?")
        self.assertEqual(code, 0, shown)
        self.assertIn("(no code this turn)\n", shown)
        self.assertEqual(self.record()["history"][4]["content"], "Turn 2/12:")

    def test_an_adapter_with_a_note_gets_the_prompt_layout_it_was_trained_with(self):
        with open(self.adapter[:-len(".gguf")] + ".json", "w") as f:
            json.dump({"history": "keep-think"}, f)
        first = "I will count.\n\n```repl\nn = len(context.split())\nprint(n, llm_query('say hi'))\n```"
        StandInModel.replies = {"root": [first, self.ANSWER], "sub": ["hi"]}
        code, shown = self.run_ask(self.doc, "How many words are there?")
        self.assertEqual(code, 0, shown)
        self.assertEqual(StandInModel.templated, [])                 # the prompts were written by bonsai
        root = [b["prompt"] for b in StandInModel.seen if b.get("id_slot") == 0]
        self.assertTrue(root[1].startswith(root[0] + first + "<|im_end|>\n<|im_start|>user\nREPL output:\n\n300 hi"))
        sub = [b["prompt"] for b in StandInModel.seen if b.get("id_slot") == 1]
        self.assertEqual(sub, ["<|im_start|>user\nsay hi<|im_end|>\n" + rlm.THINKING_OFF_TAIL])
        self.assertEqual(self.record()["history_layout"], "keep-think")
        self.assertNotIn("Note: this adapter was trained", shown)

    def test_another_layout_can_be_tried_on_purpose_and_the_run_says_so(self):
        StandInModel.replies = {"root": [self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "?", "--history", "keep-think")
        self.assertEqual(code, 0, shown)
        self.assertIn('Note: this adapter was trained with past replies written the "template" way; this run writes '
                      'them the "keep-think" way.', shown)
        self.assertEqual((StandInModel.templated, self.record()["history_layout"]), ([], "keep-think"))
        StandInModel.replies, StandInModel.adapter_loaded = {"root": [self.ANSWER], "sub": []}, False
        code, shown = self.run_ask(self.doc, "?", "--history", "keep-think", "--plain")
        self.assertEqual(code, 0, shown)
        self.assertNotIn("Note:", shown)                             # the plain model was not trained on either

    def test_a_note_this_version_cannot_follow_stops_the_run_before_the_model_is_loaded(self):
        with open(self.adapter[:-len(".gguf")] + ".json", "w") as f:
            json.dump({"history": "something newer"}, f)
        StandInModel.replies = {"root": ["never used"], "sub": []}
        code, shown = self.run_ask(self.doc, "?")
        self.assertEqual(code, 1)
        self.assertIn("names a prompt layout this version does not know", shown)
        self.assertEqual(StandInModel.seen, [])

    def test_the_second_set_of_instructions_on_request_with_this_machines_sizes(self):
        StandInModel.replies = {"root": [self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "?", "--orchestrate")
        self.assertEqual(code, 0, shown)
        record = self.record()
        self.assertEqual(record["orchestrator"], [40000, 8])
        self.assertEqual(record["history"][0]["content"], rlm.SYSTEM_PROMPT + "\n\n" + rlm.orchestrator_prompt((40000, 8)))
        self.assertIn("~40K characters per prompt", StandInModel.seen[0]["prompt"])
        with open(os.path.join(self.home.name, "config.toml"), "a") as f:
            f.write("orchestrator = true\norchestrator_sub_chars = 20000\norchestrator_batch = 4\n")
        StandInModel.replies = {"root": [self.ANSWER, self.ANSWER], "sub": []}
        self.run_ask(self.doc, "?")
        self.assertEqual(self.record()["orchestrator"], [20000, 4])  # from the config
        self.run_ask(self.doc, "?", "--no-orchestrate")
        self.assertEqual(self.record()["orchestrator"], None)        # and switched off for one run

    def test_the_plain_model_is_told_what_a_sub_call_can_really_take_here(self):
        StandInModel.replies, StandInModel.adapter_loaded = {"root": [self.ANSWER], "sub": []}, False
        code, shown = self.run_ask(self.doc, "?", "--plain")
        self.assertEqual(code, 0, shown)
        prompt = StandInModel.seen[0]["prompt"]                      # the stand-in's slots hold 24,576 tokens
        self.assertIn("Use for extraction, summarization, or Q&A over a chunk of text. Sub-LLM context window ≈ 60K chars.",
                      prompt)
        self.assertIn("Your context is a str of 1700 total characters. Each sub-LLM call can handle roughly ~20k tokens "
                      "at once.", prompt)
        self.assertNotIn("100k tokens", prompt)
        self.assertNotIn("500K chars", prompt)
        self.assertEqual(self.record()["sub_call_tokens"], 20480)

    def test_an_adapter_is_told_the_size_it_was_trained_with(self):
        StandInModel.replies = {"root": [self.ANSWER] * 3, "sub": []}
        code, shown = self.run_ask(self.doc, "?")                     # no note: trained with the paper's two sentences
        self.assertEqual(code, 0, shown)
        self.assertIn("Each sub-LLM call can handle roughly ~100k tokens at once.", StandInModel.seen[0]["prompt"])
        self.assertEqual(self.record()["sub_call_tokens"], None)
        with open(self.adapter[:-len(".gguf")] + ".json", "w") as f:  # an adapter whose note says it knows the real size
            json.dump({"sub_call_size": "real"}, f)
        self.run_ask(self.doc, "?")
        self.assertIn("roughly ~20k tokens at once.", StandInModel.seen[1]["prompt"])
        self.assertEqual(self.record()["sub_call_tokens"], 20480)
        self.assertEqual(ask.sub_call_size("auto", None), "real")
        self.assertEqual((ask.sub_call_size("paper", None), ask.sub_call_size("real", self.adapter)), ("paper", "real"))

    def test_either_size_can_be_set_in_the_config_whatever_the_model(self):
        with open(os.path.join(self.home.name, "config.toml"), "a") as f:
            f.write('sub_call_size = "real"\n')
        StandInModel.replies = {"root": [self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "?")                     # the adapter, told the real size on purpose
        self.assertEqual(code, 0, shown)
        record = self.record()
        self.assertEqual((record["sub_call_tokens"], record["history"][0]["content"]),
                         (20480, rlm.system_prompt(sub_call_tokens=20480)))
        self.assertIn("roughly ~20k tokens at once.", StandInModel.seen[0]["prompt"])

    def test_a_size_setting_that_is_neither_stops_the_run_before_the_model_is_loaded(self):
        with open(os.path.join(self.home.name, "config.toml"), "a") as f:
            f.write('sub_call_size = "huge"\n')
        StandInModel.replies = {"root": ["never used"], "sub": []}
        code, shown = self.run_ask(self.doc, "?")
        self.assertEqual(code, 1)
        self.assertIn("sub_call_size in the config must be \"auto\", \"real\" or \"paper\", not 'huge'", shown)
        self.assertEqual(StandInModel.seen, [])

    def test_out_of_turns_the_model_is_asked_once_for_its_best_answer_and_the_run_calls_it_a_guess(self):
        StandInModel.replies = {"root": ["Thinking, no code.", "Now something quite different, still no code.",
                                         self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "How many words are there?", "--turns", "2")
        self.assertEqual(code, 0, shown)
        self.assertIn("── out of turns: one more request, for the best answer so far ──", shown)
        self.assertIn("Answer: three\n   (a best guess: the run was out of turns before the model had submitted an "
                      "answer, so it was asked for the best one it had)\n", shown)
        self.assertIn("2 turns and one request for a best answer, 1 blocks run in the box", shown)
        record = self.record()
        self.assertEqual((record["answer"], record["at_limit"], record["stop"], record["turns"], record["answer_at_limit"]),
                         ("three", True, "turn limit", 2, True))
        self.assertEqual(record["history"][-3]["content"], "That was the last turn. " + rlm.AT_LIMIT_ASK)
        self.assertEqual([b["n_predict"] for b in StandInModel.seen], [6000, 6000, 1024])     # a shorter reply than a turn's
        self.assertTrue(StandInModel.seen[2]["prompt"].endswith(
            rlm.AT_LIMIT_ASK + "<|im_end|>\n" + rlm.THINKING_OFF_TAIL))

    def test_a_best_answer_in_plain_words_is_shown_as_the_answer(self):
        StandInModel.replies = {"root": ["Thinking, no code.", "Three hundred words."], "sub": []}
        code, shown = self.run_ask(self.doc, "How many words are there?", "--turns", "1")
        self.assertEqual(code, 0, shown)
        self.assertIn("Answer: Three hundred words.\n   (a best guess: the run was out of turns", shown)
        self.assertIn("1 turns and one request for a best answer, 0 blocks run in the box", shown)

    def test_a_reply_at_the_limit_that_goes_on_working_is_followed_by_one_begun_for_the_model(self):
        goes_on = "One more look.\n\n```repl\nprint(len(context.split()))\n```"
        StandInModel.replies = {"root": ["Thinking, no code.", goes_on, 'three, I think"\nanswer["ready"] = True\n```'],
                                "sub": []}
        code, shown = self.run_ask(self.doc, "How many words are there?", "--turns", "1")
        self.assertEqual(code, 0, shown)
        self.assertIn("── out of turns: one more request, for the best answer so far ──", shown)
        self.assertIn("── no answer in that reply: asked once more, with the reply begun for the model ──", shown)
        self.assertIn("Answer: three, I think\n   (a best guess: the run was out of turns", shown)
        self.assertIn("1 turns and two requests for a best answer, 1 blocks run in the box", shown)
        record = self.record()
        self.assertEqual((record["answer"], record["at_limit"], record["stop"]), ("three, I think", True, "turn limit"))
        self.assertEqual([m["content"] for m in record["history"][-2:]],
                         [rlm.AT_LIMIT_AGAIN, rlm.AT_LIMIT_BEGIN + 'three, I think"\nanswer["ready"] = True\n```'])
        # the second request ends with the words its reply was begun with, and is as short as the first
        self.assertTrue(StandInModel.seen[2]["prompt"].endswith(
            rlm.AT_LIMIT_AGAIN + "<|im_end|>\n" + rlm.THINKING_OFF_TAIL + rlm.AT_LIMIT_BEGIN))
        self.assertEqual([b["n_predict"] for b in StandInModel.seen], [6000, 1024, 1024])

    def test_the_request_at_a_limit_can_be_switched_off_in_the_config(self):
        with open(os.path.join(self.home.name, "config.toml"), "a") as f:
            f.write("answer_at_limit = false\n")
        StandInModel.replies = {"root": ["Thinking, no code.", "Now something quite different, still no code.",
                                         "never asked"], "sub": []}
        code, shown = self.run_ask(self.doc, "?", "--turns", "2")
        self.assertEqual(code, 2)
        self.assertIn("No answer (turn limit).", shown)
        self.assertNotIn("one more request", shown)
        self.assertIn("2 turns, 0 blocks run in the box", shown)
        record = self.record()
        self.assertEqual((record["answer"], record["at_limit"], record["answer_at_limit"]), (None, False, False))
        self.assertEqual(len(StandInModel.seen), 2)


class QuestionSet(LocalBoxCase):
    """measure/ask_set.py: questions with known answers, asked under different settings."""

    def setUp(self):
        super().setUp()
        self.folder = os.path.join(self.home.name, "proj")
        os.makedirs(self.folder)
        with open(os.path.join(self.folder, "settings.py"), "w") as f:
            f.write("PORT = 8123\nLIMIT_SECONDS = 30\n")
        self.questions = os.path.join(self.home.name, "questions.json")
        self.write_questions("PORT = 8123")
        real = ask_set.ROOT
        ask_set.ROOT = self.home.name                 # evidence paths and results are looked up under here
        self.addCleanup(setattr, ask_set, "ROOT", real)

    def write_questions(self, port_evidence):
        with open(self.questions, "w") as f:
            json.dump({"questions": [
                {"id": "port", "kind": "lookup", "question": "Which port?", "answer": "8123", "accept": [r"\b8123\b"],
                 "reject": [r"\b8124\b"], "evidence": [{"file": "proj/settings.py", "pattern": port_evidence}]},
                {"id": "limit", "kind": "lookup", "question": "How many seconds?", "answer": "30 s", "accept": [r"\b30\b"],
                 "evidence": [{"file": "proj/settings.py", "pattern": r"LIMIT_SECONDS = 30"}]}]}, f)

    @staticmethod
    def answer(text):
        return f"Found it.\n\n```repl\nanswer['content'] = {text!r}\nanswer['ready'] = True\n```"

    def run_set(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ask_set.main(["--questions", self.questions, "--folder", self.folder, *argv])
        return code, out.getvalue()

    def test_the_rule_for_a_right_answer(self):
        q = {"accept": [r"\bAF_UNIX\b", r"\b1\b"], "reject": ["AF_INET"]}
        self.assertTrue(ask_set.right(q, "It is af_unix (number 1)."))
        self.assertFalse(ask_set.right(q, "AF_UNIX, 11"))
        self.assertFalse(ask_set.right(q, "AF_UNIX = 1, not AF_INET"))
        self.assertFalse(ask_set.right(q, None))
        self.assertFalse(ask_set.right(q, ""))

    def test_the_set_is_checked_against_the_code_before_any_model_time_is_spent(self):
        self.assertEqual(self.run_set("--verify"), (0, "2 questions checked against the code: the lines that prove each "
                                                       "answer are there\n"))
        self.write_questions("PORT = 9999")           # as if the code had changed under the question
        StandInModel.replies = {"root": [self.answer("8123")], "sub": []}
        code, shown = self.run_set("--cases", "adapter")
        self.assertEqual(code, 1)
        self.assertIn("stale: port: proj/settings.py no longer has the lines that prove the answer (PORT = 9999)", shown)
        self.assertEqual(StandInModel.seen, [])
        self.assertEqual(ask_set.stale(ask_set.load_questions()["questions"], ROOT), [])     # the real set, the real code

    def test_cases_are_run_scored_saved_and_can_be_continued(self):
        StandInModel.replies = {"root": [self.answer("port 8123"), self.answer("about 45"),          # adapter
                                         self.answer("8124, or 8123")], "sub": []}                   # adapter+text, 1 of 2
        code, shown = self.run_set("--cases", "adapter", "adapter+text", "--turns", "3")
        self.assertEqual(code, 0, shown)
        saved = [f for f in os.listdir(os.path.join(self.home.name, "measure", "results")) if f.startswith("ask_set-")]
        self.assertEqual(len(saved), 1)
        path = os.path.join(self.home.name, "measure", "results", saved[0])
        with open(path) as f:
            rows = json.load(f)["rows"]
        self.assertEqual([(r["case"], r["id"], r["answered"], r["correct"], r["stop"]) for r in rows],
                         [("adapter", "port", True, True, "answered"), ("adapter", "limit", True, False, "answered"),
                          ("adapter+text", "port", True, False, "answered"),     # it names the rejected value too
                          ("adapter+text", "limit", False, False, "model error")])   # the stand-in had no reply left
        self.assertEqual([r["orchestrator"] for r in rows], [None, None, [40000, 8], [40000, 8]])
        self.assertEqual([(r["at_limit"], r["answer_at_limit"], r["sub_call_tokens"]) for r in rows[:3]],
                         [(False, True, None)] * 3)                  # the adapter: the size it was trained with
        self.assertEqual((rows[0]["turns"], rows[0]["adapter"], rows[0]["history_layout"], rows[0]["tokens_read"]),
                         (1, "adapter.gguf", "template", 40))
        self.assertIn("[2/4] adapter: limit ...\n   wrong: 'about 45' (expected '30 s'); 1 turns", shown)
        prompts = [b["prompt"] for b in StandInModel.seen]
        self.assertEqual(["act as an orchestrator" in p for p in prompts], [False, False, True, True])
        self.assertIn("Turn 1/3:", prompts[0])

        # continue: the run that lost its model is made again, the three that finished are not
        StandInModel.replies = {"root": [self.answer("30")], "sub": []}
        before = len(StandInModel.seen)
        code, shown = self.run_set("--cases", "adapter", "adapter+text", "--turns", "3", "--resume", path)
        self.assertEqual(code, 0, shown)
        self.assertEqual(len(StandInModel.seen) - before, 1)
        self.assertIn("1 runs to make, 3 already in", shown)
        self.assertRegex(shown, r"adapter\s+2\s+2\s+1\s+1\.0")
        self.assertRegex(shown, r"adapter\+text\s+2\s+2\s+1\s+1\.0")
        with open(path) as f:
            saved = json.load(f)
        self.assertEqual((len(saved["rows"]), saved["options"]), (4, ["--turns", "3"]))
        # one file, one group of settings: other options are refused, and none means "as the file was made"
        code, shown = self.run_set("--cases", "adapter", "--turns", "9", "--resume", path)
        self.assertEqual(code, 1)
        self.assertIn("that file was made with the options ['--turns', '3']", shown)
        code, shown = self.run_set("--cases", "adapter", "--resume", path)
        self.assertEqual((code, len(StandInModel.seen) - before), (0, 1), shown)       # nothing left to ask

    def test_a_result_file_can_be_named_and_is_continued_if_it_is_there(self):
        out = os.path.join(self.home.name, "cloud", "run-a", "ask_set.json")
        StandInModel.replies = {"root": [self.answer("8123")], "sub": []}          # the second question finds no reply
        code, shown = self.run_set("--cases", "adapter", "--turns", "2", "--out", out)
        self.assertEqual(code, 0, shown)
        with open(out) as f:
            self.assertEqual([(r["id"], r["stop"]) for r in json.load(f)["rows"]], [("port", "answered"),
                                                                                   ("limit", "model error")])
        StandInModel.replies = {"root": [self.answer("30")], "sub": []}
        code, shown = self.run_set("--cases", "adapter", "--turns", "2", "--out", out)
        self.assertEqual(code, 0, shown)
        self.assertIn("1 runs to make, 1 already in ask_set.json", shown)
        with open(out) as f:
            self.assertEqual([(r["id"], r["correct"]) for r in json.load(f)["rows"]], [("port", True), ("limit", True)])
        self.assertEqual(self.run_set("--cases", "adapter", "--turns", "5", "--out", out)[0], 1)    # other options

    def test_only_some_questions(self):
        StandInModel.replies = {"root": [self.answer("30")], "sub": []}
        code, shown = self.run_set("--cases", "adapter", "--only", "limit")
        self.assertEqual((code, len(StandInModel.seen)), (0, 1))
        self.assertEqual(self.run_set("--only", "nope")[0], 1)


class OtherMeasurements(LocalBoxCase):
    """measure/chain_check.py and measure/ask_cache.py, from their command lines, with the stand-in model."""

    def setUp(self):
        super().setUp()
        self.data = os.path.join(self.home.name, "loogle")
        os.makedirs(os.path.join(self.data, "items"))
        os.makedirs(os.path.join(self.data, "traces"))
        for module in (chain_check, ask_cache):
            self.addCleanup(setattr, module, "ROOT", module.ROOT)
            module.ROOT = self.home.name              # result files go under the test's own folder
        self.addCleanup(setattr, lockdown, "remove_strays", lockdown.remove_strays)
        lockdown.remove_strays = lambda: 0
        import bonsai.energy                          # these scripts take the meter from its own module
        self.addCleanup(setattr, bonsai.energy, "EnergyMeter", bonsai.energy.EnergyMeter)
        bonsai.energy.EnergyMeter = ask.EnergyMeter   # the stand-in the base class put in place: no readings

    def result_file(self, prefix):
        folder = os.path.join(self.home.name, "measure", "results")
        names = [f for f in os.listdir(folder) if f.startswith(prefix)]
        self.assertEqual(len(names), 1)
        with open(os.path.join(folder, names[0])) as f:
            return json.load(f)

    def test_a_chain_of_questions_from_the_command_line(self):
        for idx, gold in ((1, "A"), (2, "B")):
            with open(os.path.join(self.data, "items", f"{idx}.json"), "w") as f:
                json.dump({"root_prompt": f"Which letter is item {idx}?", "context": f"document {idx} " * 20,
                           "gold_answer": gold}, f)
        self.addCleanup(setattr, box_check, "paper_scorer", box_check.paper_scorer)
        box_check.paper_scorer = lambda: (lambda item, answer: 1.0 if answer == item["gold_answer"] else 0.0)
        StandInModel.replies = {"sub": [], "root": [
            block("result = unlock('wrong')\nprint(result)"),                                    # question 1
            block("result = unlock('A')\nprint(result['stage'], result['context'][:12])"),
            block("down = handoff(result)\nprint('handoff returned', down)"),
            block("print(context[:10])\nr = unlock('B')\nprint(r)\nanswer['content'] = 'B'\nanswer['ready'] = True"),   # question 2
            block("answer['content'] = 'A'\nanswer['ready'] = True")]}                           # question 1 again
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = chain_check.main(["1", "2", "--data", self.data, "--fast", "--turns", "6"])
        shown = out.getvalue()
        self.assertEqual(code, 0, shown)
        self.assertIn("A chain of 2 questions: items 1, 2.", shown)
        self.assertIn("question 2 of 2 (item 2), in a fresh run", shown)
        self.assertIn("the gate, on 'wrong': LOCKED: wrong answer, 1 attempt left", shown)
        self.assertIn("│ handoff returned ['B']", shown)
        self.assertIn("2 of 2 questions passed the gate; unlock was called 3 times and handoff 1 times", shown)
        saved = self.result_file("chain_check-")
        self.assertEqual((saved["gate"]["attempts"], saved["gate"]["all_passed"], saved["mode"], saved["adapter"]),
                         ([2, 1], True, "plain", "adapter.gguf"))
        self.assertEqual([(lv["stage"], lv["item"], lv["answer"], lv["turns"]) for lv in saved["levels"]],
                         [(1, "1", "A", 4), (2, "2", "B", 1)])
        self.assertEqual(len(saved["levels"][0]["root_read_by_turn"]), 4)
        prompts = [b["prompt"] for b in StandInModel.seen]
        self.assertIn("- `handoff`: handoff(pkg): solve the task package returned by unlock", prompts[0])
        self.assertIn("Which letter is item 1?\n\n[SEQUENCE] You need to solve 2 tasks in order: A, then B.", prompts[0])
        self.assertIn("Turn 1/6:", prompts[0])
        self.assertIn("Which letter is item 2?\n\n[SEQUENCE]", prompts[3])                       # a conversation of its own
        self.assertNotIn("Which letter is item 1?", prompts[3])
        transcripts = os.listdir(os.path.join(self.data, "local-runs"))
        self.assertEqual(sorted(os.listdir(os.path.join(self.data, "local-runs", transcripts[0]))),
                         ["question-1-item-1.json", "question-2-item-2.json"])

    def benchmark_script(self):
        """Two small items and the benchmark script pointed at them; returns a function that runs it."""
        for idx, gold in ((1, "A"), (2, "B")):
            with open(os.path.join(self.data, "items", f"{idx}.json"), "w") as f:
                json.dump({"root_prompt": f"Which letter is item {idx}?", "context": f"document {idx} " * 20,
                           "gold_answer": gold, "loogle_source": "test", "loogle_task": "letters"}, f)
        for name, value in (("paper_scorer", lambda: (lambda item, answer: 1.0 if answer == item["gold_answer"] else 0.0)),
                            ("DATA", self.data), ("ROOT", self.home.name), ("PORT", self.httpd.server_address[1]),
                            ("MODAL_RUN", os.path.join(self.home.name, "no-such-run"))):
            self.addCleanup(setattr, box_check, name, getattr(box_check, name))
            setattr(box_check, name, value)
        self.addCleanup(setattr, selftest, "run", selftest.run)
        selftest.run = lambda thorough=False: []
        import bonsai.energy
        bonsai.energy.EnergyMeter = lambda: type("NoMeter", (), {            # put back by setUp's cleanup
            "start": lambda s: False, "stop": lambda s: None, "latest": lambda s: None, "available": False,
            "mark": staticmethod(time.monotonic), "window": lambda s, a, b: None})()
        saved_home = os.environ["BONSAI_HOME"]
        options = ["--adapter", self.adapter, "--model", os.path.join(self.home.name, "model.gguf"), "--minutes", "5"]

        def check(*argv):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = box_check.main([*argv, *options])
            self.assertEqual(os.environ["BONSAI_HOME"], saved_home)          # put back as it was
            return code, out.getvalue()
        return check

    def test_the_benchmark_does_not_start_next_to_another_model_server(self):
        check = self.benchmark_script()
        server.model_servers = lambda besides=None: [4321]                # put back by setUp's cleanup
        code, shown = check("1", "2")
        self.assertEqual(code, 1, shown)
        self.assertIn(server.held_elsewhere([4321]), shown)
        self.assertEqual(StandInModel.seen, [])                           # the model was asked nothing

    def test_benchmark_questions_are_scored_saved_one_by_one_and_can_be_continued(self):
        check = self.benchmark_script()

        # the first question is answered; on the second the model server fails (nothing more is scripted)
        StandInModel.replies = {"sub": [], "root": [block("answer['content'] = 'A'\nanswer['ready'] = True")]}
        code, shown = check("1", "2")
        self.assertEqual(code, 0, shown)
        self.assertIn("paced: 1 s of work, then 2 s of rest for each second worked", shown)
        self.assertIn("adapter: [('adapter.gguf', 1.0)]", shown)
        self.assertIn("2 question(s) through this loop: score 50, 1 answered", shown)
        saved = self.result_file("box_check-")
        self.assertEqual([(r["idx"], r["reward"], r["stop"]) for r in saved["rows"]],
                         [(1, 1.0, "answered"), (2, 0.0, "model error")])
        self.assertEqual((saved["answer_at_limit"], saved["sub_call_size"], saved["history_layout"]),
                         (False, "paper", "template"))               # the Modal runs' settings
        self.assertIn("Each sub-LLM call can handle roughly ~100k tokens at once.", StandInModel.seen[0]["prompt"])
        self.assertEqual((saved["paced"], saved["minutes"], saved["max_turns"], saved["adapter"]), (True, 5.0, 12, "adapter.gguf"))
        self.assertEqual(saved["cooling"]["max_temp"], 75)
        path = os.path.join(self.home.name, "measure", "results",
                            [f for f in os.listdir(os.path.join(self.home.name, "measure", "results"))
                             if f.startswith("box_check-")][0])

        # continued: the question that lost the server is run again, the answered one is not
        asked = len(StandInModel.seen)
        StandInModel.replies = {"sub": [], "root": [block("answer['content'] = 'B'\nanswer['ready'] = True")]}
        code, shown = check("1", "2", "--resume", path, "--fast")
        self.assertEqual(code, 0, shown)
        self.assertIn("1 question(s) already in", shown)
        self.assertIn("NOT paced (--fast)", shown)
        self.assertEqual(len(StandInModel.seen) - asked, 1)
        self.assertIn("Which letter is item 2?", StandInModel.seen[-1]["prompt"])
        self.assertIn("2 question(s) through this loop: score 100, 2 answered", shown)
        self.assertEqual([(r["idx"], r["reward"]) for r in self.result_file("box_check-")["rows"]], [(1, 1.0), (2, 1.0)])
        transcripts = os.listdir(os.path.join(self.data, "local-runs"))
        self.assertEqual(len(transcripts), 1)                                 # one folder for the file, both times
        self.assertEqual(sorted(os.listdir(os.path.join(self.data, "local-runs", transcripts[0]))), ["1.json", "2.json"])

        # other settings do not go into the same file, and nothing is asked when all is done
        asked = len(StandInModel.seen)
        code, shown = check("1", "2", "--resume", path, "--max-turns", "5")
        self.assertEqual(code, 1)
        self.assertIn("that file was made with other settings (max_turns)", shown)
        code, shown = check("1", "2", "--resume", path)
        self.assertEqual((code, len(StandInModel.seen)), (0, asked), shown)

    def test_the_benchmark_script_can_run_the_loop_as_bonsai_ask_runs_it(self):
        check = self.benchmark_script()
        out = os.path.join(self.home.name, "cloud", "box_check-part1.json")
        asked_way = ["--answer-at-limit", "--sub-call-size", "real", "--max-turns", "1", "--fast", "--out", out]
        # question 1 is out of turns after one reply, is asked for its best answer and gives the right one;
        # question 2 answers in its one turn
        StandInModel.replies = {"sub": [], "root": ["Thinking, no code.", block("answer['content'] = 'A'\nanswer['ready'] = True"),
                                                    block("answer['content'] = 'X'\nanswer['ready'] = True")]}
        code, shown = check("1", "2", *asked_way)
        self.assertEqual(code, 0, shown)
        self.assertIn("stopped at the turn limit: one more request, for the best answer so far", shown)
        self.assertIn("2 question(s) through this loop: score 50, 2 answered", shown)
        self.assertIn("1 of the answers given only when asked at a limit (1 of them scored)", shown)
        with open(out) as f:
            saved = json.load(f)
        self.assertEqual([(r["idx"], r["reward"], r["stop"], r["at_limit"]) for r in saved["rows"]],
                         [(1, 1.0, "turn limit", True), (2, 0.0, "answered", False)])
        self.assertEqual((saved["answer_at_limit"], saved["sub_call_size"]), (True, "real"))
        self.assertIn("Each sub-LLM call can handle roughly ~20k tokens at once.", StandInModel.seen[0]["prompt"])
        self.assertEqual(os.listdir(os.path.join(self.data, "local-runs")), ["part1"])     # named after the result file

        # the same file again: nothing is left to ask. Other settings do not go into it
        asked = len(StandInModel.seen)
        code, shown = check("1", "2", *asked_way)
        self.assertEqual((code, len(StandInModel.seen)), (0, asked), shown)
        self.assertIn("2 question(s) already in box_check-part1.json", shown)
        code, shown = check("1", "2", "--max-turns", "1", "--fast", "--out", out)
        self.assertEqual(code, 1)
        self.assertIn("that file was made with other settings (answer_at_limit, sub_call_size)", shown)
        # a file made before the two settings existed was made without them
        old = os.path.join(self.home.name, "cloud", "box_check-old.json")
        with open(old, "w") as f:
            json.dump({k: v for k, v in saved.items() if k not in ("answer_at_limit", "sub_call_size")}, f)
        self.assertEqual(check("1", "2", *asked_way[:-1], old)[0], 1)
        self.assertEqual(check("1", "2", "--max-turns", "1", "--fast", "--out", old)[0], 0)

    def test_the_benchmark_script_writes_past_replies_the_way_the_adapter_was_trained_with(self):
        check = self.benchmark_script()
        with open(self.adapter[:-len(".gguf")] + ".json", "w") as f:
            json.dump({"history": "keep-think"}, f)
        first = block("print(len(context))")
        StandInModel.replies = {"sub": [], "root": [first, block("answer['content'] = 'A'\nanswer['ready'] = True")]}
        out = os.path.join(self.home.name, "cloud", "box_check-kt.json")
        code, shown = check("1", "--fast", "--out", out)
        self.assertEqual(code, 0, shown)
        self.assertEqual(StandInModel.templated, [])                  # written here, not by the server's template
        root = [b["prompt"] for b in StandInModel.seen if b.get("id_slot") == 0]
        self.assertTrue(root[1].startswith(root[0] + first + "<|im_end|>\n<|im_start|>user\nREPL output:"))
        with open(out) as f:
            self.assertEqual(json.load(f)["history_layout"], "keep-think")
        # a result file made with the other layout is not continued with this one
        with open(self.adapter[:-len(".gguf")] + ".json", "w") as f:
            json.dump({"history": "template"}, f)
        code, shown = check("1", "2", "--fast", "--out", out)
        self.assertEqual(code, 1)
        self.assertIn("that file was made with other settings (history_layout)", shown)

    def test_a_recorded_conversation_fed_to_the_server_in_both_layouts(self):
        replies = ["First reply, with some length to it.", "Second reply.", "Third."]
        messages = [{"role": "system", "content": "Rules."}, {"role": "user", "content": "Q?"},
                    {"role": "user", "content": "Turn 1/12:"}]
        steps = []
        for turn, reply in enumerate(replies):
            steps.append({"prompt": [dict(m) for m in messages], "completion": [{"role": "assistant", "content": reply}]})
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"REPL output:\n\n{turn}"},
                         {"role": "user", "content": f"Turn {turn + 2}/12:"}]
        with open(os.path.join(self.data, "traces", "trace_7.json"), "w") as f:
            json.dump({"trajectory": steps}, f)
        StandInModel.adapter_loaded = False
        saved_home = os.environ["BONSAI_HOME"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ask_cache.main(["7", "--data", self.data, "--fast", "--port", str(self.httpd.server_address[1])])
        shown = out.getvalue()
        self.assertEqual(code, 0, shown)
        self.assertEqual(os.environ["BONSAI_HOME"], saved_home)                  # put back as it was
        row = self.result_file("ask_cache-")["rows"][0]
        kept, own = row["keep-think"], row["template"]
        self.assertEqual((kept["turns"], kept["replies_tokens"]), (3, len(replies[0]) + len(replies[1])))
        # written as generated, nothing is read a second time; with the model's template the two past replies are
        self.assertEqual(kept["tokens_read_again"], 0)
        self.assertGreaterEqual(own["tokens_read_again"], len(replies[0]) + len(replies[1]))
        self.assertEqual(kept["tokens_read"], kept["tokens_new"])
        self.assertIn("item 7: 3 turns", shown)
        # the first prompt is the same text in both layouts and cost the same to read: neither borrowed from the other
        self.assertEqual(kept["first_prompt_read"], own["first_prompt_read"])
        self.assertNotIn("CAUTION", shown)
        self.assertFalse(ask_cache.borrowed(row))
        self.assertTrue(ask_cache.borrowed({"template": {"first_prompt_read": 900}, "keep-think": {"first_prompt_read": 40}}))
        self.assertEqual(shown.count("loading the model for the"), 2)            # a server of its own for each layout
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ask_cache.main(["8", "--data", self.data]), 1)      # no such recorded run


class ChatWithAndWithoutTheAdapter(AskCase):
    """measure/chat_adapter.py from its command line, with the stand-in model."""

    def setUp(self):
        super().setUp()
        for name, value in (("ROOT", self.home.name), ("other_model_servers", lambda: [])):
            self.addCleanup(setattr, chat_adapter, name, getattr(chat_adapter, name))
            setattr(chat_adapter, name, value)
        import bonsai.energy
        self.addCleanup(setattr, bonsai.energy, "EnergyMeter", bonsai.energy.EnergyMeter)
        bonsai.energy.EnergyMeter = lambda: type("NoMeter", (), {
            "start": lambda s: False, "stop": lambda s: None, "latest": lambda s: None, "available": False,
            "mark": staticmethod(time.monotonic), "window": lambda s, a, b: None})()
        self.questions = os.path.join(self.home.name, "chat.json")
        with open(self.questions, "w") as f:
            json.dump({"cases": [
                {"id": "capital", "kind": "fact", "turns": [{"say": "Capital of Australia?", "accept": ["canberra"]}]},
                {"id": "dog", "kind": "memory", "turns": [{"say": "My dog is Biscuit."},
                                                          {"say": "Its name?", "accept": ["biscuit"], "reject": ["rex"]}]}]}, f)
        self.options = ["--questions", self.questions, "--samples", "1", "--fast", "--port",
                        str(self.httpd.server_address[1]), "--model", os.path.join(self.home.name, "model.gguf"),
                        "--adapter", self.adapter]

    def run_it(self, *argv):
        saved_home = os.environ["BONSAI_HOME"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = chat_adapter.main([*argv, *self.options])
        self.assertEqual(os.environ["BONSAI_HOME"], saved_home)              # put back as it was
        return code, out.getvalue()

    def test_judging_a_reply(self):
        monday = datetime.datetime(2026, 11, 23, 9, 0)
        turn = {"say": "?", "accept": ["thursday", "10[:.]30"], "reject": ["tuesday"]}
        self.assertEqual(chat_adapter.judge(turn, "Thursday at 10:30.", "eos", monday),
                         {"loop_habit": False, "empty": False, "cut_off": False, "right": True})
        self.assertFalse(chat_adapter.judge(turn, "Tuesday, then Thursday 10:30", "eos", monday)["right"])
        self.assertFalse(chat_adapter.judge(turn, "Thursday", "eos", monday)["right"])
        loop = chat_adapter.judge({"say": "?"}, "```repl\nprint(context[:100])\n```", "limit", monday)
        self.assertEqual(loop, {"loop_habit": True, "empty": False, "cut_off": True})          # nothing to check: no "right"
        self.assertTrue(chat_adapter.judge({"say": "?"}, "answer['ready'] = True", "eos", monday)["loop_habit"])
        self.assertFalse(chat_adapter.judge({"say": "?"}, "```python\nprint(1)\n```", "eos", monday)["loop_habit"])
        self.assertTrue(chat_adapter.judge({"say": "?"}, "  \n", "eos", monday)["empty"])
        day = {"say": "?", "accept_weekday": True}
        self.assertTrue(chat_adapter.judge(day, "Monday", "eos", monday)["right"])
        self.assertTrue(chat_adapter.judge(day, "It is Mon.", "eos", monday)["right"])
        self.assertFalse(chat_adapter.judge(day, "Tuesday", "eos", monday)["right"])

    def test_the_question_file_is_checked_first(self):
        self.assertEqual(self.run_it("--verify")[0], 0)
        with open(self.questions, "w") as f:
            json.dump({"cases": [{"id": "a", "kind": "x", "turns": [{"say": "Hi", "accept": ["(unclosed"]}]},
                                 {"id": "a", "kind": "x", "turns": []}]}, f)
        code, shown = self.run_it()
        self.assertEqual(code, 1)
        for piece in ("two cases share an id", "'(unclosed' is not a pattern", "a: no turns"):
            self.assertIn(piece, shown)
        self.assertEqual(StandInModel.seen, [])                              # no model time was spent
        with open(chat_adapter.QUESTIONS) as f:                              # the real file passes its own check
            self.assertEqual(chat_adapter.problems(json.load(f)["cases"]), [])

    def test_the_same_messages_with_the_adapter_off_and_on(self):
        StandInModel.adapter_loaded = False
        StandInModel.replies = {"root": [], "sub": ["Canberra.", "Noted.", "Biscuit"]}
        code, shown = self.run_it("--settings", "off")
        self.assertEqual(code, 0, shown)
        self.assertIn("2 cases with 3 messages; 2 have a checkable answer", shown)
        self.assertIn("off capital         right", shown)
        prompts = [b["prompt"] for b in StandInModel.seen]
        self.assertEqual(len(prompts), 3)
        self.assertIn("You are a helpful assistant running locally", prompts[0])          # the chat's own prompt
        self.assertRegex(prompts[0], r"<\|im_start\|>user\n\(\w{3} \d{4}-\d\d-\d\d \d\d:\d\d\) Capital of Australia\?")
        self.assertIn("My dog is Biscuit.", prompts[2])                                   # the second turn sees the first
        self.assertNotIn("Capital of Australia", prompts[1])                              # each case is a new conversation
        self.assertEqual(StandInModel.seen[0]["seed"], 1000)
        self.assertEqual(StandInModel.seen[0]["n_predict"], 600)

        StandInModel.adapter_loaded = True
        StandInModel.replies = {"root": [], "sub": ["```repl\nprint(context[:200])\n```", "Noted.", "Rex, or Biscuit"]}
        code, shown = self.run_it("--settings", "on")
        self.assertEqual(code, 0, shown)
        self.assertIn("on  capital         WRONG", shown)
        self.assertIn("LOOP HABIT", shown)
        folder = os.path.join(self.home.name, "measure", "results")
        saved = []
        for name in sorted(os.listdir(folder)):
            with open(os.path.join(folder, name)) as f:
                saved.append(json.load(f))
        self.assertEqual([(r["id"], r["turn"], r["adapter"], r.get("right"), r["loop_habit"]) for r in saved[1]["rows"]],
                         [("capital", 0, "on", False, True), ("dog", 0, "on", None, False), ("dog", 1, "on", False, False)])
        both = saved[0]["rows"] + saved[1]["rows"]
        lines = chat_adapter.table(both).splitlines()
        self.assertEqual([line.split()[:4] for line in lines[1:]], [["off", "3", "2/2", "0"], ["on", "3", "0/2", "1"]])
        worth = chat_adapter.differences(both)
        self.assertEqual(len(worth), 2)
        self.assertIn("capital (turn 1, sample 1): right only with the adapter off", worth[0])
        self.assertIn("dog (turn 2, sample 1): right only with the adapter off", worth[1])

    def test_it_does_not_start_beside_another_model_server_or_with_the_wrong_adapter_setting(self):
        chat_adapter.other_model_servers = lambda: [4242]
        code, shown = self.run_it()
        self.assertEqual(code, 1)
        self.assertIn("a model server is already running (process 4242)", shown)
        self.assertEqual(StandInModel.seen, [])


@unittest.skipUnless(DOCKER_READY, "needs Docker and the box's image")
class WholeRun(AskCase):
    """`bonsai ask` from the command line down to code running in a real box; only the model is a stand-in."""

    def setUp(self):
        super().setUp()
        self.boxes_before = self.boxes()

    @staticmethod
    def boxes():
        return set(lockdown.run(["ps", "-aq", "--filter", f"label={lockdown.LABEL}"]).stdout.split())

    def test_a_question_about_a_file(self):
        StandInModel.replies = {
            "root": ["I will count.\n\n```repl\nn = context.count('beta')\nprint(n, llm_query('say hi'))\n```",
                     "Done.\n\n```repl\nanswer['content'] = 'beta appears %d times' % n\nanswer['ready'] = True\n```"],
            "sub": ["hi from the stand-in"]}
        code, shown = self.run_ask(self.doc, "How often does beta appear?")
        self.assertEqual(code, 0, shown)
        self.assertIn("Text: doc.txt, 1,700 characters", shown)
        self.assertIn("The box is locked down.", shown)
        self.assertIn("│ 100 hi from the stand-in", shown)
        self.assertIn("Answer: beta appears 100 times", shown)
        self.assertIn("2 turns, 2 blocks run in the box, 1 sub-calls", shown)
        self.assertIn("Loading the model with the trained adapter", shown)
        root_calls = [b for b in StandInModel.seen if b.get("id_slot") == 0]
        self.assertEqual((root_calls[0]["temperature"], root_calls[0]["n_predict"]), (0.2, 6000))
        self.assertIn("Answer the following: How often does beta appear?\n\nYour context is a str of 1700 total "
                      "characters.", root_calls[0]["prompt"])
        sub_call = [b for b in StandInModel.seen if b.get("id_slot") == 1][0]
        self.assertEqual(sub_call["n_predict"], 4096)
        self.assertNotIn("temperature", sub_call)
        self.assertTrue(sub_call["prompt"].startswith("<|im_start|>user\nsay hi<|im_end|>"))
        saved = os.listdir(os.path.join(self.home.name, "asks"))
        self.assertEqual(len(saved), 1)
        with open(os.path.join(self.home.name, "asks", saved[0])) as f:
            record = json.load(f)
        self.assertEqual((record["answer"], record["turns"], record["adapter"]),
                         ("beta appears 100 times", 2, "adapter.gguf"))
        self.assertEqual(self.boxes() - self.boxes_before, set())      # other sessions' boxes are not ours to judge

    def test_a_folder_and_the_plain_model(self):
        folder = os.path.join(self.home.name, "proj")
        os.makedirs(folder)
        with open(os.path.join(folder, "a.py"), "w") as f:
            f.write("def f():\n    return 1\n")
        StandInModel.replies = {"root": ["```repl\nanswer['content'] = context.split('\\n')[0]\nanswer['ready'] = True\n```"],
                                "sub": []}
        StandInModel.adapter_loaded = False
        code, shown = self.run_ask(folder, "What is the first line?", "--plain")
        self.assertEqual(code, 0, shown)
        self.assertIn("Answer: <File>: a.py", shown)
        self.assertIn("Loading the model without the adapter", shown)
        self.assertIn("Each file begins with a line in the format `<File>: relative_path`", StandInModel.seen[0]["prompt"])

    def test_a_server_left_running_with_the_other_setting_is_not_used(self):
        StandInModel.adapter_loaded = True         # but the plain model is asked for, and it cannot be replaced
        StandInModel.replies = {"root": ["never used"], "sub": []}
        code, shown = self.run_ask(self.doc, "?", "--plain")
        self.assertEqual(code, 1)
        self.assertIn("is running with the trained adapter and could not be replaced", shown)
        self.assertEqual(StandInModel.seen, [])

    def test_out_of_turns_the_best_answer_is_submitted_in_the_same_box(self):
        StandInModel.replies = {"root": ["Counting.\n\n```repl\nn = context.count('beta')\n```", "Still thinking, no code.",
                                         "```repl\nanswer['content'] = 'beta %d times' % n\nanswer['ready'] = True\n```"],
                                "sub": []}
        code, shown = self.run_ask(self.doc, "How often does beta appear?", "--turns", "2", "--fast")
        self.assertEqual(code, 0, shown)
        self.assertIn("Answer: beta 100 times\n   (a best guess: the run was out of turns", shown)   # `n` was still there
        self.assertNotIn("Taking it slowly", shown)

    def test_running_out_of_turns_is_reported(self):
        StandInModel.replies = {"root": ["Thinking, no code.", "Now something quite different, still no code."], "sub": []}
        code, shown = self.run_ask(self.doc, "?", "--turns", "2", "--fast")     # the stand-in has no reply to the request
        self.assertEqual(code, 2)
        self.assertIn("No answer (turn limit: the request for a best answer failed: ", shown)
        self.assertNotIn("Taking it slowly", shown)

    def test_the_temperature_limit_can_be_set_for_one_run(self):
        seen = {}
        real = ask.Throttle

        def spy(pid, **kw):
            seen.update(kw)
            return real(None)
        ask.Throttle = spy
        try:
            StandInModel.replies = {"root": ["```repl\nanswer['content'] = 'x'\nanswer['ready'] = True\n```"], "sub": []}
            code, _ = self.run_ask(self.doc, "?", "--max-temp", "62")
        finally:
            ask.Throttle = real
        self.assertEqual((code, seen["max_temp"], seen["rest_ratio"], seen["burst_s"], seen["max_hold_s"]),
                         (0, 62.0, 2.0, 1.0, 180))
        self.assertIsNone(seen["meter"])                         # no temperature readings in this test

    def test_a_model_that_repeats_itself_is_stopped(self):
        program = "Let me build the index.\n\n```repl\nindex = {}\nfor line in context.splitlines():\n    index[line] = 1\nprint(len(index))\n```"
        StandInModel.replies = {"root": [program, program, program, program, program], "sub": []}
        code, shown = self.run_ask(self.doc, "?")
        self.assertEqual(code, 2)
        self.assertIn("the model kept writing nearly the same thing", shown)
        self.assertEqual(len([b for b in StandInModel.seen if b.get("id_slot") == 0]), 3)   # stopped after the third


if __name__ == "__main__":
    unittest.main()
