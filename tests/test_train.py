"""Tests for the training track's local pieces: sample building, the evaluation subset, the report."""

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "train"))

import cohort  # noqa: E402
import report  # noqa: E402
import sftdata  # noqa: E402
from bonsai import config, prompt  # noqa: E402


def load_modal_app():
    """train/modal_app.py, imported with a stand-in for the `modal` package: enough to reach its plain
    functions (which layout a server gets, the note files, how chains are cut). Nothing is sent anywhere."""
    if "modal_app" in sys.modules:
        return sys.modules["modal_app"]

    class Anything:
        def __getattr__(self, name):
            return lambda *args, **kw: self

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, **kw):
            return lambda fn: fn

    stand_in = types.ModuleType("modal")
    stand_in.App, stand_in.Image, stand_in.Volume, stand_in.is_local = App, Anything(), Anything(), lambda: True
    real = sys.modules.get("modal")
    sys.modules["modal"] = stand_in
    sys.modules.setdefault("bonsai_prompt", prompt)          # the name bonsai/prompt.py has in the containers
    try:
        import modal_app
    finally:
        if real is None:
            del sys.modules["modal"]
        else:
            sys.modules["modal"] = real
    return modal_app


# The lines of Qwen3.5's chat template that matter here, in a template small enough to read.
MINI_TEMPLATE = """{%- for message in messages %}
    {%- if message.role == "assistant" %}
        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' + message.content }}
        {%- else %}
            {{- '<|im_start|>assistant\n' + message.content }}
        {%- endif %}
    {%- endif %}
{%- endfor %}"""


def trace(uid="u1", kind="code/cg-pair", turns=3, descriptor="loogle-synth-compact-v6", clean=True, row_kind="root",
          train_from_turn=-1):
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "question"}]
    for t in range(1, turns + 1):
        messages.append({"role": "user", "content": f"Turn {t}/8:"})
        messages.append({"role": "assistant", "content": f"reply {t}", "reasoning_content": ""})
    return {"messages": messages, "clean": clean, "descriptor": descriptor, "row_kind": row_kind,
            "source_uid": uid, "task_id": f"loogle-strategy-synth:train:{kind}:1", "train_from_turn": train_from_turn}


class KeepRow(unittest.TestCase):
    def test_keeps_clean_root_rows(self):
        self.assertTrue(sftdata.keep_row(trace()))

    def test_drops_what_the_paper_dropped(self):
        self.assertFalse(sftdata.keep_row(trace(clean=False)))
        self.assertFalse(sftdata.keep_row(trace(row_kind="subcall")))
        for d in sftdata.EXCLUDED_DESCRIPTORS:
            self.assertFalse(sftdata.keep_row(trace(descriptor=d)))

    def test_clean_may_be_a_string(self):
        row = trace()
        row["clean"] = "True"
        self.assertTrue(sftdata.keep_row(row))

    def test_drops_rows_without_a_model_turn(self):
        row = trace(turns=0)
        self.assertFalse(sftdata.keep_row(row))


class TurnSamples(unittest.TestCase):
    def test_one_sample_per_model_turn_with_everything_before_it(self):
        samples = sftdata.turn_samples(trace(turns=3))
        self.assertEqual([s["turn"] for s in samples], [1, 2, 3])
        self.assertEqual([s["target"] for s in samples], ["reply 1", "reply 2", "reply 3"])
        for s in samples:
            self.assertEqual(s["history"][-1]["role"], "user")
            self.assertNotIn(s["target"], [m["content"] for m in s["history"]])
        # the second sample's context holds the first reply
        self.assertIn("reply 1", [m["content"] for m in samples[1]["history"]])
        self.assertEqual(len(samples[2]["history"]), 2 + 2 * 2 + 1)

    def test_history_carries_only_role_and_content(self):
        for m in sftdata.turn_samples(trace())[0]["history"]:
            self.assertEqual(set(m), {"role", "content"})

    def test_earlier_turns_are_context_only_when_training_starts_late(self):
        samples = sftdata.turn_samples(trace(turns=4, train_from_turn=3))
        self.assertEqual([s["turn"] for s in samples], [3, 4])

    def test_replies_can_be_trimmed_of_white_space_at_their_edges(self):
        row = trace(turns=2)
        for m in row["messages"]:
            if m["role"] == "assistant":
                m["content"] = "\n" + m["content"] + "\n\n"
        raw, trimmed = sftdata.turn_samples(row), sftdata.turn_samples(row, trim_replies=True)
        self.assertTrue(raw[0]["target"].endswith("\n\n") and raw[1]["history"][-2]["content"].endswith("\n\n"))
        self.assertEqual(trimmed[0]["target"], raw[0]["target"].strip())                       # the target
        self.assertEqual(trimmed[1]["history"][-2]["content"], raw[0]["target"].strip())       # and the same turn as history
        self.assertEqual([m["content"] for m in trimmed[1]["history"] if m["role"] != "assistant"],
                         [m["content"] for m in raw[1]["history"] if m["role"] != "assistant"])   # nothing else is touched

    def test_kind_and_uid(self):
        s = sftdata.turn_samples(trace(uid="abc", kind="finance/rank"))[0]
        self.assertEqual((s["uid"], s["kind"]), ("abc", "finance/rank"))


class SplitRows(unittest.TestCase):
    def setUp(self):
        self.rows = ([trace(uid=f"c{i}", kind="code/cg-pair") for i in range(10)]
                     + [trace(uid=f"f{i}", kind="finance/rank") for i in range(4)]
                     + [trace(uid=f"t{i}", kind="finance/trend") for i in range(3)])

    def test_holds_out_whole_trajectories_from_kinds_that_can_spare_them(self):
        train, held = sftdata.split_rows(self.rows, holdout_per_kind=1, seed=0)
        self.assertEqual(len(train) + len(held), len(self.rows))
        self.assertEqual(sorted(sftdata.task_kind(r) for r in held), ["code/cg-pair", "finance/rank"])
        self.assertFalse({sftdata.uid(r) for r in train} & {sftdata.uid(r) for r in held})

    def test_same_split_whatever_the_input_order(self):
        _, a = sftdata.split_rows(self.rows, 1, seed=0)
        _, b = sftdata.split_rows(list(reversed(self.rows)), 1, seed=0)
        self.assertEqual([sftdata.uid(r) for r in a], [sftdata.uid(r) for r in b])


class SeveralFamilies(unittest.TestCase):
    """The paper's recipe for all its families, and an equal share of each."""

    def test_the_papers_rules_for_all_families(self):
        self.assertTrue(sftdata.keep_row(trace(descriptor="best-of-3")))                      # LooGLE's own rule: kept
        best = trace(descriptor="best-of-3")
        self.assertFalse(sftdata.keep_row(best, sftdata.EXCLUDED_ALL, sftdata.FASTEST_ONLY))  # not marked as the fastest
        best["selected_fastest"] = True
        self.assertTrue(sftdata.keep_row(best, sftdata.EXCLUDED_ALL, sftdata.FASTEST_ONLY))
        for group in ("corpusqa-synth-survey-v2", "longreason-expanded-star-v3", "trick_synth-v6",
                      "loogle-synth-targeted-deadline"):
            self.assertFalse(sftdata.keep_row(trace(descriptor=group), sftdata.EXCLUDED_ALL, sftdata.FASTEST_ONLY))
        self.assertTrue(sftdata.keep_row(trace(descriptor="trick_synth-v7"), sftdata.EXCLUDED_ALL, sftdata.FASTEST_ONLY))
        self.assertFalse(sftdata.keep_row(trace(row_kind="subcall"), sftdata.EXCLUDED_ALL, sftdata.FASTEST_ONLY))
        self.assertEqual(len(sftdata.ALL_FAMILIES), 8)

    def test_a_family_gives_whole_trajectories_up_to_its_share(self):
        rows = [trace(uid=f"u{i}", turns=2) for i in range(10)]
        reached = []

        def encode_row(row):                       # each turn: 40 tokens of context and 10 of target
            reached.append(sftdata.uid(row))
            return [{"prompt": [0] * 40, "target": [0] * 10, "uid": sftdata.uid(row)} for _ in sftdata.turn_samples(row)]
        train, held, n = sftdata.family_share(rows, encode_row, 250, 2, 0, 12000)
        # two held out; then trajectories of 100 tokens each until 250 are passed: three of them
        self.assertEqual((len(held), len(train), n["train_rows"], n["train_tokens"], n["held_rows"]), (4, 6, 3, 300, 2))
        self.assertEqual(len(reached), 5)                              # the other five rows were never tokenized
        self.assertEqual(len({x["uid"] for x in held} & {x["uid"] for x in train}), 0)
        again = sftdata.family_share(rows, encode_row, 250, 2, 0, 12000)
        self.assertEqual([x["uid"] for x in again[0]], [x["uid"] for x in train])                # the seed fixes the choice
        other = sftdata.family_share(rows, encode_row, 250, 2, 1, 12000)
        self.assertNotEqual([x["uid"] for x in other[0]], [x["uid"] for x in train])
        everything = sftdata.family_share(rows, encode_row, 0, 2, 0, 12000)
        self.assertEqual((len(everything[0]), everything[2]["train_rows"]), (16, 8))             # no share: all of it
        # a sample over the limit is left out and counted, on both sides
        train, held, n = sftdata.family_share(rows, encode_row, 0, 2, 0, 49)
        self.assertEqual((train, held, n["dropped_too_long"]), ([], [], 16))

    def test_a_mix_takes_the_same_share_from_a_large_family_and_a_small_one(self):
        app = load_modal_app()

        class Tok:
            chat_template = MINI_TEMPLATE

            def convert_tokens_to_ids(self, token):
                return 7

            def apply_chat_template(self, messages, **kw):
                return prompt.conversation(messages)

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": list(range(len(text.split())))}
        families = {"large": [trace(uid=f"a{i}", turns=3) for i in range(40)],
                    "small": [trace(uid=f"b{i}", turns=3) for i in range(6)] + [trace(uid="x", descriptor="trick_synth-v6")]}
        with redirect_stdout(io.StringIO()):
            train, held, stats = app.load_mix(Tok(), "unused", ["large", "small"], 200, 2, 0, 12000, "keep-think",
                                              rows_of=families.__getitem__)
        self.assertEqual({x["kind"] for x in train}, {"large", "small"})
        large, small = stats["families"]["large"], stats["families"]["small"]
        self.assertEqual((small["rows"], small["held_rows"], small["train_rows"]), (6, 2, 4))    # all it has, less the group left out
        self.assertLess(large["train_rows"], 38)                                                # the large one stops at its share
        self.assertGreaterEqual(large["train_tokens"], 200)
        self.assertEqual((stats["train_samples"], stats["held_samples"]), (len(train), len(held)))
        self.assertEqual((large["left_out_for_layout"], small["left_out_for_layout"]), (0, 0))


class Layout(unittest.TestCase):
    """How past replies are written: the template change, and reading a template from where it is stored."""

    def test_the_one_line_that_changes(self):
        kept = sftdata.keep_think_template(MINI_TEMPLATE)
        self.assertEqual(kept, MINI_TEMPLATE.replace(
            "{%- if loop.index0 > ns.last_query_index %}",
            "{%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}"))
        self.assertEqual(sftdata.keep_think_template(kept), kept)                 # doing it twice changes nothing more
        self.assertEqual(sftdata.plain_template(kept), MINI_TEMPLATE)
        self.assertEqual((sftdata.layout_of(MINI_TEMPLATE), sftdata.layout_of(kept)), ("template", "keep-think"))
        self.assertEqual(sftdata.chat_template_for("keep-think", MINI_TEMPLATE), kept)
        self.assertEqual(sftdata.chat_template_for("template", kept), MINI_TEMPLATE)
        with self.assertRaises(ValueError):
            sftdata.chat_template_for("something else", MINI_TEMPLATE)

    def test_a_template_without_that_line_is_refused(self):
        for other in ("{{ messages }}", MINI_TEMPLATE + MINI_TEMPLATE):
            with self.assertRaises(ValueError):
                sftdata.keep_think_template(other)

    def test_the_condition_is_the_one_in_the_papers_template(self):
        path = os.path.join(ROOT, "harness-cg", "training", "qwen3.8_nothink_chat_template.jinja")
        if not os.path.exists(path):
            self.skipTest("the paper's repository is not checked out beside the project")
        with open(path) as f:
            self.assertIn(sftdata._KEEPS_THINK_BLOCKS, f.read())

    def test_reading_the_template_of_a_model_folder(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
                json.dump({"chat_template": "from the settings"}, f)
            self.assertEqual(sftdata.read_chat_template(d), "from the settings")
            with open(os.path.join(d, "chat_template.jinja"), "w") as f:
                f.write("from its own file")
            self.assertEqual(sftdata.read_chat_template(d), "from its own file")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
                json.dump({"model_max_length": 5}, f)
            with self.assertRaises(ValueError):
                sftdata.read_chat_template(d)

    def test_reading_the_template_of_a_llama_cpp_model_file(self):
        def text(s):
            data = s.encode()
            return struct.pack("<Q", len(data)) + data

        entries = [text("general.name") + struct.pack("<I", 8) + text("tiny"),
                   text("some.count") + struct.pack("<I", 4) + struct.pack("<I", 7),
                   text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + text("a") + text("bc") + text("né"),
                   text("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 3) + struct.pack("<fff", 1.0, 2.0, 3.0),
                   text("tokenizer.chat_template") + struct.pack("<I", 8) + text(MINI_TEMPLATE),
                   text("after.it") + struct.pack("<I", 7) + b"\x01"]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny.gguf")
            with open(path, "wb") as f:
                f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries))
            self.assertEqual(sftdata.gguf_chat_template(path), MINI_TEMPLATE)
            with open(path, "wb") as f:
                f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + entries[0] + entries[1])
            with self.assertRaises(ValueError):
                sftdata.gguf_chat_template(path)
            with open(path, "wb") as f:
                f.write(b"not a model file")
            with self.assertRaises(ValueError):
                sftdata.gguf_chat_template(path)


MODEL_FILE = config.defaults()["model"]["path"]
try:
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:
    jinja2 = None


@unittest.skipUnless(jinja2 and os.path.exists(os.path.expanduser(MODEL_FILE)), "needs jinja2 and the model file")
class TheModelsOwnTemplate(unittest.TestCase):
    """With the real chat template, read from the model file: what bonsai writes by hand on the Mac is what
    training and the evaluation servers get from the changed template, to the character."""

    @classmethod
    def setUpClass(cls):
        def refuse(message):
            raise jinja2.exceptions.TemplateError(message)

        def compiled(text):
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
            env.globals["raise_exception"] = refuse
            return env.from_string(text)
        own = sftdata.gguf_chat_template(os.path.expanduser(MODEL_FILE))
        cls.own, cls.kept = compiled(own), compiled(sftdata.keep_think_template(own))

    @staticmethod
    def write(template, messages):
        return template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)

    CONVERSATIONS = [
        [{"role": "user", "content": "  one question for a sub-call\n"}],
        [{"role": "system", "content": "Rules.\n"}, {"role": "user", "content": "Answer the following: Q?\n\nYour context ..."},
         {"role": "user", "content": "Turn 1/12:"}],
        [{"role": "system", "content": "Rules.\n"}, {"role": "user", "content": "Q?"}, {"role": "user", "content": "Turn 1/12:"},
         {"role": "assistant", "content": "I look first.\n\n```repl\nprint(len(context))\n```"},
         {"role": "user", "content": "REPL output:\n\n5\n\n\nREPL variables: ['answer', 'context']\n"},
         {"role": "user", "content": "Turn 2/12:"}, {"role": "assistant", "content": "No code this time."},
         {"role": "user", "content": "No REPL output: your message contained no ```repl block, so nothing ran."},
         {"role": "user", "content": "Turn 3/12:"}],
    ]

    def test_bonsai_writes_what_the_changed_template_writes(self):
        for messages in self.CONVERSATIONS:
            self.assertEqual(prompt.conversation(messages), self.write(self.kept, messages))

    def test_the_unchanged_template_drops_the_think_block_from_past_replies(self):
        messages = self.CONVERSATIONS[2]
        with_blocks, without = self.write(self.kept, messages), self.write(self.own, messages)
        # the two past replies lose their block; the block that opens the next reply stays
        self.assertEqual(with_blocks.count("<|im_start|>assistant\n<think>\n\n</think>\n\n"), 3)
        self.assertEqual(with_blocks.replace("<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_start|>assistant\n", 2),
                         without)
        for one_message in self.CONVERSATIONS[:2]:                   # no past reply: the two are the same
            self.assertEqual(self.write(self.kept, one_message), self.write(self.own, one_message))

    def test_a_reply_with_white_space_at_its_edges_stays_as_it_was_generated(self):
        # The one place the two writers differ, on purpose: the template trims a past reply, bonsai keeps it,
        # because the model server already holds the reply as it was written (a reply cut off at the token
        # limit can end in a newline). The training data has no such reply; the trainer stops if it meets one.
        def conversation(reply):
            return [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": reply},
                    {"role": "user", "content": "Turn 2/12:"}]
        cut_off = "rows = []\nfor line in context.splitlines():\n"
        mine, theirs = prompt.conversation(conversation(cut_off)), self.write(self.kept, conversation(cut_off))
        self.assertNotEqual(mine, theirs)
        self.assertIn(cut_off + "<|im_end|>", mine)
        self.assertEqual(prompt.conversation(conversation(cut_off.strip())), theirs)
        self.assertTrue(mine.startswith(prompt.conversation(conversation(cut_off)[:1]) + cut_off))

    def test_the_text_the_evaluation_servers_are_checked_against(self):
        app = load_modal_app()
        self.assertEqual(app.expected_probe_text("keep-think"), self.write(self.kept, app.LAYOUT_PROBE))
        self.assertEqual(app.expected_probe_text("template"), self.write(self.own, app.LAYOUT_PROBE))
        self.assertNotEqual(app.expected_probe_text("keep-think"), app.expected_probe_text("template"))


class HandOverExamples(unittest.TestCase):
    def row(self, chain=1, depth=0, trunc=0, turns=3):
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "question"}]
        for t in range(1, turns + 1):
            messages += [{"role": "user", "content": f"Turn {t}/24:"}, {"role": "assistant", "content": f"reply {t}"}]
        return {"messages": messages, "pool_ids": [chain], "depth": depth, "n": 3, "trunc": trunc}

    def test_a_row_is_one_sample_with_the_loss_on_its_last_reply(self):
        s = sftdata.handover_sample(self.row(chain=7, depth=2, trunc=1))
        self.assertEqual((s["target"], s["turn"], s["kind"], s["uid"]), ("reply 3", 3, "handover/unlock", "[7]#d2"))
        self.assertEqual(s["history"][-1], {"role": "user", "content": "Turn 3/24:"})
        self.assertEqual(len(s["history"]), 2 + 2 * 3 - 1)
        self.assertEqual([sftdata.handover_sample(self.row(trunc=t))["kind"] for t in (0, 1, 2)],
                         ["handover/submit", "handover/unlock", "handover/handoff"])

    def test_rows_that_do_not_end_in_a_reply_to_a_user_message_are_left_out(self):
        odd = self.row()
        odd["messages"].append({"role": "assistant", "content": "a second reply in a row"})
        self.assertIsNone(sftdata.handover_sample(odd))
        cut = self.row()
        cut["messages"].pop()
        self.assertIsNone(sftdata.handover_sample(cut))

    def test_whole_chains_are_held_out_and_the_rest_taken_up_to_a_number(self):
        rows = [self.row(chain=c, depth=d, trunc=t) for c in range(20) for d in range(2) for t in range(3)]   # 6 per chain
        train, held = sftdata.split_handover(rows, 30, holdout_chains=4, seed=0)
        chains = lambda rs: {sftdata.handover_chain(r) for r in rs}  # noqa: E731
        self.assertEqual((len(train), len(held), len(chains(held)), len(chains(train))), (30, 24, 4, 5))
        self.assertFalse(chains(train) & chains(held))
        again, _ = sftdata.split_handover(list(reversed(rows)), 30, holdout_chains=4, seed=0)
        self.assertEqual(chains(again), chains(train))                            # the same chains whatever the order
        self.assertEqual(len(sftdata.split_handover(rows, -1, 4)[0]), 96)        # all that is not held out
        self.assertEqual(sftdata.split_handover(rows, 0, 4)[0], [])
        self.assertEqual(len(sftdata.split_handover(rows, 1000, 4)[0]), 96)

    def test_spreading_samples_over_the_passes(self):
        self.assertEqual(sftdata.spread(list(range(10)), 3), [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.assertEqual(sftdata.spread([], 3), [[], [], []])
        self.assertEqual(sftdata.spread([1, 2], 1), [[1, 2]])


class ModalHelpers(unittest.TestCase):
    """The plain functions of train/modal_app.py that decide settings. They run here; nothing runs on Modal."""

    @classmethod
    def setUpClass(cls):
        cls.app = load_modal_app()

    def test_which_layout_a_server_gets(self):
        kept = sftdata.keep_think_template(MINI_TEMPLATE)
        with tempfile.TemporaryDirectory() as d:
            f = self.app.layout_for_server
            self.assertEqual(f("auto", MINI_TEMPLATE, {}, d), ("template", None))            # as the files are
            self.assertEqual(f("auto", kept, {}, d), ("keep-think", None))                   # a merged copy of a new adapter
            self.assertEqual(f("template", MINI_TEMPLATE, {"history": "template"}, d), ("template", None))
            layout, path = f("auto", MINI_TEMPLATE, {"history": "keep-think"}, d)            # an adapter file with a note
            self.assertEqual((layout, os.path.basename(path)), ("keep-think", "chat_template.keep-think.jinja"))
            with open(path) as fh:
                self.assertEqual(fh.read(), kept)
            layout, path = f("keep-think", MINI_TEMPLATE, {}, d)                             # an older adapter, on purpose
            self.assertEqual(layout, "keep-think")
            layout, path = f("template", kept, {"history": "keep-think"}, d)                 # and the other way round
            with open(path) as fh:
                self.assertEqual((layout, fh.read()), ("template", MINI_TEMPLATE))
            with self.assertRaises(ValueError):
                f("sideways", MINI_TEMPLATE, {}, d)

    def test_a_run_name_keeps_one_group_of_settings(self):
        with tempfile.TemporaryDirectory() as d:
            check = self.app.same_settings_as_before
            check(d, {"history": "keep-think", "feedback": True})                        # a new name: anything goes
            others = ({"history": "keep-think", "feedback": False}, {"history": "template", "feedback": True})
            with open(os.path.join(d, "run_info.jsonl"), "w") as f:
                f.write(json.dumps({"model": "m", "total_s": 5}) + "\n")                  # a run from before the options
            check(d, {"history": "template", "feedback": False})                         # which is what such a run used
            for other in others:
                with self.assertRaises(ValueError):
                    check(d, other)
            with open(os.path.join(d, "run_info.jsonl"), "a") as f:
                f.write(json.dumps({"model": "m", "history": "template", "feedback": False}) + "\n")
            check(d, {"history": "template", "feedback": False})
            for other in others:
                with self.assertRaises(ValueError) as caught:
                    check(d, other)
                self.assertIn("Give this run another name", str(caught.exception))

    def test_a_merged_copy_gets_the_template_its_weights_were_trained_with(self):
        note = {"history": "keep-think", "run": "sft-b"}
        for where in ("own file", "settings", "both"):
            with tempfile.TemporaryDirectory() as d:
                settings = {"model_max_length": 5}
                if where != "own file":
                    settings["chat_template"] = MINI_TEMPLATE
                with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
                    json.dump(settings, f)
                if where != "settings":
                    with open(os.path.join(d, "chat_template.jinja"), "w") as f:
                        f.write(MINI_TEMPLATE)
                self.app.set_template_layout(d, "keep-think", note)
                self.assertEqual(sftdata.layout_of(sftdata.read_chat_template(d)), "keep-think", where)
                self.assertEqual(self.app.read_note(os.path.join(d, "bonsai_note.json")), note)
                with open(os.path.join(d, "tokenizer_config.json")) as f:
                    saved = json.load(f)
                self.assertEqual(saved["model_max_length"], 5)
                if where != "own file":
                    self.assertEqual(sftdata.layout_of(saved["chat_template"]), "keep-think")
                self.app.set_template_layout(d, "template", {"history": "template"})   # and back
                self.assertEqual(sftdata.read_chat_template(d), MINI_TEMPLATE)

    def test_a_run_that_evaluated_nothing_and_a_broken_line_do_not_bind_a_run_name(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "run_info.jsonl"), "w") as f:
                f.write(json.dumps({"history": "keep-think", "feedback": True, "no_items_run": True}) + "\n")
                f.write('{"history": "keep-think", "feedb')                              # killed while writing
            self.app.same_settings_as_before(d, {"history": "template", "feedback": False})

    def test_a_chain_run_keeps_its_items_and_the_request_is_checked_before_a_gpu_starts(self):
        settings = self.app.chain_settings("1,2,3,4,5,6", 3, 0, 6000, False)
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "run_info.jsonl"), "w") as f:
                f.write(json.dumps({"history": "template", "feedback": False, **settings}) + "\n")
            self.app.same_settings_as_before(d, {"history": "template", "feedback": False, **settings})
            for other in (self.app.chain_settings("1,2,3,4,5,7", 3, 0, 6000, False),      # other items
                          self.app.chain_settings("1,2,3,4,5,6", 2, 0, 6000, False),      # another length
                          self.app.chain_settings("1,2,3,4,5,6", 3, 1, 6000, False),      # another order
                          self.app.chain_settings("1,2,3,4,5,6", 3, 0, 6000, True)):
                with self.assertRaises(ValueError):
                    self.app.same_settings_as_before(d, {"history": "template", "feedback": False, **other})
        check = self.app.check_chain_request
        check("1,2,3,4,5,6", 3, "gplain,ghint", 90, 4)
        for bad in (("1,2", 3, "gplain", 90), ("1,2,3", 9, "gplain", 90), ("1,2,3", 0, "gplain", 90),
                    ("1,2,3", 3, "gplain,gsomething", 90), ("1,2,3", 3, "gplain,gplain", 90),
                    ("1,2,3", 3, "gplain,ghint,gflat", 90)):                              # 4.5 hours in a 4-hour job
            with self.assertRaises(ValueError, msg=str(bad)):
                check(*bad, 4)

    def test_the_time_limit_stops_the_command_and_everything_it_started(self):
        with tempfile.TemporaryDirectory() as d:
            marker = os.path.join(d, "the worker lived on")
            worker = f"import time; time.sleep(1.5); open({marker!r}, 'w').close()"
            parent = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {worker!r}]); time.sleep(30)"
            started = time.monotonic()
            self.assertFalse(self.app.run_with_deadline([sys.executable, "-c", parent], 0.5))
            self.assertLess(time.monotonic() - started, 5)
            time.sleep(2.0)                                # the worker would have written its file by now
            self.assertFalse(os.path.exists(marker))
            self.assertTrue(self.app.run_with_deadline([sys.executable, "-c", "pass"], 30))

    def test_notes(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.app.read_note(os.path.join(d, "missing.json")), {})
            for text, want in (('{"history": "keep-think"}', {"history": "keep-think"}), ("[1]", {}), ("not json", {})):
                with open(os.path.join(d, "n.json"), "w") as f:
                    f.write(text)
                self.assertEqual(self.app.read_note(os.path.join(d, "n.json")), want)

    def test_cutting_items_into_chains(self):
        chains = self.app.make_chains(10, 3, seed=0)
        self.assertEqual((len(chains), sorted(len(c) for c in chains)), (3, [3, 3, 3]))
        self.assertEqual(len({p for c in chains for p in c}), 9)                 # no item twice; one left over
        self.assertEqual(chains, self.app.make_chains(10, 3, seed=0))
        self.assertNotEqual(chains, self.app.make_chains(10, 3, seed=1))
        self.assertEqual(self.app.make_chains(10, 3, seed=0, limit=2), chains[:2])
        self.assertEqual(self.app.make_chains(2, 3, seed=0), [])
        self.assertEqual(sorted(self.app.CHAIN_SETTINGS), ["gflat", "ghint", "gplain"])

    def test_the_probe_conversation_in_the_keep_think_layout_is_what_bonsai_writes(self):
        self.assertEqual(self.app.expected_probe_text("keep-think"), prompt.conversation(self.app.LAYOUT_PROBE))
        self.assertIn("<|im_start|>assistant\nA first reply.<|im_end|>", self.app.expected_probe_text("template"))


class StandInServer(BaseHTTPRequestHandler):
    """Answers the two requests an evaluation makes before its first item: the thinking-off check and the
    request to write a conversation as prompt text. `layout` is the one this server "writes"."""

    layout = "template"

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/v1/chat/completions":
            body = {"choices": [{"message": {"content": "43"}}]}
        else:
            body = {"prompt": load_modal_app().expected_probe_text(StandInServer.layout)}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class EvaluationFlow(unittest.TestCase):
    """train/modal_app.py::evaluate and run_chains from start to record, with stand-ins for the GPU machine:
    no model server, no harness. What is tested is the order of things and what gets written down."""

    def setUp(self):
        self.app = load_modal_app()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), StandInServer)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        for name, value in (("RESULTS_DIR", self.dir.name), ("PORT", self.httpd.server_address[1])):
            self.addCleanup(setattr, self.app, name, getattr(self.app, name))
            setattr(self.app, name, value)
        StandInServer.layout = "template"
        self.started, self.commands = [], []

    @contextmanager
    def commands_answered_by(self, answer):
        """Stand in for the programs an evaluation runs (nvidia-smi, the harness's scripts)."""
        real = subprocess.run

        def run(cmd, **kw):
            self.commands.append((list(cmd), kw))
            return subprocess.CompletedProcess(cmd, 0, stdout=answer(list(cmd), kw) or "", stderr="")
        subprocess.run = run
        try:
            with redirect_stdout(io.StringIO()):
                yield
        finally:
            subprocess.run = real

    def serving(self):
        class Process:
            def terminate(self):
                pass

        def start(log_path, template_file):
            self.started.append(template_file)
            return Process()
        return self.app.Serving(own_template=lambda: MINI_TEMPLATE, start=start, llama=True, facts={"server": "stand-in"})

    def records(self, run):
        with open(os.path.join(self.dir.name, run, "run_info.jsonl")) as f:
            return [json.loads(line) for line in f]

    def test_a_run_is_recorded_with_its_settings_and_a_second_run_must_match_them(self):
        work = lambda served, out_dir: {"all": {"reward": 1.0}, "served": served}  # noqa: E731
        with self.commands_answered_by(lambda cmd, kw: "Stand-in GPU"):
            summary = self.app.evaluate("Some-Model", run="r1", per_kind=0, indices="", concurrency=2, max_len=100,
                                        serving=self.serving(), work=work, settings={"chain_seed": 0})
        self.assertEqual((summary["served"], self.started), ("some-model", [None]))       # the model's own template
        record = self.records("r1")[0]
        self.assertEqual((record["history"], record["feedback"], record["layout_check"], record["chain_seed"],
                          record["server"], record["gpu"]), ("template", False, "confirmed", 0, "stand-in", "Stand-in GPU"))
        self.assertNotIn("no_items_run", record)
        for change in ({"feedback": True}, {"history": "keep-think"}, {"settings": {"chain_seed": 1}}):
            with self.commands_answered_by(lambda cmd, kw: ""), self.assertRaises(ValueError):
                self.app.evaluate("Some-Model", run="r1", per_kind=0, indices="", concurrency=2, max_len=100,
                                  serving=self.serving(), work=work, **{"settings": {"chain_seed": 0}, **change})
        self.assertEqual((len(self.records("r1")), len(self.started)), (1, 1))            # refused before anything started

    def test_a_server_that_writes_the_other_layout_stops_the_run_and_leaves_the_name_free(self):
        ran = []
        work = lambda served, out_dir: ran.append(served) or {}  # noqa: E731
        with self.commands_answered_by(lambda cmd, kw: ""), self.assertRaises(RuntimeError) as caught:
            self.app.evaluate("m", run="r2", per_kind=0, indices="", concurrency=1, max_len=100, serving=self.serving(),
                              work=work, history="keep-think")          # asked for, but the stand-in writes "template"
        self.assertIn("the server writes them the 'template' way. Nothing was evaluated.", str(caught.exception))
        self.assertEqual(ran, [])
        self.assertTrue(self.started[0].endswith("chat_template.keep-think.jinja"))       # it was started with the file
        self.assertEqual([(r["history"], r.get("no_items_run")) for r in self.records("r2")], [("keep-think", True)])
        StandInServer.layout = "keep-think"                                               # put right: the same name works
        with self.commands_answered_by(lambda cmd, kw: ""):
            self.app.evaluate("m", run="r2", per_kind=0, indices="", concurrency=1, max_len=100, serving=self.serving(),
                              work=work, history="keep-think")
        self.assertEqual((ran, self.records("r2")[1]["layout_check"]), (["m"], "confirmed"))
        with self.commands_answered_by(lambda cmd, kw: ""):                               # the failed try binds nothing,
            with self.assertRaises(ValueError):                                           # the run that evaluated does
                self.app.evaluate("m", run="r2", per_kind=0, indices="", concurrency=1, max_len=100,
                                  serving=self.serving(), work=work, history="template")

    def test_chains_are_built_handed_to_the_papers_runner_and_summed_up(self):
        out_dir = os.path.join(self.dir.name, "chains-x")
        os.makedirs(out_dir)
        runner_calls = []

        def answer(cmd, kw):
            if "-c" in cmd:                                    # the look-up of the data set's ids for the items
                with open(cmd[-1], "w") as f:
                    json.dump([{"env": "loogle", "key": f"id{i}"} for i in cmd[-2].split(",")], f)
            elif cmd[1].endswith("stats.py"):
                return f"{cmd[2]} " + json.dumps({"chains": 2, "full_solve_pct": 50.0})

        def runner(cmd, seconds, cwd=None, env=None):
            runner_calls.append((cmd, seconds, cwd, env))
            return len(runner_calls) != 2                      # the second condition runs into its time limit
        self.addCleanup(setattr, self.app, "run_with_deadline", self.app.run_with_deadline)
        self.app.run_with_deadline = runner
        with self.commands_answered_by(answer):
            summary = self.app.run_chains("served-name", out_dir, "11,12,13,14,15,16,17", 3, "gplain,gflat", 4, 6000,
                                          seed=0, minutes=30, limit=0, sub_thinking=True)
        self.assertEqual(summary, {"gplain": {"chains": 2, "full_solve_pct": 50.0},
                                   "gflat": {"chains": 2, "full_solve_pct": 50.0}})
        with open(os.path.join(out_dir, "chains.json")) as f:
            chains = json.load(f)
        self.assertEqual((len(chains["chains"]), sorted(len(c) for c in chains["items"])), (2, [3, 3]))
        self.assertTrue(set(i for c in chains["items"] for i in c) <= {11, 12, 13, 14, 15, 16, 17})
        with open(os.path.join(out_dir, "summary.json")) as f:
            self.assertEqual(json.load(f), summary)
        plain, flat = runner_calls
        self.assertTrue(plain[0][1].endswith("experiments/sec4.3_recursion_composition/run_gated.py"))
        for flag, value in (("--model", "served-name"), ("--conds", "gplain"), ("--header", "post"),
                            ("--max-iterations", "20"), ("--temperature", "0"), ("--max-tokens", "6000"),
                            ("--timeout", str(self.app.ITEM_SECONDS)), ("--workers", "4"),
                            ("--chains-file", os.path.join(out_dir, "chains.json")), ("--out", os.path.join(out_dir, "gplain"))):
            self.assertEqual(plain[0][plain[0].index(flag) + 1], value, flag)
        for flag in ("--save-traj", "--resume", "--sub-thinking"):
            self.assertIn(flag, plain[0])
        self.assertEqual((plain[1], plain[3]["GATED_POOL"], plain[3]["HF_HUB_OFFLINE"]),
                         (30 * 60, os.path.join(out_dir, "pool.json"), "1"))
        self.assertEqual(flat[0][flat[0].index("--max-iterations") + 1], "80")
        self.assertEqual(flat[0][flat[0].index("--timeout") + 1], str(3 * self.app.ITEM_SECONDS))   # one run, three tasks
        self.assertNotIn("--header", flat[0])
        # every flag handed over is one the paper's runner defines
        path = os.path.join(ROOT, "harness-cg", "experiments", "sec4.3_recursion_composition", "run_gated.py")
        if os.path.exists(path):
            with open(path) as f:
                defined = f.read()
            for flag in (a for a in plain[0] + flat[0] if a.startswith("--")):
                self.assertIn(f'"{flag}"', defined, flag)


class Cohort(unittest.TestCase):
    def setUp(self):
        self.rows = ([{"idx": i, "kind": "fin-trend", "pool": "eval"} for i in range(36)]
                     + [{"idx": 100 + i, "kind": "code-vc", "pool": "eval"} for i in range(3)]
                     + [{"idx": 200 + i, "kind": "game-site", "pool": "eval"} for i in range(2)])

    def test_each_kind_contributes_in_proportion_with_at_least_one(self):
        subset = cohort.proportional_subset(0.25, self.rows)
        counts = {}
        for r in subset:
            counts[r["kind"]] = counts.get(r["kind"], 0) + 1
        self.assertEqual(counts, {"fin-trend": 9, "code-vc": 1, "game-site": 1})

    def test_larger_fraction_extends_smaller_one(self):
        small = {r["idx"] for r in cohort.proportional_subset(0.25, self.rows)}
        large = {r["idx"] for r in cohort.proportional_subset(0.5, self.rows)}
        self.assertTrue(small <= large)
        self.assertEqual(len(cohort.proportional_subset(1.0, self.rows)), len(self.rows))

    def test_sorted_by_item_number(self):
        ids = [r["idx"] for r in cohort.proportional_subset(0.5, self.rows)]
        self.assertEqual(ids, sorted(ids))


class Report(unittest.TestCase):
    def write_run(self, folder, name, rewards):
        path = os.path.join(folder, name)
        os.makedirs(path)
        with open(os.path.join(path, "rows.jsonl"), "w") as f:
            for idx, reward in rewards.items():
                f.write(json.dumps({
                    "idx": idx, "kind": "fin-trend" if idx < 10 else "code-cg-pair", "reward": reward,
                    "final": "x" if reward else "", "iterations": 4, "sub_calls": 2, "seconds": 10.0, "error": None,
                    "call_meter": [{"root": True, "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
                                   {"root": False, "usage": {"prompt_tokens": 1000, "completion_tokens": 5}},
                                   {"root": False, "usage": None}]}) + "\n")
        return path

    def test_summary_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            rows = report.load(self.write_run(d, "a", {1: 1.0, 2: 0.0, 11: 0.5, 12: 0.0}))
            s = report.summarize(rows)
            self.assertEqual(s["items"], 4)
            self.assertAlmostEqual(s["score"], 0.375)
            self.assertAlmostEqual(s["answered"], 0.5)
            self.assertEqual(s["root_out_tokens_per_item"], 20)
            self.assertEqual(s["sub_in_tokens_per_item"], 1000)
            self.assertEqual(s["largest_single_prompt_tokens"], 1000)
            groups = report.by_group(rows, report.family)
            self.assertEqual(groups["finance"], (2, 0.5))
            self.assertEqual(groups["code"], (2, 0.25))

    def test_paired_comparison_uses_shared_items_only(self):
        with tempfile.TemporaryDirectory() as d:
            a = report.load(self.write_run(d, "a", {1: 0.0, 2: 0.0, 3: 1.0, 11: 0.0}))
            b = report.load(self.write_run(d, "b", {1: 1.0, 2: 1.0, 3: 1.0, 12: 1.0}))
            out = io.StringIO()
            with redirect_stdout(out):
                report.compare("a", a, "b", b)
            text = out.getvalue()
            self.assertIn("on the 3 items both ran: a 33.3 -> b 100.0", text)
            self.assertIn("b better on 2, worse on 0, same on 1", text)
            self.assertIn("p = 0.500", text)

    def test_interval_shrinks_with_more_items(self):
        self.assertGreater(report.interval(0.5, 50), report.interval(0.5, 200))

    def test_items_every_run_solved(self):
        with tempfile.TemporaryDirectory() as d:
            a = report.load(self.write_run(d, "a", {1: 1.0, 2: 1.0, 3: 0.5, 4: 1.0}))
            b = report.load(self.write_run(d, "b", {1: 1.0, 2: 0.0, 5: 1.0}))
            self.assertEqual(report.solved([a]), [1, 2, 4])
            self.assertEqual(report.solved([a, b]), [1, 4, 5])        # 2 failed in b; 4 and 5 ran in one of them only
            out, count = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(count):
                code = report.main(["--solved", os.path.join(d, "a"), os.path.join(d, "b")])
            self.assertEqual((code, out.getvalue(), count.getvalue()), (0, "1,4,5\n", "3 items\n"))


if __name__ == "__main__":
    unittest.main()
