"""measure/speed.py: the rule that says when a part counts as faster or slower, the settings it takes,
and a whole comparison with the stand-in for the model. No model is needed.

Run from the project folder:  python3 -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "measure"))

import speed  # noqa: E402


class TheRule(unittest.TestCase):
    def test_a_difference_inside_what_the_machine_varies_by_is_not_one(self):
        # rustico's own example: 28.5 and 26.3 tokens a second for the same setting, 27.4 for the other
        got = speed.verdict("write_tps", [28.5, 26.3], [27.4])
        self.assertAlmostEqual(got["noise"], 2.2 / 27.4, places=3)
        self.assertEqual((got["verdict"], got["better"]), ("no difference that can be told", None))

    def test_a_steady_machine_still_needs_five_percent(self):
        self.assertIsNone(speed.verdict("write_tps", [27.0, 27.0], [28.0])["better"])            # +3.7%
        self.assertEqual(speed.verdict("write_tps", [27.0, 27.0], [29.0])["verdict"], "faster")   # +7.4%

    def test_past_both_it_is_faster_or_slower_by_which_way_is_better(self):
        self.assertEqual(speed.verdict("write_tps", [21.4, 21.6], [27.0])["verdict"], "faster")   # more tokens a second
        self.assertEqual(speed.verdict("write_tps", [27.0, 27.2], [21.5])["verdict"], "slower")
        self.assertEqual(speed.verdict("back_s", [12.0, 12.4], [2.1])["verdict"], "faster")       # fewer seconds
        self.assertEqual(speed.verdict("back_s", [2.0, 2.1], [12.0])["verdict"], "slower")
        self.assertTrue(speed.verdict("back_s", [12.0, 12.4], [2.1])["better"])

    def test_a_noisy_machine_raises_the_bar(self):
        # A itself moved by a fifth: 15% more is not told apart from it
        self.assertIsNone(speed.verdict("read_tps", [200.0, 245.0], [256.0])["better"])
        self.assertEqual(speed.verdict("read_tps", [200.0, 245.0], [300.0])["verdict"], "faster")

    def test_a_difference_nobody_waits_for_is_not_one_whatever_its_share(self):
        got = speed.verdict("turn_first_token_s", [0.020, 0.021], [0.030])                         # half as much again, and 10 ms
        self.assertGreater(got["change"], 0.4)
        self.assertIsNone(got["better"])

    def test_tokens_are_counted_not_weighed(self):
        self.assertEqual(speed.verdict("turn_read_tokens", [37, 37], [37])["verdict"], "the same")
        fewer = speed.verdict("back_read_tokens", [2594, 2594], [37])
        self.assertEqual((fewer["verdict"], fewer["better"]), ("fewer", True))
        self.assertEqual(speed.verdict("turn_read_tokens", [37, 37], [240])["verdict"], "more")

    def test_energy_and_size_are_more_or_less_not_faster_or_slower(self):
        self.assertEqual(speed.verdict("reply_energy_j", [700.0, 710.0], [900.0])["verdict"], "more")
        self.assertEqual(speed.verdict("reply_energy_j", [700.0, 710.0], [500.0])["verdict"], "less")
        self.assertFalse(speed.verdict("reply_energy_j", [700.0, 710.0], [900.0])["better"])

    def test_one_pass_of_a_gives_no_verdict(self):
        self.assertEqual(speed.verdict("write_tps", [27.0], [40.0])["verdict"], "A was measured once: no verdict")

    def test_more_rounds_take_the_whole_spread_of_a(self):
        got = speed.verdict("write_tps", [26.0, 27.0, 28.0], [29.0, 29.4])
        self.assertAlmostEqual(got["noise"], 2.0 / 27.0, places=3)
        self.assertEqual(got["verdict"], "faster")                                                 # +8.1% against 7.4%

    def test_a_part_that_only_one_side_has_is_shown_without_a_verdict(self):
        a = {"parts": {"write_tps": 27.0}}
        b = {"parts": {"write_tps": 27.1, "keep_s": 0.4}}
        got = speed.compare([("A", a), ("B", b), ("A", a)])
        self.assertEqual(got["keep_s"]["verdict"], "only in B")
        self.assertIn("write_tps", got)


class TheSettings(unittest.TestCase):
    def test_they_are_read_as_the_config_file_would(self):
        got = speed.settings_of(["server.drafting=none", "budget.reply_max=300", 'chat.keep_reading="on"',
                                 "chat.show_stats=false", 'server.extra_args=["-ctk", "q8_0"]'])
        self.assertEqual(got, {"server": {"drafting": "none", "extra_args": ["-ctk", "q8_0"]},
                               "budget": {"reply_max": 300}, "chat": {"keep_reading": "on", "show_stats": False}})

    def test_one_that_names_no_section_is_refused(self):
        with self.assertRaises(SystemExit):
            speed.settings_of(["drafting=none"])


class TheText(unittest.TestCase):
    def test_it_is_the_same_every_time(self):
        self.assertEqual(speed.long_text(), speed.long_text())
        self.assertGreater(len(speed.long_text()), 8000)
        self.assertLess(len(speed.long_text(20)), len(speed.long_text(40)))


class WithTheStandin(unittest.TestCase):
    """Whole passes, each in a process of its own as in a real comparison. The stand-in reads and writes at
    speeds of its own, forgets what it held when it is unloaded, and writes at half speed without drafting."""

    def run_it(self, *args):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "speed.json"
            with contextlib.redirect_stdout(out):
                code = speed.main(["--standin", "--out", str(saved), "--sentences", "30", *args])
            return code, out.getvalue(), json.loads(saved.read_text())

    def test_one_pass_times_every_part(self):
        code, said, saved = self.run_it()
        self.assertEqual(code, 0)
        parts = saved["passes"][0]["parts"]
        for name in ("load_s", "read_tps", "write_tps", "turn_first_token_s", "turn_read_tokens", "back_s", "back_read_tokens"):
            self.assertIn(name, parts)
        self.assertNotIn("keep_s", parts)                                     # readings are not kept unless the owner said so
        self.assertLess(parts["turn_read_tokens"], 60)                        # an ordinary turn reads what is new
        self.assertGreater(parts["back_read_tokens"], 1000)                   # and after an unload, all of it again
        self.assertIsNone(saved["compared"])
        self.assertIn("Reading a long first message", said)
        self.assertEqual(os.environ.get("BONSAI_HOME"), ORIGINAL_HOME)        # the pass left the data folder as it found it

    def test_a_change_that_helps_one_part_is_found_there_and_nowhere_else(self):
        code, said, saved = self.run_it("--b", "chat.keep_reading=on")
        self.assertEqual(code, 0)
        self.assertEqual([p["which"] for p in saved["passes"]], ["A", "B", "A"])
        told = {name: c["verdict"] for name, c in saved["compared"].items()}
        self.assertEqual(told["back_s"], "faster")
        self.assertEqual(told["back_read_tokens"], "fewer")
        self.assertEqual(told["read_tps"], "no difference that can be told")
        self.assertEqual(told["write_tps"], "no difference that can be told")
        self.assertEqual(told["turn_read_tokens"], "the same")
        self.assertEqual(told["keep_s"], "only in B")
        self.assertIn("What can be told of B:", said)
        self.assertEqual(saved["passes"][1]["about"]["settings"], ["chat.keep_reading=on"])
        # every pass read the very same prompt: the clock stands still inside a pass, since the chat writes the time
        # into each message and a prompt that differs by a minute gets another reply from a real model
        self.assertEqual(len({p["about"]["prefix_sha256"] for p in saved["passes"]}), 1)

    def test_a_change_that_hurts_is_called_slower(self):
        code, said, saved = self.run_it("--b", "server.drafting=none")
        self.assertEqual(saved["compared"]["write_tps"]["verdict"], "slower")
        self.assertEqual(saved["compared"]["back_s"]["verdict"], "no difference that can be told")

    def test_a_setting_for_every_pass_and_two_rounds(self):
        code, said, saved = self.run_it("--a", "server.drafting=none", "--b", "server.drafting=draft-mtp", "--rounds", "2")
        self.assertEqual([p["which"] for p in saved["passes"]], ["A", "B", "A", "B", "A"])
        self.assertEqual(saved["passes"][1]["about"]["settings"], ["server.drafting=none", "server.drafting=draft-mtp"])
        self.assertEqual(saved["compared"]["write_tps"]["verdict"], "faster")
        self.assertEqual(len(saved["compared"]["write_tps"]["a"]), 3)

    def test_a_tree_without_the_measurement_cannot_be_compared(self):
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(SystemExit):
            with contextlib.redirect_stdout(io.StringIO()):
                speed.main(["--standin", "--no-save", "--sentences", "30", "--b-tree", empty])


ORIGINAL_HOME = os.environ.get("BONSAI_HOME")


if __name__ == "__main__":
    unittest.main()
