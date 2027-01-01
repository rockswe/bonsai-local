"""Tests for the box (where model-written code runs) and the loop that drives it.

Most tests run the worker as a plain local process, to test the protocol and the session's rules
without Docker; the code they send is the snippets in this file. The tests at the end need Docker
and are skipped when it is not running.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paper_texts  # noqa: E402

from bonsai import rlm  # noqa: E402
from bonsai.box import lockdown, seccomp_build, selftest  # noqa: E402
from bonsai.box.box import Box, BoxError, ExecResult, checked_changes, plain_path  # noqa: E402


class LocalBox(Box):
    """The same worker and protocol, as a local process instead of a container."""

    def __init__(self, on_llm=None, **kw):
        super().__init__(on_llm, check_first=False, **kw)
        self._scratch = tempfile.mkdtemp(prefix="bonsai-box-test-")

    def start(self):
        settings = {"exec_timeout_s": self.exec_timeout_s, "scratch": self._scratch, "memory_mb": 0}
        os.environ["BONSAI_BOX"] = json.dumps(settings)
        try:
            return self._start_local()
        finally:
            del os.environ["BONSAI_BOX"]

    def _start_local(self):
        ready, lockdown.ready = lockdown.ready, lambda: (True, "")      # no Docker needed here
        try:
            return super().start()
        finally:
            lockdown.ready = ready

    def _command(self):
        with open(os.path.join(ROOT, "bonsai", "box", "worker.py")) as f:
            python = lockdown.python_command(f.read(), "/tmp/rlm_worker_abcd1234.py")
        return [sys.executable] + python[2:]

    def _remove(self, proc):
        if proc.poll() is None:
            proc.kill()


class WorkerSession(unittest.TestCase):
    def setUp(self):
        self.asked = []
        self.box = LocalBox(self.answer)
        self.box.start()
        self.box.load_context("line one\nline two\n")
        self.addCleanup(self.box.close)

    def answer(self, prompts, batched):
        self.asked.append((prompts, batched))
        return {"responses": [p.upper() for p in prompts]} if batched else {"response": "re: " + prompts[0]}

    def test_names_in_scope_and_the_variable_list(self):
        r = self.box.execute("print(len(context), context == context_0, answer)\nx = 3\nimport json")
        self.assertEqual(r.stdout, "18 True {'content': '', 'ready': False}\n")
        self.assertEqual(r.stderr, "")
        # plain values only, in the order they were made; modules and functions are not listed
        self.assertEqual(r.locals_keys, ["answer", "context_0", "context", "x"])
        self.assertIsNone(r.final_answer)

    def test_values_persist_between_blocks_except_underscore_names(self):
        self.box.execute("kept = [1, 2]\n_scratch = 5")
        r = self.box.execute("print(kept, '_scratch' in dir())")
        self.assertEqual(r.stdout, "[1, 2] False\n")

    def test_an_error_is_reported_the_way_the_harness_reports_it(self):
        r = self.box.execute("print('before')\nprint(nope)")
        self.assertEqual(r.stdout, "before\n")
        self.assertRegex(r.stderr, re.compile(
            r"\A\nNameError: name 'nope' is not defined\n"
            r"Traceback \(most recent call last\):\n"
            r'  File "/tmp/rlm_worker_abcd1234\.py", line \d+, in execute\n'
            r'  File "/tmp/rlm_worker_abcd1234\.py", line \d+, in _exec_with_timeout\n'
            r'  File "<string>", line 2, in <module>\n'
            r"NameError: name 'nope' is not defined\n\Z"))

    def test_nothing_from_a_failed_block_is_kept(self):
        r = self.box.execute("half = 1\nraise ValueError('stop')")
        self.assertIn("ValueError: stop", r.stderr)
        self.assertNotIn("half", r.locals_keys)
        self.assertEqual(self.box.execute("print('half' in dir())").stdout, "False\n")

    def test_the_answer_is_taken_when_ready_is_set(self):
        r = self.box.execute("answer['content'] = 'B'\nanswer['ready'] = True\nanswer['content'] = 'changed later'")
        self.assertEqual(r.final_answer, "B")
        self.assertIsNone(self.box.execute("print(1)").final_answer)      # reported once, by the block that set it

    def test_ready_before_content_submits_an_empty_answer(self):
        self.assertEqual(self.box.execute("answer['ready'] = True\nanswer['content'] = 'late'").final_answer, "")

    def test_rebinding_answer_to_a_plain_dict_still_counts(self):
        self.assertEqual(self.box.execute("answer = {'content': 42, 'ready': True}").final_answer, "42")
        self.assertEqual(self.box.execute("answer['content'] = 'again'\nanswer['ready'] = True").final_answer, "again")

    def test_tools_and_context_are_put_back_after_a_block_overwrites_them(self):
        self.box.execute("llm_query = None\ncontext = 'gone'\nSHOW_VARS = 1")
        r = self.box.execute("print(llm_query('hi'), len(context), SHOW_VARS())")
        self.assertEqual(r.stdout, "re: hi 18 Available variables: {'context_0': 'str', 'context': 'str'}\n")

    def test_the_limited_builtins(self):
        r = self.box.execute("import collections\nprint(sorted(collections.Counter('aab').items()))\n"
                             "with open('note.txt', 'w') as f:\n    f.write('x')\nprint(open('note.txt').read())")
        self.assertEqual(r.stdout, "[('a', 2), ('b', 1)]\nx\n")
        self.assertIn("TypeError: 'NoneType' object is not callable", self.box.execute("eval('1')").stderr)
        self.assertIn("NameError: __build_class__ not found", self.box.execute("class A:\n    pass").stderr)

    def test_sub_calls_travel_over_the_pipe(self):
        r = self.box.execute("print(llm_query('one'))\nprint(llm_query_batched(['a', 'b']))\n"
                             "print(rlm_query('two', model='x'), llm_query_batched([]))")
        self.assertEqual(r.stdout, "re: one\n['A', 'B']\nre: two []\n")
        self.assertEqual(self.asked, [(["one"], False), (["a", "b"], True), (["two"], False)])

    def test_noise_written_straight_to_the_pipe_is_ignored(self):
        r = self.box.execute("import os\nos.write(1, b'not json\\n')\nos.write(1, b'[1, 2]\\n')\n"
                             "os.write(1, b'[' * 200000 + b'\\n')\nos.write(1, b'\\xff\\xfe\\n')\nprint('fine')")
        self.assertEqual((r.stdout, r.stderr), ("fine\n", ""))

    def test_a_long_document_arrives_intact(self):
        text = ("naïve — ≈ 東京 \U0001F600 \\ \" ' \t\r\n" * 60000)[:2_000_000]
        self.box.load_context(text)
        self.box.execute("pass")
        import hashlib
        r = self.box.execute("import hashlib\nprint(len(context_1), hashlib.sha256(context_1.encode()).hexdigest())")
        self.assertEqual(r.stdout, f"{len(text)} {hashlib.sha256(text.encode()).hexdigest()}\n")


class WorkerTools(unittest.TestCase):
    """Tools: names in the box that call a function in the app."""

    def setUp(self):
        self.called = []
        self.box = LocalBox(on_tool=self.tool)
        self.box.start()
        self.box.load_context("doc")
        self.box.set_tools(["unlock", "handoff"])
        self.addCleanup(self.box.close)

    def tool(self, name, args, kwargs):
        self.called.append((name, args, kwargs))
        if name == "unlock":
            return {"stage": 2, "of": 3, "question": "next?", "context": "sealed"} if args == ["B"] else "LOCKED: wrong answer, 1 attempt left"
        return [None, "below"]

    def test_a_tool_call_goes_to_the_app_and_its_answer_comes_back_as_plain_data(self):
        r = self.box.execute("first = unlock('A')\nresult = unlock('B')\ndown = handoff(result, note={'n': [1, 2.5, None, True]})\n"
                             "print(first, result['stage'], result['context'], down, type(down).__name__)")
        self.assertEqual((r.stdout, r.stderr), ("LOCKED: wrong answer, 1 attempt left 2 sealed [None, 'below'] list\n", ""))
        self.assertEqual(self.called, [("unlock", ["A"], {}), ("unlock", ["B"], {}),
                                       ("handoff", [{"stage": 2, "of": 3, "question": "next?", "context": "sealed"}],
                                        {"note": {"n": [1, 2.5, None, True]}})])
        # what a tool returned is an ordinary variable; the tools themselves are not listed
        self.assertEqual(r.locals_keys, ["answer", "context_0", "context", "first", "result", "down"])
        self.assertEqual(self.box.execute("print(SHOW_VARS())").stdout,
                         "Available variables: {'context_0': 'str', 'context': 'str', 'first': 'str', 'result': 'dict', "
                         "'down': 'list'}\n")

    def test_a_tool_stays_what_it_is_when_a_block_overwrites_its_name(self):
        self.box.execute("unlock = None\nhandoff = 'gone'")
        self.assertEqual(self.box.execute("print(unlock('A'), unlock.__name__)").stdout,
                         "LOCKED: wrong answer, 1 attempt left unlock\n")

    def test_a_failing_tool_is_an_error_in_the_block_and_the_session_goes_on(self):
        def broken(name, args, kwargs):
            raise ValueError("the gate is closed")
        self.box.on_tool = broken
        r = self.box.execute("print('before')\nunlock('A')\nprint('after')")
        self.assertEqual(r.stdout, "before\n")
        self.assertIn("RuntimeError: unlock() failed: ValueError: the gate is closed", r.stderr)
        self.box.on_tool = self.tool
        self.assertEqual(self.box.execute("print(unlock('B')['of'])").stdout, "3\n")

    def test_only_plain_data_crosses_in_either_direction(self):
        r = self.box.execute("unlock(print)")
        self.assertIn("TypeError: unlock() takes plain data only (text, numbers, lists, dicts)", r.stderr)
        self.assertEqual(self.called, [])                         # nothing was sent
        self.box.on_tool = lambda name, args, kwargs: {1, 2}
        r = self.box.execute("unlock('A')")
        self.assertIn("RuntimeError: unlock() failed: TypeError: Object of type set is not JSON serializable", r.stderr)

    def test_the_box_cannot_call_a_function_the_run_was_not_given(self):
        # code that writes its own request straight to the pipe gets a refusal, and nothing is run for it
        forged = ("import os, json\n"
                  "def ask(obj):\n"
                  "    os.write(1, (json.dumps(obj) + '\\n').encode())\n"
                  "    return json.loads(os.read(0, 65536))\n"
                  "print(ask({'id': 'q900', 'type': 'tool', 'name': 'delete_everything', 'args': [], 'kwargs': {}}))\n"
                  "print(ask({'id': 'q901', 'type': 'tool', 'name': '__class__', 'args': [], 'kwargs': {}}))\n"
                  "print(ask({'id': 'q902', 'type': 'tool', 'name': 'unlock', 'args': 'B', 'kwargs': {}}))\n"
                  "print(ask({'id': 'q903', 'type': 'tool', 'name': ['unlock'], 'args': [], 'kwargs': {}}))")
        r = self.box.execute(forged)
        self.assertEqual(r.stdout, "{'id': 'q900', 'error': 'no such tool'}\n{'id': 'q901', 'error': 'no such tool'}\n"
                                   "{'id': 'q902', 'error': 'malformed call'}\n{'id': 'q903', 'error': 'no such tool'}\n")
        self.assertEqual(self.called, [])

    def test_a_run_without_tools_answers_no_tool_call(self):
        box = LocalBox()
        box.start()
        self.addCleanup(box.close)
        r = box.execute("import os, json\nos.write(1, b'{\"id\": \"q1\", \"type\": \"tool\", \"name\": \"unlock\", "
                        "\"args\": [], \"kwargs\": {}}\\n')\nprint(json.loads(os.read(0, 65536)))\nprint('unlock' in dir())")
        self.assertEqual(r.stdout, "{'id': 'q1', 'error': 'no such tool'}\nFalse\n")

    def test_names_the_session_needs_cannot_be_tools(self):
        for name in ("answer", "llm_query", "context", "_hidden", "not a name", ""):
            with self.assertRaises(BoxError, msg=name) as caught:
                self.box.set_tools([name])
            self.assertIn("not a usable tool name", str(caught.exception))
        self.assertEqual(self.box.tools, ("unlock", "handoff"))   # the list the run had stays as it was
        self.assertEqual(self.box.execute("print(answer, unlock('B')['stage'])").stdout, "{'content': '', 'ready': False} 2\n")

    def test_waiting_for_a_tool_does_not_count_against_the_block(self):
        def slow(name, args, kwargs):
            time.sleep(1.0)
            return "DONE"
        box = LocalBox(on_tool=slow, exec_timeout_s=0.5)
        box.start()
        self.addCleanup(box.close)
        box.set_tools(["unlock"])
        r = box.execute("print(unlock('A'))")
        self.assertEqual((r.stdout, r.stderr), ("DONE\n", ""))


# A small project with one mistake in it, and a test that finds the mistake
PROJECT = {"calc.py": "def add(a, b):\n    return a - b\n\n\ndef double(a):\n    return add(a, a)\n",
           "test_calc.py": "import unittest\n\nfrom calc import add\n\n\nclass Adding(unittest.TestCase):\n"
                           "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
           "docs/notes.md": "# calc\n\nAdds numbers.\n"}
UNITTEST = [sys.executable, "-m", "unittest", "discover"]


class WorkerProject(unittest.TestCase):
    """A project in the box: files on disk, the functions for them, and what is reported back as changed."""

    def setUp(self):
        self.box = LocalBox()
        self.box.start()
        self.box.load_context("the same files, as one text")
        self.loaded = self.box.load_files(PROJECT, UNITTEST)
        self.addCleanup(self.box.close)

    def run_block(self, code):
        r = self.box.execute(code)
        self.assertEqual(r.stderr, "", r.stderr)
        return r.stdout

    def test_the_files_are_on_disk_in_the_scratch_folder_and_the_functions_name_them_as_open_does(self):
        self.assertEqual(self.loaded, {"count": 3, "test_command": UNITTEST})
        out = self.run_block("import os\nprint(list_files())\nprint(os.path.basename(os.getcwd()), os.getcwd().startswith("
                             + repr(os.path.realpath(self.box._scratch)) + "))\n"
                             "print(read_file('calc.py') == open('calc.py').read(), len(read_file('docs/notes.md')))")
        # in the order the files have in `context`: a folder's own files, then its folders
        self.assertEqual(out, "['calc.py', 'test_calc.py', 'docs/notes.md']\nproject True\nTrue 22\n")
        # the functions are not variables of the session, and the names of a plain session are as they were
        self.assertNotIn("read_file", self.run_block("print(SHOW_VARS())"))
        plain = LocalBox()
        plain.start()
        self.addCleanup(plain.close)
        self.assertIn("NameError", plain.execute("read_file('calc.py')").stderr)

    def test_one_place_is_changed_or_a_whole_file_written(self):
        out = self.run_block("print(replace_in_file('calc.py', 'return a - b', 'return a + b'))\n"
                             "print(read_file('calc.py').splitlines()[1])\n"
                             "print(write_file('docs/new/more.md', 'More.\\n'))\nprint(write_file('docs/notes.md', 'x'))\n"
                             "print(list_files())")
        self.assertEqual(out, "changed 1 place in calc.py\n    return a + b\ncreated docs/new/more.md (6 characters)\n"
                              "replaced the whole of docs/notes.md (1 characters)\n"
                              "['calc.py', 'test_calc.py', 'docs/notes.md', 'docs/new/more.md']\n")

    def test_a_change_that_does_not_fit_the_file_changes_nothing_and_says_why(self):
        r = self.box.execute("replace_in_file('calc.py', 'return a-b', 'return a + b')")
        self.assertIn("ValueError: `old` is not in calc.py. Copy it exactly from the file", r.stderr)
        r = self.box.execute("replace_in_file('calc.py', 'return', 'yield')")
        self.assertIn("`old` is in calc.py 2 times. Take more of the lines around the place", r.stderr)
        r = self.box.execute("replace_in_file('calc.py', '', 'x')")
        self.assertIn("old must not be empty", r.stderr)
        r = self.box.execute("write_file('calc.py', ['not', 'text'])")
        self.assertIn("TypeError: text must be a str", r.stderr)
        self.assertEqual(self.run_block("print(read_file('calc.py') == " + repr(PROJECT["calc.py"]) + ")"), "True\n")
        self.assertEqual(self.box.changes()["changed"], {})

    def test_the_functions_stay_inside_the_project(self):
        for code in ("read_file('../outside.txt')", "write_file('/tmp/bonsai-outside.txt', 'x')",
                     "replace_in_file('docs/../../x', 'a', 'b')", "write_file('.', 'x')", "read_file(7)"):
            r = self.box.execute(code)
            self.assertRegex(r.stderr, "outside the project|not a file in it|must be the name of a file", code)
        self.assertFalse(os.path.exists("/tmp/bonsai-outside.txt"))

    def test_the_tests_are_run_in_the_project_and_their_verdict_comes_first(self):
        before = self.run_block("print(run_tests())")
        self.assertTrue(before.startswith("exit code 1: NOT every test passed\n"), before)
        self.assertIn("AssertionError: -1 != 5", before)
        after = self.run_block("replace_in_file('calc.py', 'return a - b', 'return a + b')\nprint(run_tests())")
        self.assertTrue(after.startswith("exit code 0: every test passed\n"), after)
        self.assertIn("Ran 1 test", after)
        self.assertEqual(self.box.changes()["added"], {})             # running them leaves nothing behind that counts
        if sys.version_info >= (3, 12):                               # since then unittest's exit code says so too
            none = self.run_block("write_file('test_calc.py', 'import unittest\\n')\nprint(run_tests())")
            self.assertTrue(none.startswith("exit code 5: no tests were found\n"), none)

    def test_a_long_output_is_cut_to_its_end_and_a_command_that_is_not_there_is_said(self):
        self.box.load_files({"t.py": "print('x' * 9000)\nprint('the end')\n"}, [sys.executable, "t.py"])
        out = self.run_block("print(run_tests())")
        self.assertTrue(out.startswith("exit code 0: every test passed\n[the end of the output]\n"))
        self.assertTrue(out.endswith("xxx\nthe end\n\n"))
        self.assertLess(len(out), 4200)
        self.box.load_files({"t.py": ""}, ["no-such-test-runner"])
        self.assertIn("the tests could not be started", self.run_block("print(run_tests())"))

    def test_what_differs_afterwards_is_reported_as_changed_added_and_deleted(self):
        self.run_block("import os\nreplace_in_file('calc.py', 'a - b', 'a + b')\nwrite_file('extra.py', 'X = 1\\n')\n"
                       "os.remove('docs/notes.md')\n"
                       "os.makedirs('__pycache__')\nopen('__pycache__/calc.cpython-312.pyc', 'wb').write(b'\\x00')\n"
                       "open('.hidden', 'w').write('no')\nopen('data.bin', 'wb').write(bytes(range(256)))\n"
                       "open('big.txt', 'w').write('x' * 1_000_001)\nos.symlink('calc.py', 'link.py')")
        got = self.box.changes()
        self.assertEqual(got["changed"], {"calc.py": PROJECT["calc.py"].replace("a - b", "a + b")})
        self.assertEqual(got["added"], {"extra.py": "X = 1\n"})
        self.assertEqual(got["deleted"], ["docs/notes.md"])
        self.assertEqual(sorted(got["skipped"]), [["big.txt", "larger than 1 MB"], ["data.bin", "not readable as text"],
                                                  ["link.py", "not a plain file"]])
        self.assertEqual(got["refused"], [])
        # a file put back as it was is no change
        self.run_block("write_file('calc.py', " + repr(PROJECT["calc.py"]) + ")")
        self.assertEqual(self.box.changes()["changed"], {})

    def test_a_block_cannot_take_the_functions_away(self):
        self.run_block("read_file = None\nrun_tests = 'gone'")
        self.assertEqual(self.run_block("print(read_file('docs/notes.md').splitlines()[0], callable(run_tests))"),
                         "# calc True\n")

    def test_only_plain_files_go_into_the_box(self):
        for bad in ({"../up.py": "x"}, {"/abs.py": "x"}, {"a//b.py": "x"}, {"ok.py": 5}, {}, {"a\nb.py": "x"}):
            with self.assertRaises(BoxError, msg=str(bad)):
                self.box.load_files(bad)
        with self.assertRaises(BoxError):
            LocalBox().changes()                                      # a box that was never started


class WhatComesBack(unittest.TestCase):
    """The box's word on what changed is text from a stranger: it is checked before anything uses it."""

    def test_which_paths_are_plain(self):
        for good in ("a.py", "src/pkg/mod.py", "docs/notes with spaces.md", "v1.2/notes.txt", "naïve/日本語 (1).txt"):
            self.assertTrue(plain_path(good), good)
        for bad in ("", "/etc/passwd", "../up", "a/../b", "a//b", "./a", "a/.", "~/x", "\\\\server\\share", "a\x00b", "a\nb",
                    "x" * 1025, 7, None, ["a"], ".git/hooks/pre-commit", "src/.env", ".hidden", "..hidden-like"):
            self.assertFalse(plain_path(bad), repr(bad))
        # a separator or a drive on Windows; and what is not shown, cannot be written, or is dropped from a
        # name by some file systems, so that "\u200c.git" becomes ".git"
        for bad in ("weird\\name.txt", "a\\..\\..\\up.txt", "C:evil.txt", "notes.txt:stream", "\u200c.git/config",
                    "src/\ufeff.env", "a\u202eb.txt", "a\u2028b", "a\x7fb", "a\x85b", "half\ud83d.txt", "\udcff"):
            self.assertFalse(plain_path(bad), repr(bad))

    def test_anything_else_is_left_out_and_named(self):
        got = checked_changes({
            "changed": {"ok.py": "new", "../../etc/passwd": "x", "/abs.py": "x", "big.py": "x" * 1_000_001, 5: "n",
                        "not-text.py": ["a"]},
            "added": {"ok.py": "the same path twice", "new.py": "y"},
            "deleted": ["gone.py", "../up.py", 7, "new.py"],
            "skipped": [["big.bin", "not readable as text"], "odd", ["a", "b", "c"]],
            "more": "ignored"})
        self.assertEqual(got["changed"], {"ok.py": "new"})
        self.assertEqual(got["added"], {"new.py": "y"})
        self.assertEqual(got["deleted"], ["gone.py"])
        self.assertEqual(got["skipped"], [["big.bin", "not readable as text"]])
        self.assertEqual(sorted(got["refused"]), sorted(["../../etc/passwd", "/abs.py", "big.py", "5", "not-text.py", "ok.py",
                                                         "../up.py", "7", "new.py"]))
        self.assertEqual(checked_changes({"changed": "no", "added": None, "deleted": "x", "skipped": 5}),
                         {"changed": {}, "added": {}, "deleted": [], "skipped": [], "refused": []})

    def test_a_text_that_cannot_be_written_and_a_flood_of_files_are_left_out_too(self):
        got = checked_changes({"changed": {"half.py": "x = '\ud83d'\n", "whole.py": "x = '\U0001f600'\n"}})
        self.assertEqual((got["changed"], got["refused"]), ({"whole.py": "x = '\U0001f600'\n"}, ["half.py"]))
        got = checked_changes({"changed": {f"c{i}.py": "x" for i in range(1500)},
                               "added": {f"a{i}.py": "y" for i in range(1500)},
                               "deleted": [f"d{i}.py" for i in range(10)],
                               "skipped": [[f"s{i}", "why"] for i in range(5000)]})
        self.assertEqual((len(got["changed"]), len(got["added"]), len(got["deleted"])), (1500, 500, 0))    # 2,000 in all
        self.assertEqual((len(got["refused"]), got["refused"][0], got["refused"][-1]), (201, "a500.py", "... and 810 more"))
        self.assertEqual(len(got["skipped"]), 200)


class WorkerLimits(unittest.TestCase):
    def box(self, on_llm=None, **kw):
        b = LocalBox(on_llm, **kw)
        b.start()
        self.addCleanup(b.close)
        return b

    def test_sub_call_refusals_reach_the_code_as_the_harness_words_them(self):
        replies = iter([{"error": "budget gone"}, {"error": "too long", "too_large": True}, {"error": ""},
                        {"error": "nope"}, {"responses": ["only one"]}, {"responses": ["ok", 7]}])
        b = self.box(lambda prompts, batched: next(replies))
        r = b.execute("print(llm_query('p' * 1500))\nprint(llm_query('p' * 1500))\nprint(repr(llm_query('q')))\n"
                      "print(llm_query_batched(['a', 'b']))\nprint(llm_query_batched(['a', 'b']))\n"
                      "print(llm_query_batched(['a', 'b']))")
        lines = r.stdout.splitlines()
        self.assertEqual(lines[0], "Error: budget gone")
        self.assertEqual(lines[1], "Error: sub-LLM prompt exceeded the endpoint's request-size limit (prompt was 1,500 "
                                   "chars). Shorten or chunk the prompt — summarize the context first, or split it "
                                   "across multiple llm_query calls. Underlying error: too long")
        self.assertEqual(lines[2], "''")
        self.assertEqual(lines[3], "['Error: nope', 'Error: nope']")
        self.assertEqual(lines[4], "['Error: malformed batched response', 'Error: malformed batched response']")
        self.assertEqual(lines[5], "['ok', 'Error: 7']")

    def test_a_block_that_runs_too_long_is_interrupted_and_the_session_goes_on(self):
        b = self.box(exec_timeout_s=0.4)
        r = b.execute("n = 0\nwhile True:\n    n += 1")
        self.assertIn("\nTimeoutError: ```repl``` block exceeded 0.4s execution timeout\n", r.stderr)
        self.assertIn('in _on_alarm\n', r.stderr)
        self.assertEqual(b.execute("print('still here')").stdout, "still here\n")

    def test_waiting_for_a_sub_call_does_not_count_against_the_block(self):
        def slow(prompts, batched):
            time.sleep(1.0)
            return {"response": "done"}
        b = self.box(slow, exec_timeout_s=0.5)
        r = b.execute("print(llm_query('x'))")
        self.assertEqual((r.stdout, r.stderr), ("done\n", ""))

    def test_a_block_that_cannot_be_interrupted_gets_the_box_stopped(self):
        b = self.box(exec_timeout_s=0, watchdog_s=1.0)
        with self.assertRaises(BoxError) as caught:
            b.execute("while True:\n    pass")
        self.assertEqual(str(caught.exception), "Request exec exceeded parent watchdog (1s); worker SIGKILLed.")
        self.assertTrue(b.dead)
        with self.assertRaises(BoxError):
            b.execute("print(1)")

    def test_an_oversized_reply_is_dropped_and_the_session_goes_on(self):
        b = LocalBox()
        b.STREAM_LIMIT = 2000
        b.start()
        self.addCleanup(b.close)
        with self.assertRaises(BoxError) as caught:
            b.execute("print('x' * 5000)")
        self.assertRegex(str(caught.exception), r"\Aworker reply exceeded the 2,000-byte line limit \(5,\d{3} bytes\) "
                                                r"and was discarded; print a smaller slice\Z")
        self.assertFalse(b.dead)
        self.assertEqual(b.execute("print('small')").stdout, "small\n")

    def test_a_box_that_exits_is_reported_dead(self):
        b = self.box()
        with self.assertRaises(BoxError) as caught:
            b.execute("import os\nos._exit(3)")
        self.assertIn("worker closed stdout", str(caught.exception))
        self.assertTrue(b.dead)


class Lockdown(unittest.TestCase):
    def setUp(self):
        self.flags = lockdown.run_args("name", env={"BONSAI_BOX": "{}"})[2:]

    def test_the_command_line_gives_the_box_nothing(self):
        lockdown.verify_flags(self.flags)
        pairs = set(zip(self.flags, self.flags[1:]))
        for pair in (("--network", "none"), ("--user", "65534:65534"), ("--cap-drop", "ALL"), ("--pull", "never"),
                     ("--security-opt", "no-new-privileges"), ("--memory", "2048m"), ("--memory-swap", "2048m"),
                     ("--pids-limit", "128"), ("--cpus", "2")):
            self.assertIn(pair, pairs)
        self.assertIn("--read-only", self.flags)
        for flag in self.flags:
            self.assertFalse(flag in ("-v", "--mount", "--privileged", "--device") or flag.startswith("--volume"))

    def test_any_flag_that_would_open_the_box_is_refused(self):
        for extra in (["-v", "/Users:/host"], ["--volume=/Users:/host"], ["--mount", "type=bind,src=/,dst=/host"],
                      ["--privileged"], ["--cap-add", "SYS_ADMIN"], ["--device", "/dev/mem"], ["-p", "8080:8080"],
                      ["--pid", "host"], ["--network", "host"], ["--security-opt", "seccomp=unconfined"],
                      ["--user", "0"]):
            with self.assertRaises(lockdown.DockerError, msg=str(extra)):
                lockdown.verify_flags(self.flags + extra)

    def test_a_missing_guardrail_is_refused(self):
        for drop in ("--read-only", "--network", "--cap-drop", "--pids-limit", "--memory"):
            i = self.flags.index(drop)
            cut = self.flags[:i] + self.flags[i + (1 if drop == "--read-only" else 2):]
            with self.assertRaises(lockdown.DockerError, msg=drop):
                lockdown.verify_flags(cut)

    def test_docker_on_another_machine_is_refused(self):
        saved = os.environ.get("DOCKER_HOST")
        os.environ["DOCKER_HOST"] = "ssh://someone@elsewhere"
        try:
            self.assertEqual(lockdown.endpoint(), "ssh://someone@elsewhere")
        finally:
            if saved is None:
                del os.environ["DOCKER_HOST"]
            else:
                os.environ["DOCKER_HOST"] = saved

    def test_the_image_tag_follows_the_dockerfile(self):
        self.assertRegex(lockdown.IMAGE, r"\Abonsai-box:[0-9a-f]{12}\Z")
        text = lockdown.DOCKERFILE.read_text()
        self.assertRegex(text, r"FROM python:3\.12-slim@sha256:[0-9a-f]{64}\n")
        self.assertNotIn("COPY", text)

    def test_the_system_call_filter(self):
        profile = json.loads(lockdown.SECCOMP.read_text())
        self.assertEqual((profile["defaultAction"], profile["defaultErrnoRet"]), ("SCMP_ACT_ERRNO", 1))
        allowed = seccomp_build.allowed_names(profile)
        self.assertFalse(allowed & set(seccomp_build.ALL_REMOVED))
        for name in ("mount", "unshare", "setns", "bpf", "perf_event_open", "keyctl", "io_uring_setup", "userfaultfd",
                     "init_module", "kexec_load", "reboot", "swapon", "pivot_root", "chroot", "clone3"):
            self.assertNotIn(name, allowed)
        self.assertFalse([r for r in profile["syscalls"] if (r.get("includes") or {}).get("caps")])
        sockets = [r for r in profile["syscalls"] if "socket" in r["names"]]
        self.assertEqual(len(sockets), 1)
        self.assertEqual(sockets[0]["args"], [{"index": 0, "value": 1, "op": "SCMP_CMP_EQ"}])    # AF_UNIX only
        for needed in ("read", "write", "openat", "mmap", "futex", "clone", "execve", "wait4", "pipe2", "epoll_pwait"):
            self.assertIn(needed, allowed)


class FakeBox:
    """Stands in for the box in loop tests: each block gets the next scripted outcome."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.ran = []
        self.dead = False
        self.on_llm = None
        self.on_tool = None
        self.tools = []
        self.info = {}
        self.context = None

    def load_context(self, payload):
        self.context = payload

    def load_files(self, files, test_command=None):
        self.files = dict(files)
        return {"count": len(files), "test_command": test_command}

    def changes(self):
        return {"changed": {}, "added": {"made-up.py": "by the stand-in"}, "deleted": [], "skipped": [], "refused": []}

    def set_tools(self, names):
        self.tools = list(names)

    def execute(self, code):
        self.ran.append(code)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            outcome = outcome(self)
        return outcome


class Scripted:
    def __init__(self, replies, sub=lambda p: "sub:" + p):
        self.replies = list(replies)
        self.seen = []
        self._sub = sub

    def root(self, messages):
        self.seen.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return {"text": reply}

    def sub(self, prompt):
        out = self._sub(prompt)
        if isinstance(out, Exception):
            raise out
        return {"text": out}


def block(code):
    return f"Thinking.\n\n```repl\n{code}\n```"


class Formats(unittest.TestCase):
    def test_the_opening_messages(self):
        m = rlm.first_messages("What is X?", "abcde" * 10, 12)
        self.assertEqual([x["role"] for x in m], ["system", "user", "user"])
        self.assertTrue(m[0]["content"].startswith("You are a Recursive Language Model (RLM): a language model with"))
        self.assertTrue(m[0]["content"].endswith("on turn 1 without first inspecting `context`.\n"))
        self.assertEqual(m[1]["content"], "Answer the following: What is X?\n\nYour context is a str of 50 total "
                                          "characters. Each sub-LLM call can handle roughly ~100k tokens at once.")
        self.assertEqual(m[2]["content"], "You have not interacted with the REPL environment or seen your prompt / "
                                          "context yet. Look at the context first; do not provide a final answer yet."
                                          "\n\nTurn 1/12:")
        self.assertEqual(rlm.turn_prompt(4, 12), {"role": "user", "content": "Turn 5/12:"})

    def test_finding_code_blocks(self):
        text = "a\n```repl\nx = 1\n```\nb\n```python\nno\n```\n```repl   \n\n  y = 2  \n\n```"
        self.assertEqual(rlm.find_code_blocks(text), ["x = 1", "y = 2"])
        self.assertEqual(rlm.find_code_blocks("```repl\nnever closed"), [])
        self.assertEqual(rlm.find_code_blocks("no code at all"), [])

    def test_leaked_reasoning_is_not_searched_for_code(self):
        text = "<think>\n```repl\ndraft()\n```\n</think>\n\n```repl\nreal()\n```"
        self.assertEqual(rlm.find_code_blocks(rlm.strip_leaked_reasoning(text)), ["real()"])

    def test_output_message_for_one_block(self):
        out = rlm.format_repl_outputs([{"stdout": "12\n", "stderr": "", "locals_keys": ["answer", "context"]}])
        self.assertEqual(out, [{"role": "user", "content": "REPL output:\n\n12\n\n\nREPL variables: ['answer', "
                                                           "'context']\n"}])

    def test_output_message_with_an_error_several_blocks_and_nothing(self):
        out = rlm.format_repl_outputs([{"stdout": "a\n", "stderr": "\nBoom: x\n", "locals_keys": ["answer"]},
                                       {"stdout": "", "stderr": "", "locals_keys": []}])
        self.assertEqual(out[0]["content"], "REPL output (block 1):\n\na\n\n\n\n\nBoom: x\n\n\nREPL variables: "
                                            "['answer']\n\n\nREPL output (block 2):\nNo output")
        self.assertEqual(rlm.format_repl_outputs([]), [])

    def test_long_output_is_cut_with_a_count(self):
        out = rlm.format_repl_outputs([{"stdout": "x" * 30000, "stderr": "", "locals_keys": []}])[0]["content"]
        self.assertEqual(out, "REPL output:\n" + ("\n" + "x" * 30000)[:20000] + "... + [10001 chars...]")

    def test_the_plain_system_prompt_is_the_one_the_adapter_was_trained_with(self):
        self.assertEqual(rlm.SYSTEM_PROMPT, rlm.system_prompt())
        self.assertEqual(hashlib.sha1(rlm.SYSTEM_PROMPT.encode()).hexdigest(), "66155a1487039c8899b9825fdcdaeb7a6fd27733")
        self.assertIn("inside a ```repl``` block.\n\n\nREPL outputs over", rlm.SYSTEM_PROMPT)

    def test_tools_are_listed_in_the_system_prompt_the_way_the_library_lists_them(self):
        tools = {"unlock": {"tool": len, "description": "unlock(answer): checks it."}, "peek": {"tool": len}}
        text = rlm.system_prompt(tools)
        self.assertIn("inside a ```repl``` block.\n\n6. Custom tools and data available in the REPL:\n"
                      "- `unlock`: unlock(answer): checks it.\n- `peek`: A custom function\n\nREPL outputs over", text)
        self.assertEqual(text.replace(rlm.tools_section(tools), ""), rlm.SYSTEM_PROMPT)
        m = rlm.first_messages("Q?", "abc", 20, tools=tools)
        self.assertEqual((m[0]["content"], m[2]["content"][-10:]), (text, "Turn 1/20:"))

    def test_the_second_set_of_instructions_with_the_papers_sizes_and_with_others(self):
        paper = rlm.orchestrator_prompt()
        self.assertEqual(hashlib.sha1(paper.encode()).hexdigest(), "89f5db848758b75db2252ec732b236cf3a9f2543")
        self.assertEqual(rlm.system_prompt(None, rlm.PAPER_SIZES), rlm.SYSTEM_PROMPT + "\n\n" + paper)
        for piece in ("~100K characters per prompt", "~20 prompts per batch", "several ~20-wide batches",
                      "far larger than ~20 × 100K chars"):
            self.assertIn(piece, paper)
        here = rlm.orchestrator_prompt((40_000, 8))
        for piece in ("~40K characters per prompt", "~8 prompts per batch", "several ~8-wide batches",
                      "far larger than ~8 × 40K chars"):
            self.assertIn(piece, here)
        self.assertEqual(len(here), len(paper) - 2 - 3)          # nothing else changed: 100K -> 40K twice, 20 -> 8 three times
        self.assertNotIn("<", rlm.orchestrator_prompt((2_500, 3)))
        self.assertIn("~2,500 characters per prompt", rlm.orchestrator_prompt((2_500, 3)))
        m = rlm.first_messages("Q?", "abc", 12, orchestrator=(40_000, 8))
        self.assertTrue(m[0]["content"].endswith("when to finalize. Delegate everything else."))
        self.assertEqual(rlm.first_messages("Q?", "abc", 12)[0]["content"], rlm.SYSTEM_PROMPT)      # off unless asked for

    def test_the_size_of_a_sub_call_is_the_harnesss_unless_a_run_is_told_the_real_one(self):
        self.assertEqual(rlm.sub_call_sentences(), ("Sub-LLM context window ≈ 500K chars.",
                                                     "Each sub-LLM call can handle roughly ~100k tokens at once."))
        self.assertEqual(rlm.SYSTEM_PROMPT_TEMPLATE.count(rlm.PAPER_SUB_CALL_WINDOW), 1)
        self.assertEqual(rlm.sub_call_sentences(20480), ("Sub-LLM context window ≈ 60K chars.",
                                                          "Each sub-LLM call can handle roughly ~20k tokens at once."))
        self.assertEqual(rlm.sub_call_sentences(45056)[1], "Each sub-LLM call can handle roughly ~45k tokens at once.")
        self.assertEqual(rlm.sub_call_sentences(300)[1], "Each sub-LLM call can handle roughly ~1k tokens at once.")
        plain = rlm.first_messages("What is X?", "abcde" * 10, 12)
        told = rlm.first_messages("What is X?", "abcde" * 10, 12, sub_call_tokens=20480)
        # the two sentences change and nothing else does
        self.assertEqual(told[0]["content"], plain[0]["content"].replace("≈ 500K chars.", "≈ 60K chars."))
        self.assertEqual(told[1]["content"], "Answer the following: What is X?\n\nYour context is a str of 50 total "
                                             "characters. Each sub-LLM call can handle roughly ~20k tokens at once.")
        self.assertEqual(told[2], plain[2])
        self.assertNotEqual(told[0]["content"], plain[0]["content"])
        tools = {"unlock": {"tool": len, "description": "A window of 500K chars."}}       # a tool's own words stay
        self.assertEqual(rlm.system_prompt(tools, (40_000, 8), 20480),
                         rlm.system_prompt(tools, (40_000, 8)).replace("≈ 500K chars.", "≈ 60K chars."))

    def test_the_message_for_a_reply_that_ran_nothing(self):
        none, cut = [{"role": "user", "content": rlm.NO_FENCE_MSG}], [{"role": "user", "content": rlm.UNCLOSED_FENCE_MSG}]
        self.assertEqual(rlm.missing_code_block_message("I will think about it first."), none)
        self.assertEqual(rlm.missing_code_block_message("Here:\n```python\nx = 1\n```"), none)       # not a repl block
        self.assertEqual(rlm.missing_code_block_message("Plan.\n\n```repl\nrows = []\nfor line in"), cut)
        self.assertEqual(rlm.missing_code_block_message("```repl\na = 1\n```\nand\n```repl\nb = "), cut)
        self.assertTrue(rlm.NO_FENCE_MSG.startswith("No REPL output: your message contained no ```repl block"))
        self.assertTrue(rlm.UNCLOSED_FENCE_MSG.endswith("Do not resend the block you just wrote."))

    def test_the_copied_texts_are_the_papers_to_the_character(self):
        prompts = paper_texts.strings("src/rlm_train/prompts.py", ["RLM_SYSTEM_PROMPT", "ORCHESTRATOR_PROMPT"])
        env = paper_texts.strings("src/rlm_train/env.py", ["_UNCLOSED_FENCE_MSG", "_NO_FENCE_MSG"])
        if prompts is None or env is None:
            self.skipTest("the paper's repository is not checked out beside the project")
        self.assertEqual(rlm.SYSTEM_PROMPT_TEMPLATE, prompts["RLM_SYSTEM_PROMPT"])
        self.assertEqual(rlm.orchestrator_prompt(rlm.PAPER_SIZES), prompts["ORCHESTRATOR_PROMPT"])
        self.assertEqual((rlm.UNCLOSED_FENCE_MSG, rlm.NO_FENCE_MSG), (env["_UNCLOSED_FENCE_MSG"], env["_NO_FENCE_MSG"]))
        # the sentence of the first message is written inside a function there
        with open(os.path.join(paper_texts.HARNESS, "src", "rlm_train", "prompts.py")) as f:
            self.assertIn(f'metadata_body += " {rlm.PAPER_SUB_CALL_NOTE}"', f.read())


class Loop(unittest.TestCase):
    def test_answering_ends_the_run_without_another_turn_prompt(self):
        box = FakeBox([ExecResult(stdout="5\n", locals_keys=["answer", "context"]),
                       ExecResult(final_answer="B", locals_keys=["answer", "context"])])
        model = Scripted([block("print(len(context))"), block("answer['content'] = 'B'\nanswer['ready'] = True")])
        r = rlm.run("Q?", "hello", model, box=box, max_turns=12)
        self.assertEqual((r.answer, r.stop, r.turns, r.blocks_run), ("B", "answered", 2, 2))
        self.assertEqual(box.context, "hello")
        self.assertEqual([m["role"] for m in r.history], ["system", "user", "user", "assistant", "user", "user",
                                                          "assistant", "user"])
        self.assertEqual(r.history[4]["content"], "REPL output:\n\n5\n\n\nREPL variables: ['answer', 'context']\n")
        self.assertEqual(r.history[5]["content"], "Turn 2/12:")
        self.assertEqual(r.history[7]["content"], "REPL output:\nREPL variables: ['answer', 'context']\n")
        # the model was shown exactly the history so far, each time
        self.assertEqual(model.seen[0], r.history[:3])
        self.assertEqual(model.seen[1], r.history[:6])

    def test_the_last_turns_code_still_runs_and_then_the_run_stops(self):
        box = FakeBox([ExecResult(stdout="1\n"), ExecResult(stdout="2\n")])
        r = rlm.run("Q?", "c", Scripted([block("print(1)"), block("print(2)")]), box=box, max_turns=2)
        self.assertEqual((r.answer, r.stop, r.turns), (None, "turn limit", 2))
        self.assertEqual(len(box.ran), 2)
        self.assertEqual(r.history[-1]["content"], "REPL output:\n\n2\n")
        box = FakeBox([ExecResult(stdout="1\n"), ExecResult(final_answer="late")])
        r = rlm.run("Q?", "c", Scripted([block("print(1)"), block("answer['ready'] = True")]), box=box, max_turns=2)
        self.assertEqual((r.answer, r.stop), ("late", "answered"))

    def test_a_reply_without_code_gets_only_the_next_turn_prompt(self):
        box = FakeBox([ExecResult(final_answer="x")])
        r = rlm.run("Q?", "c", Scripted(["I will think first.", block("answer['ready'] = True")]), box=box)
        self.assertEqual([m["role"] for m in r.history[3:]], ["assistant", "user", "assistant", "user"])
        self.assertEqual(r.history[4]["content"], "Turn 2/12:")

    def test_a_reply_without_code_can_be_answered_with_the_harness_message(self):
        seen = []
        box = FakeBox([ExecResult(final_answer="x")])
        replies = ["I will think first.", "Now the code.\n\n```repl\nrows = []\nfor line in context.splitl",
                   "<think>\n```repl\ndraft()\n</think>\n\nStill deciding.", block("answer['ready'] = True")]
        r = rlm.run("Q?", "c", Scripted(replies), box=box, code_block_feedback=True,
                    on_event=lambda kind, d: seen.append((kind, d)))
        self.assertEqual((r.answer, r.turns, box.ran), ("x", 4, ["answer['ready'] = True"]))
        self.assertEqual([m["role"] for m in r.history[3:]], ["assistant", "user", "user", "assistant", "user", "user",
                                                              "assistant", "user", "user", "assistant", "user"])
        self.assertEqual(r.history[4], {"role": "user", "content": rlm.NO_FENCE_MSG})
        self.assertEqual(r.history[5]["content"], "Turn 2/12:")
        self.assertEqual(r.history[7], {"role": "user", "content": rlm.UNCLOSED_FENCE_MSG})
        # a block that was only drafted inside leaked reasoning does not count as one that was cut off
        self.assertEqual(r.history[10], {"role": "user", "content": rlm.NO_FENCE_MSG})
        outputs = [d for kind, d in seen if kind == "output"]
        self.assertEqual([(d["blocks"], d["told"]) for d in outputs], [(0, True), (0, True), (0, True), (1, False)])
        self.assertEqual(outputs[1]["text"], rlm.UNCLOSED_FENCE_MSG)

    def test_the_second_set_of_instructions_is_added_only_when_asked_for(self):
        r = rlm.run("Q?", "c", Scripted([block("answer['ready'] = True")]), box=FakeBox([ExecResult(final_answer="x")]),
                    orchestrator=(40_000, 8))
        self.assertEqual(r.history[0]["content"], rlm.SYSTEM_PROMPT + "\n\n" + rlm.orchestrator_prompt((40_000, 8)))
        r = rlm.run("Q?", "c", Scripted([block("answer['ready'] = True")]), box=FakeBox([ExecResult(final_answer="x")]))
        self.assertEqual(r.history[0]["content"], rlm.SYSTEM_PROMPT)

    def test_tools_reach_the_box_and_calls_come_back_to_the_function(self):
        asked, seen = [], []

        def unlock(answer, strict=False):
            asked.append((answer, strict))
            return {"stage": 2, "of": 2}

        def use_tool(box):
            got = box.on_tool("unlock", ["B"], {"strict": True})
            return ExecResult(stdout=f"{got}\n", final_answer="done")
        box = FakeBox([use_tool])
        tools = {"unlock": {"tool": unlock, "description": "unlock(answer): checks it."}}
        r = rlm.run("Q?", "c", Scripted([block("print(unlock('B', strict=True))")]), box=box, tools=tools,
                    on_event=lambda kind, d: seen.append((kind, d)))
        self.assertEqual((r.answer, box.tools, asked), ("done", ["unlock"], [("B", True)]))
        self.assertIn("- `unlock`: unlock(answer): checks it.\n", r.history[0]["content"])
        self.assertIn("{'stage': 2, 'of': 2}", r.history[-1]["content"])
        self.assertIn(("tool", {"name": "unlock"}), seen)
        box = FakeBox([ExecResult(final_answer="x")])                  # and a run without tools sets none
        rlm.run("Q?", "c", Scripted([block("answer['ready'] = True")]), box=box)
        self.assertEqual((box.tools, box.on_tool), ([], None))

    def test_a_tool_called_on_a_line_by_itself_is_answered_with_a_note(self):
        tools = {"search": {"tool": lambda query, k=5: ["a passage"], "description": "search(query): passages.",
                            "to_print": 'for p in search("..."): print(p)'},
                 "unlock": {"tool": lambda answer: True, "description": "unlock(answer): checks it."}}

        def output_of(code, outcome=None, given=tools):
            box = FakeBox([outcome or ExecResult(locals_keys=["answer"]), ExecResult(final_answer="x")])
            r = rlm.run("Q?", "c", Scripted([block(code), block("answer['ready'] = True")]), box=box, tools=given)
            return r.history[4]["content"]

        note = ("Note: `search(...)` stood on a line by itself, so what it returned was discarded and is not shown. "
                'Print it, for instance `for p in search("..."): print(p)`.')
        nothing = "REPL output:\nREPL variables: ['answer']\n"
        self.assertEqual(output_of('search("File:")'), f"REPL output:\n\n{note}\n\nREPL variables: ['answer']\n")
        self.assertEqual(output_of('for q in ("a", "b"):\n    search(q, k=3)'),            # wherever the line stands
                         f"REPL output:\n\n{note}\n\nREPL variables: ['answer']\n")
        # what the block did print stays, and the note follows it
        self.assertEqual(output_of('print(len(context))\nsearch("x")', ExecResult(stdout="1\n")),
                         f"REPL output:\n\n1\n\n\n\n{note}")
        # a tool that names no way of printing: the call in print(); two tools, in the order of the code
        other = ("Note: `unlock(...)` stood on a line by itself, so what it returned was discarded and is not shown. "
                 "Print it, for instance `print(unlock(...))`.")
        self.assertEqual(output_of('unlock("B")\nsearch("x")\nunlock("C")'),
                         f"REPL output:\n\n{other}\n{note}\n\nREPL variables: ['answer']\n")
        # no note where the value goes somewhere, or where it is another function's value that is thrown away
        for code in ('hits = search("x")', 'for p in search("x"):\n    print(p)', 'print(search("x"))', 'len(search("x"))',
                     'found = [search(q) for q in ("a", "b")]', 'index.search("x")', 'context[10:20]', 'llm_query("x")'):
            self.assertEqual(output_of(code), nothing, code)
        # none after an error, which is what the model has to read then, and none for code that does not parse
        failed = ExecResult(stderr="TypeError: search() got an unexpected keyword argument 'n'")
        self.assertEqual(output_of('search("x", n=3)', failed),
                         "REPL output:\n\nTypeError: search() got an unexpected keyword argument 'n'")
        self.assertEqual(rlm.discarded_tool_calls('search("x"', tools), [])
        # and a run that was given no tools is told nothing, whatever its code calls
        self.assertEqual(output_of('search("File:")', given=None), nothing)

    def test_a_box_used_with_tools_before_has_none_in_a_run_that_is_given_none(self):
        box = FakeBox([ExecResult(final_answer="x"), ExecResult(final_answer="y")])
        rlm.run("Q?", "c", Scripted([block("answer['ready'] = True")]), box=box, tools={"unlock": {"tool": len}})
        self.assertEqual(box.tools, ["unlock"])
        rlm.run("Q?", "c", Scripted([block("answer['ready'] = True")]), box=box)
        self.assertEqual((box.tools, box.on_tool), ([], None))

    def test_a_tool_needs_a_usable_name_and_a_function(self):
        for bad in ({"answer": {"tool": len}}, {"llm_query": {"tool": len}}, {"two words": {"tool": len}},
                    {"_private": {"tool": len}}, {"unlock": {"description": "no function"}}, {"unlock": len}):
            with self.assertRaises(ValueError, msg=str(bad)):
                rlm.run("Q?", "c", Scripted([]), box=FakeBox([]), tools=bad)

    def test_every_block_of_a_reply_runs_and_the_first_answer_wins(self):
        box = FakeBox([ExecResult(stdout="a\n"), ExecResult(final_answer="first"), ExecResult(final_answer="second")])
        reply = "```repl\none()\n```\ntext\n```repl\ntwo()\n```\n```repl\nthree()\n```"
        r = rlm.run("Q?", "c", Scripted([reply]), box=box)
        self.assertEqual((r.answer, box.ran), ("first", ["one()", "two()", "three()"]))
        self.assertTrue(r.history[-1]["content"].startswith("REPL output (block 1):\n\na\n\n\nREPL output (block 2):\n"))

    def test_a_failed_request_is_shown_to_the_model_and_the_run_goes_on(self):
        box = FakeBox([BoxError("worker reply exceeded the 16,777,216-byte line limit (9 bytes) and was discarded; "
                                "print a smaller slice"), ExecResult(final_answer="ok")])
        r = rlm.run("Q?", "c", Scripted([block("print(context)"), block("answer['ready'] = True")]), box=box)
        self.assertEqual(r.answer, "ok")
        self.assertEqual(r.history[4]["content"], "REPL output:\n\nWorker error: worker reply exceeded the 16,777,216-byte "
                                                  "line limit (9 bytes) and was discarded; print a smaller slice")

    def test_a_stopped_box_ends_the_run(self):
        def die(box):
            box.dead = True
            raise BoxError("Request exec exceeded parent watchdog (360s); worker SIGKILLed.")
        r = rlm.run("Q?", "c", Scripted([block("while True: pass"), "never asked"]), box=FakeBox([die]))
        self.assertEqual((r.answer, r.stop, r.turns), (None, "box stopped", 1))
        self.assertIn("watchdog", r.error)

    def test_a_model_failure_or_an_empty_reply_ends_the_run(self):
        r = rlm.run("Q?", "c", Scripted([RuntimeError("server gone")]), box=FakeBox([]))
        self.assertEqual((r.stop, r.error), ("model error", "server gone"))
        r = rlm.run("Q?", "c", Scripted([""]), box=FakeBox([]))
        self.assertEqual((r.stop, r.error), ("model error", "the model returned an empty reply"))

    def test_the_time_limit_is_checked_between_turns(self):
        slow = Scripted([block("print(1)"), block("print(2)")])
        box = FakeBox([lambda b: (time.sleep(0.3), ExecResult(stdout="1\n"))[1], ExecResult(stdout="2\n")])
        r = rlm.run("Q?", "c", slow, box=box, max_seconds=0.2)
        self.assertEqual((r.stop, r.turns, len(box.ran)), ("time limit", 1, 1))

    def test_past_the_time_limit_no_sub_call_reaches_the_model(self):
        asked = []

        def slow_sub(prompt):
            asked.append(prompt)
            time.sleep(0.15)
            return "sub:" + prompt

        def many(box):                       # one block that asks for one sub-call after another
            batch = box.on_llm(["a", "b", "c", "d"], True)
            single = box.on_llm(["e"], False)
            return ExecResult(stdout=f"{batch} {single}\n")

        model = Scripted([block("go()"), "never asked"], sub=slow_sub)
        r = rlm.run("Q?", "c", model, box=FakeBox([many]), max_seconds=0.2)
        late = "Error: " + rlm.SubCalls.OUT_OF_TIME
        self.assertEqual(asked, ["a", "b"])                   # the limit passed while "b" was being answered
        self.assertIn(f"{{'responses': ['sub:a', 'sub:b', {late!r}, {late!r}]}} {{'error': {rlm.SubCalls.OUT_OF_TIME!r}}}",
                      r.history[-2]["content"])               # the block's output; after it comes "Turn 2/12:"
        self.assertEqual((r.stop, r.turns, r.sub_calls), ("time limit", 1, 2))

    def test_without_a_time_limit_sub_calls_are_never_turned_away_for_time(self):
        calls = rlm.SubCalls(Scripted([]), cap=80)
        self.assertFalse(calls.out_of_time())
        late = rlm.SubCalls(Scripted([]), cap=80, deadline=time.monotonic() - 1)
        self.assertEqual(late(["a"], False), {"error": rlm.SubCalls.OUT_OF_TIME})
        self.assertEqual((late.used, late.refused_for_time), (0, 1))
        # an answer the code sets after that still ends the run as answered
        box = FakeBox([lambda b: (time.sleep(0.25), ExecResult(stdout="", final_answer="best guess"))[1]])
        r = rlm.run("Q?", "c", Scripted([block("go()")]), box=box, max_seconds=0.1)
        self.assertEqual((r.stop, r.answer), ("answered", "best guess"))

    def test_a_run_out_of_turns_can_be_asked_once_for_its_best_answer(self):
        seen = []
        box = FakeBox([ExecResult(stdout="1\n"), ExecResult(stdout="2\n"),
                       ExecResult(final_answer="B", locals_keys=["answer", "context"])])
        model = Scripted([block("print(1)"), block("print(2)"), block("answer['content'] = 'B'\nanswer['ready'] = True")])
        r = rlm.run("Q?", "c", model, box=box, max_turns=2, answer_at_limit=True,
                    on_event=lambda kind, d: seen.append((kind, d)))
        # the answer counts, and the run still says which limit it stopped at
        self.assertEqual((r.answer, r.stop, r.at_limit, r.turns, r.blocks_run), ("B", "turn limit", True, 2, 3))
        asked = {"role": "user", "content": "That was the last turn. Submit your best answer now, from what you have "
                 "found so far: in one short ```repl``` block, set `answer[\"content\"]` to it and `answer[\"ready\"] = "
                 "True`. Do not start anything new."}
        self.assertEqual(rlm.at_limit_message("turn limit"), asked)
        # it comes after the last turn's output, the model sees the whole conversation with it, and all of it is kept
        self.assertEqual(model.seen[2], r.history[:9])
        self.assertEqual(r.history[7:9], [{"role": "user", "content": "REPL output:\n\n2\n"}, asked])
        self.assertEqual([m["role"] for m in r.history[9:]], ["assistant", "user"])
        self.assertEqual([c.get("at_limit") for c in r.calls], [None, None, True])
        self.assertEqual([kind for kind, d in seen][-3:], ["limit", "reply", "output"])
        self.assertEqual(seen[-3][1], {"stop": "turn limit"})
        self.assertEqual((seen[-2][1]["turn"], seen[-2][1]["at_limit"]), (3, True))

    def test_a_best_answer_in_plain_words_counts_and_a_reply_that_goes_on_working_does_not(self):
        def last(reply, box=None):
            return rlm.run("Q?", "c", Scripted(["No code.", reply]), box=box or FakeBox([]), max_turns=1,
                           answer_at_limit=True)
        r = last("  It is B, from the second table.\n")
        self.assertEqual((r.answer, r.stop, r.at_limit, r.blocks_run), ("It is B, from the second table.", "turn limit",
                                                                        True, 0))
        self.assertEqual(r.history[-1], {"role": "assistant", "content": "  It is B, from the second table.\n"})
        self.assertEqual(last("<think>\nA, or is it B?\n</think>\n\nB").answer, "B")      # leaked reasoning is not the answer
        # more work instead of an answer: the code is run as in any turn, and there is still no answer
        box = FakeBox([ExecResult(stdout="still looking\n")])
        r = last(block("print(look_again())"), box)
        self.assertEqual((r.answer, r.stop, r.at_limit, box.ran), (None, "turn limit", False, ["print(look_again())"]))
        self.assertEqual(r.history[-1]["content"], "REPL output:\n\nstill looking\n")
        # a reply cut off inside its block ran nothing, and half a block is not an answer
        r = last("Here.\n\n```repl\nanswer['content'] = 'B'\nansw")
        self.assertEqual((r.answer, r.at_limit, r.error), (None, False, None))

    def test_a_run_out_of_time_is_asked_as_well_and_one_that_repeats_itself_is_not(self):
        def too_late(box):                   # the block of the request cannot start a sub-call any more
            return ExecResult(stdout=f"{box.on_llm(['one more'], False)}\n", final_answer="B, most likely")
        box = FakeBox([lambda b: (time.sleep(0.3), ExecResult(stdout="1\n"))[1], too_late])
        model = Scripted([block("print(1)"), block("print(llm_query('one more'))\nanswer['ready'] = True")])
        r = rlm.run("Q?", "c", model, box=box, max_seconds=0.2, answer_at_limit=True)
        self.assertEqual((r.answer, r.stop, r.at_limit, r.turns, r.sub_calls), ("B, most likely", "time limit", True, 1, 0))
        self.assertEqual([m["content"] for m in r.history[5:7]],                   # the turn that never began, then the request
                         ["Turn 2/12:", "The time for this task is used up. " + rlm.AT_LIMIT_ASK])
        self.assertIn(rlm.SubCalls.OUT_OF_TIME, r.history[-1]["content"])
        # a run stopped for repeating itself is stuck, and is asked nothing more
        same = block("index = build(context)\nprint(len(index))")
        box = FakeBox([ExecResult(stdout="0\n")] * 3)
        model = Scripted([same, same, same, "never asked"])
        r = rlm.run("Q?", "c", model, box=box, stop_on_repeats=2, answer_at_limit=True)
        self.assertEqual((r.answer, r.stop, r.at_limit, r.turns, len(model.seen)), (None, "repeating", False, 3, 3))
        self.assertEqual(sorted(rlm.AT_LIMIT_WHY), ["time limit", "turn limit"])

    def test_nothing_more_is_asked_after_any_other_ending_and_a_failed_request_leaves_no_answer(self):
        def die(box):
            box.dead = True
            raise BoxError("Request exec exceeded parent watchdog (360s); worker SIGKILLed.")
        for replies, outcomes, stop in (([block("answer['ready'] = True")], [ExecResult(final_answer="x")], "answered"),
                                        ([RuntimeError("server gone")], [], "model error"),
                                        ([block("while True: pass")], [die], "box stopped"),
                                        ([KeyboardInterrupt()], [], "interrupted")):
            model = Scripted(replies + ["never asked"])
            r = rlm.run("Q?", "c", model, box=FakeBox(outcomes), max_turns=1, answer_at_limit=True)
            self.assertEqual((r.stop, r.at_limit, len(model.seen)), (stop, False, 1))
        # the request fails, or comes back empty: the run ends as it would have, and says what went wrong
        r = rlm.run("Q?", "c", Scripted(["No code.", RuntimeError("the request exceeds the available context size")]),
                    box=FakeBox([]), max_turns=1, answer_at_limit=True)
        self.assertEqual((r.answer, r.stop, r.at_limit), (None, "turn limit", False))
        self.assertEqual(r.error, "the request for a best answer failed: the request exceeds the available context size")
        r = rlm.run("Q?", "c", Scripted(["No code.", ""]), box=FakeBox([]), max_turns=1, answer_at_limit=True)
        self.assertEqual((r.answer, r.stop, r.error), (None, "turn limit", None))
        # Ctrl-C while it is being answered ends the run as Ctrl-C always does
        r = rlm.run("Q?", "c", Scripted(["No code.", KeyboardInterrupt()]), box=FakeBox([]), max_turns=1,
                    answer_at_limit=True)
        self.assertEqual((r.answer, r.stop), (None, "interrupted"))

    def test_a_model_with_a_request_of_its_own_for_the_limit_is_asked_through_it(self):
        class WithFinal(Scripted):
            finals = 0

            def final(self, messages):
                self.finals += 1
                return {"text": "B"}
        model = WithFinal(["No code."])
        r = rlm.run("Q?", "c", model, box=FakeBox([]), max_turns=1, answer_at_limit=True)
        self.assertEqual((r.answer, model.finals, len(model.seen)), ("B", 1, 1))

    # ---- the second request at a limit, with the reply begun for the model

    class CanFinish(Scripted):
        """A model whose reply can be begun for it: the rest comes from `rests`, one after another."""

        def __init__(self, replies, rests):
            super().__init__(replies)
            self.rests, self.begun = list(rests), []

        def finish(self, messages, begun):
            self.begun.append(([dict(m) for m in messages], begun))
            rest = self.rests.pop(0)
            if isinstance(rest, BaseException):
                raise rest
            return {"text": rest, "reply_tokens": 9}

    def test_a_reply_at_a_limit_that_gives_no_answer_is_followed_by_one_begun_for_the_model(self):
        seen = []
        box = FakeBox([ExecResult(stdout="1\n"), ExecResult(stdout="still looking\n")])
        model = self.CanFinish([block("print(1)"), block("print(look_again())")],
                               ['10:00, an hour earlier"\nanswer["ready"] = True\n```'])
        r = rlm.run("Q?", "c", model, box=box, max_turns=1, answer_at_limit=True, on_event=lambda kind, d: seen.append((kind, d)))
        self.assertEqual((r.answer, r.stop, r.at_limit, r.error), ("10:00, an hour earlier", "turn limit", True, None))
        # the first request and what came of it stay in the conversation; then the second, and the reply as a whole
        self.assertEqual([m["content"] for m in r.history[-5:]],
                         ["That was the last turn. " + rlm.AT_LIMIT_ASK, block("print(look_again())"),
                          "REPL output:\n\nstill looking\n", "No answer was submitted. Write it now.",
                          '```repl\nanswer["content"] = "10:00, an hour earlier"\nanswer["ready"] = True\n```'])
        self.assertEqual(rlm.AT_LIMIT_AGAIN, "No answer was submitted. Write it now.")
        (messages, begun), = model.begun
        self.assertEqual((messages, begun), (r.history[:-1], '```repl\nanswer["content"] = "'))
        # what the model wrote into the string is the answer as it stands: its block is not run
        self.assertEqual((box.ran, r.blocks_run), (["print(1)", "print(look_again())"], 2))
        self.assertEqual([(c.get("at_limit"), c.get("begun")) for c in r.calls], [(None, None), (True, None), (True, True)])
        self.assertEqual([kind for kind, d in seen][-5:], ["limit", "reply", "output", "limit", "reply"])
        self.assertEqual((seen[-2][1], seen[-1][1]["text"], seen[-1][1]["at_limit"]),
                         ({"stop": "turn limit", "again": True}, r.history[-1]["content"], True))

    def test_the_second_request_is_made_only_when_the_first_gave_no_answer(self):
        def last(reply, rests, outcomes=()):
            model = self.CanFinish(["No code.", reply], rests)
            return rlm.run("Q?", "c", model, box=FakeBox(list(outcomes)), max_turns=1, answer_at_limit=True), model
        # an answer in plain words, or one that a block submits: nothing more is asked
        r, model = last("It is B.", ["never asked"])
        self.assertEqual((r.answer, model.begun), ("It is B.", []))
        r, model = last(block("answer['ready'] = True"), ["never asked"], [ExecResult(final_answer="B")])
        self.assertEqual((r.answer, model.begun), ("B", []))
        # a block that fails, a reply cut off inside its block, an empty reply: asked again
        r, model = last(block("answer['content'] = f'{x[\"}'"), ['B"\nanswer["ready"] = True\n```'],
                        [ExecResult(stderr="SyntaxError: f-string: expecting '}'")])
        self.assertEqual((r.answer, r.at_limit, len(model.begun)), ("B", True, 1))
        r, model = last("Here.\n\n```repl\nanswer['content'] = 'B'\nansw", ['B"'])
        self.assertEqual((r.answer, len(model.begun)), ("B", 1))
        r, model = last("", ['B"\n```'])
        self.assertEqual((r.answer, len(model.begun), r.history[-3]["content"], r.history[-2]["content"]),
                         ("B", 1, "That was the last turn. " + rlm.AT_LIMIT_ASK, rlm.AT_LIMIT_AGAIN))
        # the second reply holds nothing, or the request fails: the run ends without an answer, as before
        for rest in ('"\nanswer["ready"] = True\n```', ""):
            r, model = last(block("print(look_again())"), [rest], [ExecResult(stdout="still looking\n")])
            self.assertEqual((r.answer, r.at_limit, r.error, r.stop), (None, False, None, "turn limit"))
        r, model = last(block("print(look_again())"), [RuntimeError("server gone")], [ExecResult(stdout="still looking\n")])
        self.assertEqual((r.answer, r.error), (None, "the request for a best answer failed: server gone"))
        r, model = last(block("print(look_again())"), [KeyboardInterrupt()], [ExecResult(stdout="still looking\n")])
        self.assertEqual((r.answer, r.stop), (None, "interrupted"))
        # the box has stopped in the first reply's block: the second request needs no box
        def die(box):
            box.dead = True
            raise BoxError("worker gone")
        r, model = last(block("while True: pass"), ['B, most likely"\n```'], [die])
        self.assertEqual((r.answer, r.at_limit), ("B, most likely", True))

    def test_the_answer_in_a_reply_that_was_begun(self):
        for rest, answer in (
                ('WBK48213Z"\nanswer["ready"] = True\n```', "WBK48213Z"),
                ('  Dad takes her.  "  \nanswer["ready"] = True\n```\n', "Dad takes her."),
                ('Elif said \\"ikinci denemede\\""\nanswer["ready"] = True\n```', 'Elif said "ikinci denemede"'),
                ('Elif said "ikinci denemede", so the second"\nanswer["ready"] = True\n```',       # quotes left as they are
                 'Elif said "ikinci denemede", so the second'),
                ('12 January\\n16 February"\n```', "12 January\n16 February"),                 # \n as the model wrote it
                ('12 January\n16 February"\nanswer["ready"] = True', "12 January\n16 February"),    # a string over two lines
                ('12 January, 16 February and', "12 January, 16 February and"),                   # the reply ran out
                ('B, I think\n```\nThat is all.', "B, I think"),                                   # never closed
                ('B" + more\nanswer["ready"] = True\n```', 'B" + more'),
                ('"\nanswer["ready"] = True\n```', None), ("", None), ('   "', None)):
            self.assertEqual(rlm.begun_answer(rest), answer, rest)

    TOO_LONG = ('/completion failed with HTTP 400: {"error":{"code":400,"message":"request (27784 tokens) exceeds the '
                'available context size (24576 tokens), try increasing it","type":"exceed_context_size_error"}}')

    def test_a_request_at_a_limit_that_is_too_long_is_made_again_with_the_newest_output_cut(self):
        class Short(Scripted):
            """Refuses the request at a limit until the conversation has at most `fits` characters."""
            fits, refused = 30_000, 0

            def final(self, messages):
                if sum(len(m["content"]) for m in messages) > self.fits:
                    self.refused += 1
                    raise RuntimeError(Loop.TOO_LONG)
                self.finals = [dict(m) for m in messages]
                return {"text": "It is B."}

        seen = []
        box = FakeBox([ExecResult(stdout="a" * 9_000 + "\n"), ExecResult(stdout="b" * 30_000 + "\n", locals_keys=["answer"])])
        model = Short([block("print(first)"), block("print(second)")])
        r = rlm.run("Q?", "c", model, box=box, max_turns=2, answer_at_limit=True, on_event=lambda kind, d: seen.append(kind))
        self.assertEqual((r.answer, r.at_limit, r.error, model.refused), ("It is B.", True, None, 1))
        # the newest output lost its end, and says so as the harness does; nothing before it was touched
        cut = r.history[7]["content"]
        self.assertTrue(cut.startswith("REPL output:\n\n" + "b" * 1000), cut[:40])
        self.assertRegex(cut, r"b\.\.\. \+ \[(\d+) chars\.\.\.\]$")
        left, gone = cut.index("... + ["), int(re.search(r"\[(\d+) chars", cut).group(1))
        whole = rlm.format_repl_outputs([{"stdout": "b" * 30_000 + "\n", "locals_keys": ["answer"]}], None)[0]["content"]
        self.assertEqual(left + gone, len(whole))            # the mark counts what the harness had cut before as well
        self.assertEqual(r.history[4]["content"], "REPL output:\n\n" + "a" * 9_000 + "\n")
        self.assertEqual(model.finals, r.history[:9])                 # what the model was given is what is kept
        self.assertEqual(seen.count("cut"), 1)
        # as much went as the server's numbers ask for, and some room on top: 27784 tokens asked, 24576 there
        total = sum(len(m["content"]) for m in r.history[:9])
        self.assertLess(total, 30_000 * 24576 / 27784)

    def test_without_numbers_from_the_server_half_of_the_output_goes_each_time(self):
        history = [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": block("print(x)")},
                   {"role": "user", "content": "REPL output:\n\n" + "x" * 10_000}, {"role": "user", "content": "Turn 2/12:"}]
        error = RuntimeError("the request exceeds the available context size")
        self.assertTrue(rlm.make_room(history, error))
        self.assertEqual(history[2]["content"], "REPL output:\n\n" + "x" * 4_993 + "... + [5007 chars...]")
        self.assertTrue(rlm.make_room(history, error))
        self.assertEqual(history[2]["content"], "REPL output:\n\n" + "x" * 2_490 + "... + [7510 chars...]")
        self.assertEqual([m["content"] for m in history[:2] + history[3:]], ["Q?", block("print(x)"), "Turn 2/12:"])
        # an output is not cut below a few hundred characters; then an older one is cut, and then there is nothing left
        history = [{"role": "user", "content": "REPL output:\n\n" + "o" * 2_000}, {"role": "assistant", "content": "..."},
                   {"role": "user", "content": "REPL output:\n\n" + "n" * 500}]
        self.assertTrue(rlm.make_room(history, error))
        self.assertEqual((len(history[0]["content"]), history[2]["content"]),
                         (2_014, "REPL output:\n\n" + "n" * 386 + "... + [114 chars...]"))        # the newest one first
        cuts = 1
        while rlm.make_room(history, error):
            cuts += 1
        self.assertEqual(cuts, 4)
        self.assertEqual((history[0]["content"], history[2]["content"]),
                         ("REPL output:\n\n" + "o" * 386 + "... + [1614 chars...]",
                          "REPL output:\n\n" + "n" * 386 + "... + [114 chars...]"))
        self.assertEqual(rlm.SHORTEST_OUTPUT, 400)
        numbers = RuntimeError(self.TOO_LONG)
        self.assertFalse(rlm.make_room([{"role": "user", "content": "Q?" * 9_000}], numbers))      # a question is never cut

    def test_a_request_that_never_fits_ends_the_run_without_an_answer(self):
        class Never(Scripted):
            asked = 0

            def final(self, messages):
                self.asked += 1
                raise RuntimeError(Loop.TOO_LONG)
        box = FakeBox([ExecResult(stdout="a" * 9_000 + "\n")])
        model = Never([block("print(first)")])
        r = rlm.run("Q?", "c", model, box=box, max_turns=1, answer_at_limit=True)
        self.assertEqual((r.answer, r.at_limit, r.stop), (None, False, "turn limit"))
        self.assertEqual(r.error, "the request for a best answer failed: " + self.TOO_LONG)
        self.assertEqual(model.asked, rlm.FITTING_TRIES + 1)          # it is not tried for ever
        self.assertLess(len(r.history[4]["content"]), 9_000)

    def test_a_run_on_a_project_is_told_its_functions_and_brings_back_what_the_copy_looks_like(self):
        box = LocalBox()
        box.start()
        self.addCleanup(box.close)
        model = Scripted([block("print(run_tests()[:40])"),
                          block("print(replace_in_file('calc.py', 'return a - b', 'return a + b'))\nprint(run_tests()[:40])"),
                          block("answer['content'] = 'add() subtracted; it adds now'\nanswer['ready'] = True")])
        r = rlm.run("Make the test pass.", "the files as one text", model, box=box,
                    project={"files": PROJECT, "test_command": UNITTEST})
        self.assertEqual((r.answer, r.stop, r.turns), ("add() subtracted; it adds now", "answered", 3))
        self.assertEqual(r.changes, {"changed": {"calc.py": PROJECT["calc.py"].replace("a - b", "a + b")}, "added": {},
                                     "deleted": [], "skipped": [], "refused": []})
        self.assertIn("exit code 1: NOT every test passed", r.history[4]["content"])
        self.assertIn("changed 1 place in calc.py\nexit code 0: every test passed", r.history[7]["content"])
        self.assertEqual(r.box["project"], {"count": 3, "test_command": UNITTEST})
        # the system prompt lists the functions where the harness lists custom tools, and nothing else changes
        system = r.history[0]["content"]
        self.assertIn("inside a ```repl``` block.\n\n6. Custom tools and data available in the REPL:\n"
                      "- `list_files`: list_files(): the paths of the project's files", system)
        for name, text in rlm.PROJECT_TOOLS.items():
            self.assertIn(f"- `{name}`: {text}\n", system)
            self.assertTrue(text.startswith(name + "("))
        self.assertEqual(system.replace(rlm.tools_section(rlm.listed_tools(None, True)), ""), rlm.SYSTEM_PROMPT)
        self.assertEqual(rlm.first_messages("Q?", "abc", 12)[0]["content"], rlm.SYSTEM_PROMPT)       # no project: as ever

    def test_what_the_copy_looks_like_is_kept_however_the_run_ends(self):
        project = {"files": PROJECT, "test_command": UNITTEST}
        write = block("print(write_file('extra.py', 'X = 1\\n'))")
        for replies, turns, stop in (([write], 1, "turn limit"), ([write, RuntimeError("server gone")], 12, "model error"),
                                     ([write, KeyboardInterrupt()], 12, "interrupted")):
            box = LocalBox()
            box.start()
            self.addCleanup(box.close)
            r = rlm.run("Add a file.", "text", Scripted(replies), box=box, max_turns=turns, project=project)
            self.assertEqual((r.stop, r.answer, r.changes["added"]), (stop, None, {"extra.py": "X = 1\n"}), stop)

        def die(box):
            box.dead = True
            raise BoxError("Request exec exceeded parent watchdog (360s); worker SIGKILLed.")
        r = rlm.run("Q?", "c", Scripted([block("while True: pass")]), box=FakeBox([die]), project=project)
        self.assertEqual((r.stop, r.changes), ("box stopped", None))                # nobody left to ask
        r = rlm.run("Q?", "c", Scripted([block("answer['ready'] = True")]), box=FakeBox([ExecResult(final_answer="x")]))
        self.assertIsNone(r.changes)                                                # and no project, no changes

    def test_an_extra_tool_cannot_take_the_name_of_one_of_the_projects_functions(self):
        tools = {"read_file": {"tool": len, "description": "another read_file"}}
        with self.assertRaises(ValueError):
            rlm.run("Q?", "c", Scripted([]), box=FakeBox([]), tools=tools, project={"files": PROJECT})
        box = FakeBox([ExecResult(final_answer="x")])
        r = rlm.run("Q?", "c", Scripted([block("answer['ready'] = True")]), box=box, tools=tools)   # free without one
        self.assertEqual((r.answer, box.tools), ("x", ["read_file"]))
        # with both, the project's functions are listed first and the run's own tools after them
        box = FakeBox([ExecResult(final_answer="x")])
        r = rlm.run("Q?", "c", Scripted([block("answer['ready'] = True")]), box=box,
                    tools={"unlock": {"tool": len, "description": "unlock(answer): checks it."}}, project={"files": PROJECT})
        self.assertIn("run_tests(): run the project's tests and return the exit code and the end of their output. Run it "
                      "after a change, and `print` what it returns.\n- `unlock`: unlock(answer): checks it.\n",
                      r.history[0]["content"])
        self.assertEqual((box.files, r.changes["added"]), (PROJECT, {"made-up.py": "by the stand-in"}))

    def test_a_run_that_keeps_repeating_itself_can_be_stopped_early(self):
        same = block("index = build(context)\nprint(len(index))")
        nearly = block("index = build(context)\nprint(len(index) )")
        box = FakeBox([ExecResult(stdout="0\n")] * 6)
        r = rlm.run("Q?", "c", Scripted([same, nearly, same, same, same, same]), box=box, stop_on_repeats=2)
        self.assertEqual((r.stop, r.turns, r.answer), ("repeating", 3, None))
        box = FakeBox([ExecResult(stdout="0\n")] * 3)
        r = rlm.run("Q?", "c", Scripted([same, same, same]), box=box, max_turns=3)      # off unless asked for
        self.assertEqual((r.stop, r.turns), ("turn limit", 3))
        box = FakeBox([ExecResult(stdout="0\n"), ExecResult(stdout="0\n"), ExecResult(final_answer="x")])
        r = rlm.run("Q?", "c", Scripted([same, same, same]), box=box, stop_on_repeats=2)
        self.assertEqual((r.stop, r.answer), ("answered", "x"))                           # an answer still counts
        self.assertFalse(rlm.nearly_the_same("print(1)", "a completely different reply about something else"))

    def test_ctrl_c_ends_the_run_and_returns_what_there_is(self):
        def interrupt(box):
            raise KeyboardInterrupt
        box = FakeBox([ExecResult(stdout="1\n"), interrupt])
        r = rlm.run("Q?", "c", Scripted([block("print(1)"), block("slow()"), "never asked"]), box=box)
        self.assertEqual((r.stop, r.turns, r.answer), ("interrupted", 2, None))
        self.assertEqual(r.history[4]["content"], "REPL output:\n\n1\n")
        r = rlm.run("Q?", "c", Scripted([KeyboardInterrupt()]), box=FakeBox([]))
        self.assertEqual((r.stop, r.turns), ("interrupted", 0))

    def test_sub_calls_are_answered_by_the_model_and_counted(self):
        def use_tools(box):
            one = box.on_llm(["p1"], False)
            many = box.on_llm(["p2", "p3"], True)
            return ExecResult(stdout=f"{one} {many}\n", final_answer="done")
        r = rlm.run("Q?", "c", Scripted([block("go()")]), box=FakeBox([use_tools]))
        self.assertIn("{'response': 'sub:p1'} {'responses': ['sub:p2', 'sub:p3']}", r.history[-1]["content"])
        self.assertEqual((r.sub_calls, len(r.sub_log), len([c for c in r.calls if not c["root"]])), (3, 3, 3))

    def test_the_sub_call_budget_and_its_wording(self):
        calls = rlm.SubCalls(Scripted([]), cap=3)
        self.assertEqual(calls(["a", "b"], True), {"responses": ["sub:a", "sub:b"]})
        self.assertEqual(calls(["c", "d"], True), {"error": (
            "sub-call budget would be exceeded by this batched call: used=2, batch_size=2, cap=3. No sub-LM calls were "
            "dispatched. Filter the prompts list in Python first (e.g. regex over `context`, then llm_query_batched on "
            "the ~20 survivors).")})
        self.assertEqual(calls(["c"], False), {"response": "sub:c"})
        self.assertEqual(calls(["e"], False), {"error": (
            "sub-call budget exhausted (3/3). Filter your work in Python first; then issue targeted llm_query / "
            "llm_query_batched calls on the survivors.")})

    def test_a_failed_sub_call(self):
        broken = Scripted([], sub=lambda p: RuntimeError("the request exceeds the available context size") if p == "big"
                          else RuntimeError("server hiccup") if p == "bad" else "fine")
        calls = rlm.SubCalls(broken, cap=80)
        self.assertEqual(calls(["big"], False), {"error": "the request exceeds the available context size",
                                                  "too_large": True})
        self.assertEqual(calls(["bad"], False), {"error": "server hiccup", "too_large": False})
        self.assertEqual(calls(["ok", "bad"], True), {"responses": ["fine", "Error: server hiccup"]})
        self.assertEqual(calls.used, 1)          # only calls that worked count against the budget


DOCKER_READY, DOCKER_WHY = (False, "")
try:
    DOCKER_READY, DOCKER_WHY = lockdown.ready()
except Exception as e:  # noqa: BLE001
    DOCKER_WHY = str(e)


@unittest.skipUnless(DOCKER_READY, f"needs Docker: {DOCKER_WHY}")
class InDocker(unittest.TestCase):
    def test_the_quick_guardrail_test_passes(self):
        failed = [(c.name, c.detail) for c in selftest.run(thorough=False) if not c.ok]
        self.assertEqual(failed, [])

    def test_code_runs_in_the_box_and_cannot_reach_out(self):
        with Box(lambda prompts, batched: {"response": "pong"}) as box:
            box.load_context("doc")
            r = box.execute(
                "import os, socket\nprint(os.getuid(), os.getcwd(), os.path.exists('/Users'), llm_query('ping'))\n"
                "try:\n    socket.create_connection(('1.1.1.1', 443), timeout=2)\nexcept OSError as e:\n"
                "    print(type(e).__name__)\n"
                "try:\n    open('/etc/x', 'w')\nexcept OSError as e:\n    print(type(e).__name__)\n"
                "import numpy\nprint(int(numpy.arange(4).sum()))")
            self.assertEqual(r.stdout, "65534 /work False pong\nPermissionError\nOSError\n6\n")
            name = box.name
        self.assertEqual(lockdown.boxes_present([name]), [])

    def test_clean_up_removes_only_boxes_whose_program_is_gone(self):
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        def start(owner):
            flags = [f if not f.startswith(lockdown.OWNER_LABEL) else f"{lockdown.OWNER_LABEL}={owner}"
                     for f in lockdown.run_args(f"bonsai-box-test-owner{owner}")]
            return subprocess.Popen(flags + lockdown.python_command("import time; time.sleep(60)", "/tmp/s.py"),
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        orphan, live = start(gone.pid), start(os.getpid())
        names = [f"bonsai-box-test-owner{gone.pid}", f"bonsai-box-test-owner{os.getpid()}"]
        try:
            deadline = time.monotonic() + 20
            while len(lockdown.boxes_present(names, wait_s=0)) < 2 and time.monotonic() < deadline:
                time.sleep(0.2)
            self.assertGreaterEqual(lockdown.remove_strays(), 1)
            self.assertEqual(lockdown.boxes_present(names, wait_s=3), [names[1]])     # the live one is untouched
        finally:
            lockdown.run(["rm", "-f", *names])
            orphan.wait(timeout=20)
            live.wait(timeout=20)

    def test_a_failed_guardrail_test_keeps_code_out(self):
        saved, selftest._passed_at = selftest._passed_at, 0.0
        real = selftest.run
        selftest.run = lambda **kw: [selftest.Check("no network", False, "pretend it failed")]
        try:
            with self.assertRaises(selftest.GuardrailError):
                Box().start()
        finally:
            selftest.run, selftest._passed_at = real, saved


if __name__ == "__main__":
    unittest.main()
