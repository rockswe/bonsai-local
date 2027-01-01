"""Tests for running this project's own loop in a rented container: the process box
(train/cloudbox.py) and the plain helpers of the Modal jobs that use it (train/modal_app.py).

Nothing is sent to Modal. The process box refuses to work on this machine, so the tests that start
one first make this process look like a rented container; the code they run in it is the snippets
in this file, never a model's.
"""

import json
import os
import sys
import tempfile
import time
import tomllib
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cloudbox  # noqa: E402
from test_box import PROJECT, UNITTEST, Scripted, block  # noqa: E402
from test_train import load_modal_app  # noqa: E402

from bonsai import rlm  # noqa: E402
from bonsai.box import lockdown, selftest  # noqa: E402
from bonsai.box.box import Box  # noqa: E402


def rented():
    """Makes this process pass for a rented container, for the length of a `with`."""
    return mock.patch.object(cloudbox, "in_rented_container", lambda: True)


class OnlyInARentedContainer(unittest.TestCase):
    def test_what_counts_as_one(self):
        with mock.patch.dict(os.environ, {"MODAL_IS_REMOTE": "1"}), mock.patch.object(cloudbox.sys, "platform", "linux"):
            self.assertTrue(cloudbox.in_rented_container())
        with mock.patch.dict(os.environ, {"MODAL_IS_REMOTE": "1"}), mock.patch.object(cloudbox.sys, "platform", "darwin"):
            self.assertFalse(cloudbox.in_rented_container())          # Modal's name alone, on a Mac: no
        with mock.patch.dict(os.environ), mock.patch.object(cloudbox.sys, "platform", "linux"):
            os.environ.pop("MODAL_IS_REMOTE", None)
            self.assertFalse(cloudbox.in_rented_container())          # Linux alone: no

    def test_on_this_machine_no_process_box_starts_and_nothing_is_swapped(self):
        self.assertFalse(cloudbox.in_rented_container())
        box = cloudbox.ProcessBox()
        with self.assertRaises(lockdown.DockerError) as refused:
            box.start()
        self.assertIn("for a rented container only", str(refused.exception))
        self.assertIsNone(box._proc)
        before = (rlm.Box, lockdown.ready, lockdown.versions, lockdown.remove_strays, selftest.ensure, selftest.run)
        with self.assertRaises(RuntimeError):
            cloudbox.install()
        self.assertEqual((rlm.Box, lockdown.ready, lockdown.versions, lockdown.remove_strays, selftest.ensure,
                          selftest.run), before)
        self.assertIs(rlm.Box, Box)
        model = Scripted(["never asked"])                             # and a box that never started runs nothing
        r = rlm.run("Q?", "doc", model, box=box)
        self.assertEqual((r.stop, r.turns, model.seen), ("box stopped", 0, []))


class TheProcessBox(unittest.TestCase):
    def test_a_session_runs_with_little_of_the_job_around_it(self):
        asked = []

        def answer(prompts, batched):
            asked.append(prompts)
            return {"response": "pong"}
        with rented(), mock.patch.dict(os.environ, {"JOB_SECRET": "not for the session"}):
            box = cloudbox.ProcessBox(answer)
            self.addCleanup(box.close)
            info = box.start()
            box.load_context("line one\nline two\n")
            r = box.execute("import os\nprint(sorted(k for k in os.environ if k in ('BONSAI_BOX', 'HOME', 'PATH', 'TMPDIR', "
                            "'JOB_SECRET', 'MODAL_IS_REMOTE')))\nprint(os.path.samefile(os.environ['HOME'], os.getcwd()), "
                            "os.environ['HOME'] == os.environ['TMPDIR'])\n"
                            "print(len(context), llm_query('ping'))")
            scratch = info["scratch"]
            self.assertEqual(r.stdout, "['BONSAI_BOX', 'HOME', 'PATH', 'TMPDIR']\nTrue True\n18 pong\n")
            self.assertEqual(asked, [["ping"]])
            self.assertTrue(os.path.basename(scratch).startswith("bonsai-box-"))
            self.assertTrue(os.path.isdir(scratch))
            # the limits are the Docker box's own numbers
            settings = box._settings()
            self.assertEqual((settings["memory_mb"], settings["cpu_seconds"], settings["exec_timeout_s"]), (1382, 3600, 180.0))
            self.assertIn(info["mem_cap_mb"], (0, 1382.0))            # 0 where this system cannot set that limit
            box.close()
            self.assertFalse(os.path.exists(scratch))                 # the scratch folder goes with the session
            self.assertTrue(box.dead)

    def test_a_project_is_a_copy_in_its_scratch_folder_and_the_tests_run_there(self):
        with rented():
            box = cloudbox.ProcessBox()
            self.addCleanup(box.close)
            scratch = box.start()["scratch"]
            box.load_files(PROJECT, UNITTEST)
            r = box.execute(f"import os\nprint(os.path.samefile(os.getcwd(), os.path.join({scratch!r}, 'project')))\n"
                            "print(run_tests()[:34])\nprint(replace_in_file('calc.py', 'return a - b', 'return a + b'))\n"
                            "print(run_tests()[:30])")
            self.assertEqual(r.stdout, "True\nexit code 1: NOT every test passed\nchanged 1 place in calc.py\n"
                                       "exit code 0: every test passed\n")
            changes = box.changes()
            self.assertEqual((changes["changed"], changes["added"], changes["deleted"]),
                             ({"calc.py": PROJECT["calc.py"].replace("a - b", "a + b")}, {}, []))
            box.close()
            self.assertFalse(os.path.exists(scratch))                 # the copy goes with the session

    def test_the_loop_runs_through_it_unchanged(self):
        with rented():
            box = cloudbox.ProcessBox()
            box.start()
            self.addCleanup(box.close)
            model = Scripted([block("n = len(context.split())\nprint(n)"),
                              block("answer['content'] = 'words: %d' % n\nanswer['ready'] = True")])
            r = rlm.run("How many words?", "one two three four", model, box=box)
        self.assertEqual((r.answer, r.stop, r.turns), ("words: 4", "answered", 2))
        self.assertEqual(r.history[4]["content"], "REPL output:\n\n4\n\n\nREPL variables: ['answer', 'context_0', "
                                                  "'context', 'n']\n")

    def test_install_swaps_the_docker_box_for_it_everywhere_it_is_asked_for(self):
        for owner, name in ((rlm, "Box"), (lockdown, "ready"), (lockdown, "versions"), (lockdown, "remove_strays"),
                            (lockdown, "CHECKING"), (lockdown, "CHECKED"), (selftest, "ensure"), (selftest, "run")):
            self.addCleanup(setattr, owner, name, getattr(owner, name))
        with rented():
            cloudbox.install()
            self.assertIs(rlm.Box, cloudbox.ProcessBox)
            self.assertEqual((lockdown.ready(), lockdown.versions(), lockdown.remove_strays()),
                             ((True, ""), "no Docker: the box is a process in a rented container", 0))
            self.assertEqual((selftest.ensure(), selftest.run(thorough=False)), (None, []))
            self.assertNotIn("locked down", lockdown.CHECKING + lockdown.CHECKED)      # a run says what is true there
            # a plain rlm.run now starts a process box of its own and removes it afterwards
            r = rlm.run("Q?", "doc", Scripted([block("answer['content'] = context.upper()\nanswer['ready'] = True")]))
        self.assertEqual((r.answer, r.stop), ("DOC", "answered"))


class TheModalJobs(unittest.TestCase):
    """The plain parts of the jobs in train/modal_app.py that run this loop; `modal` itself is a stand-in."""

    def setUp(self):
        self.app = load_modal_app()

    def test_the_settings_file_a_container_gets_is_one_bonsai_reads(self):
        text = self.app.loop_config("model.gguf", "adapter.gguf", {"context": 49152, "answer_at_limit": False,
                                                                   "sub_call_size": "paper"})
        self.assertEqual(tomllib.loads(text), {
            "model": {"path": "/models/gguf/model.gguf", "adapter": "/models/gguf/adapter.gguf"},
            "ask": {"context": 49152, "answer_at_limit": False, "sub_call_size": "paper"}})
        self.assertEqual(tomllib.loads(self.app.loop_config("model.gguf", "")), {
            "model": {"path": "/models/gguf/model.gguf", "adapter": ""}})          # the plain model
        from bonsai import config
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"BONSAI_HOME": home}):
            with open(os.path.join(home, "config.toml"), "w") as f:
                f.write(text)
            cfg = config.load()
        self.assertEqual((cfg["model"]["adapter"], cfg["ask"]["context"], cfg["ask"]["answer_at_limit"],
                          cfg["ask"]["sub_call_size"]), ("/models/gguf/adapter.gguf", 49152, False, "paper"))
        self.assertEqual((cfg["ask"]["max_turns"], cfg["ask"]["max_minutes"]), (12, 20))     # the rest stays bonsai's own

    def test_everything_the_image_takes_from_this_machine_is_there(self):
        class Recorder:
            def __init__(self):
                self.added = {}

            def add_local_dir(self, local, remote, **kw):
                self.added[remote] = local
                return self
            add_local_file = add_local_dir
        image = Recorder()
        self.assertIs(self.app.with_project(image), image)
        for remote, local in image.added.items():
            self.assertTrue(os.path.exists(local), local)
        self.assertEqual(sorted(image.added), [
            "/root/project/bonsai", "/root/project/measure/ask_set.py", "/root/project/measure/box_check.py",
            "/root/project/measure/code_set.py", "/root/project/measure/questions", "/root/project/measure/tasks",
            "/root/project/train/cloudbox.py", "/root/project/train/report.py",
            "/root/project/train/results/q4-sft-a-e3-s54"])
        self.assertTrue(os.path.isfile(os.path.join(image.added["/root/project/measure/tasks"], "code", "rename", "task.txt")))
        # the folder the questions are about is the package itself, so the copy in the image must be the whole of it
        self.assertTrue(os.path.samefile(image.added["/root/project/bonsai"], os.path.join(ROOT, "bonsai")))

    def test_a_job_leaves_one_line_about_itself_in_the_runs_folder(self):
        with tempfile.TemporaryDirectory() as d:
            self.app.record_loop_run(d, {"job": "folder_questions", "answer_at_limit": True}, time.monotonic() - 5,
                                     cases="adapter", exit_code=0)
            with open(os.path.join(d, "run_info.jsonl")) as f:
                line = json.loads(f.read())
            self.assertEqual((line["job"], line["answer_at_limit"], line["cases"], line["exit_code"]),
                             ("folder_questions", True, "adapter", 0))
            self.assertGreaterEqual(line["total_s"], 5)
            # a second job under the same name must have been asked for the same thing
            self.app.same_settings_as_before(d, {"job": "folder_questions", "answer_at_limit": True})
            with self.assertRaises(ValueError):
                self.app.same_settings_as_before(d, {"job": "folder_questions", "answer_at_limit": False})


class Summing(unittest.TestCase):
    """measure/loop_report.py: runs made with the same settings are put together."""

    def test_repeats_of_one_setting_add_up_and_answers_given_at_a_limit_are_counted_apart(self):
        sys.path.insert(0, os.path.join(ROOT, "measure"))
        import loop_report

        def row(case, correct, stop="answered", at_limit=False, asked=True, size=20480, answered=True):
            return {"case": case, "id": "q", "answered": answered, "correct": correct, "stop": stop, "at_limit": at_limit,
                    "answer_at_limit": asked, "sub_call_tokens": size, "turns": 6, "seconds": 20.0}
        with tempfile.TemporaryDirectory() as d:
            for name, rows in (("now-r1", [row("adapter", True), row("adapter", True, "turn limit", True),
                                           row("plain", False, "turn limit", False, answered=False)]),
                               ("now-r2", [row("adapter", False, "time limit", True)]),
                               ("before-r1", [row("adapter", False, "turn limit", asked=False, size=None, answered=False)])):
                os.makedirs(os.path.join(d, name))
                with open(os.path.join(d, name, "ask_set.json"), "w") as f:
                    json.dump({"rows": rows}, f)
            with open(os.path.join(d, "now-r1", "box_check-all.json"), "w") as f:
                json.dump({"answer_at_limit": True, "sub_call_size": "real", "rows": [
                    {"idx": 1, "reward": 1.0, "answer": "A", "stop": "answered", "at_limit": False, "seconds": 30.0,
                     "modal": {"reward": 1.0}},
                    {"idx": 2, "reward": 0.0, "answer": "B", "stop": "turn limit", "at_limit": True, "seconds": 50.0,
                     "modal": {"reward": 1.0}}]}, f)
            paths = loop_report.files_of([os.path.join(d, n) for n in ("now-r1", "now-r2", "before-r1")])
            self.assertEqual(len(paths), 4)
            folder = loop_report.folder_table(loop_report.folder_rows(paths)).splitlines()
            items = loop_report.item_table(loop_report.item_rows(paths)).splitlines()
        cells = {tuple(line.split()[:10]): line.split()[10:] for line in folder[1:]}
        # settings, case: runs, answered, right, asked at a limit, answered there, right there, turns, seconds
        now = ("answer", "at", "a", "limit", "on,", "sub-call", "size", "real")
        self.assertEqual(cells[(*now, "adapter", "3")], ["3", "2", "2", "2", "1", "6.0", "20"])
        self.assertEqual(cells[(*now, "plain", "1")], ["0", "0", "1", "0", "0", "6.0", "20"])
        self.assertEqual(len(folder), 4)                               # the run made before is a line of its own
        self.assertIn("off, sub-call size paper", folder[1])
        self.assertEqual(items[1].split()[-8:], ["2", "50.0", "100.0", "2", "1", "0", "0", "40"])

    def test_coding_tasks_are_counted_by_case_and_by_task(self):
        sys.path.insert(0, os.path.join(ROOT, "measure"))
        import loop_report

        def row(task, passed, case="plain", stop="answered", touched=()):
            return {"case": case, "id": task, "passed": passed, "touched_tests": list(touched), "stop": stop, "turns": 4,
                    "seconds": 30.0}
        with tempfile.TemporaryDirectory() as d:
            for name, options, rows in (
                    ("code-r1", ["--fast"], [row("rename", True), row("slug", False, stop="turn limit")]),
                    ("code-r2", ["--fast"], [row("rename", True), row("slug", True, touched=["test_text.py"]),
                                             row("rename", False, case="adapter")]),
                    ("code-long", ["--turns", "40", "--fast"], [row("rename", False)])):
                os.makedirs(os.path.join(d, name))
                with open(os.path.join(d, name, "code_set.json"), "w") as f:
                    json.dump({"options": options, "rows": rows}, f)
            with open(os.path.join(d, "code-r1", "ask_set.json"), "w") as f:
                json.dump({"rows": [{"case": "plain", "id": "q", "answered": True, "correct": True, "stop": "answered",
                                     "turns": 3, "seconds": 9.0}]}, f)
            paths = loop_report.files_of([os.path.join(d, n) for n in ("code-r1", "code-r2", "code-long")])
            self.assertEqual(len(paths), 4)
            self.assertEqual(len(loop_report.folder_rows(paths)), 1)       # each kind of file is read as what it is
            self.assertEqual(loop_report.item_rows(paths), [])
            table = loop_report.code_table(loop_report.code_rows(paths)).splitlines()
        # options, case: runs, done, touched tests, finished, turns, seconds
        self.assertEqual([line.split() for line in table[1:4]], [
            ["--fast", "adapter", "1", "0", "0", "1", "4.0", "30"],
            ["--fast", "plain", "4", "3", "1", "3", "4.0", "30"],
            ["--turns", "40", "--fast", "plain", "1", "0", "0", "1", "4.0", "30"]])
        self.assertEqual(table[4], "")
        self.assertEqual(table[6].split(), ["rename", "0", "of", "1", "2", "of", "2", "0", "of", "1"])
        self.assertEqual(table[7].split(), ["slug", "-", "1", "of", "2", "-"])


if __name__ == "__main__":
    unittest.main()
