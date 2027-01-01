"""Tests for `bonsai code`: the changes as a patch, writing them to the real folder, and whole runs;
and for measure/code_set.py, the set of small tasks that `bonsai code` is measured with.

The whole runs use a stand-in for the model and, in most tests, the box's session as a local process,
so they need no Docker; the last class does the same through a real box. The code the stand-in "writes"
is the snippets in this file.
"""

import contextlib
import io
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "measure"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import code_set  # noqa: E402
from test_ask import DOCKER_READY, AskCase, LocalBoxCase, StandInModel  # noqa: E402
from test_box import PROJECT, UNITTEST, block  # noqa: E402

from bonsai import coding, rlm  # noqa: E402
from bonsai.box import lockdown  # noqa: E402
from bonsai.terminal import Terminal  # noqa: E402

FIXED = PROJECT["calc.py"].replace("a - b", "a + b")


def write_tree(folder, files):
    for path, text in files.items():
        full = os.path.join(folder, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", newline="") as f:
            f.write(text)


def read_tree(folder):
    out = {}
    for here, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in names:
            full = os.path.join(here, name)
            with open(full, newline="") as f:
                out[os.path.relpath(full, folder)] = f.read()
    return out


class ThePatch(unittest.TestCase):
    ORIGINALS = {"calc.py": PROJECT["calc.py"], "docs/notes.md": "# calc\n\nAdds numbers.\n", "old.txt": "going\naway\n",
                 "no-newline.txt": "one\ntwo"}
    CHANGES = {"changed": {"calc.py": FIXED, "no-newline.txt": "one\n2\nthree"},
               "added": {"docs/new/more.md": "More.\n", "empty.txt": ""},
               "deleted": ["old.txt"], "skipped": [], "refused": []}

    def test_it_is_an_ordinary_patch_that_git_applies_to_the_same_result(self):
        diff = coding.diff_text(self.ORIGINALS, self.CHANGES)
        self.assertIn("diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n@@ -1,5 +1,5 @@\n def add(a, b):\n"
                      "-    return a - b\n+    return a + b\n", diff)
        self.assertIn("diff --git a/docs/new/more.md b/docs/new/more.md\nnew file mode 100644\n--- /dev/null\n"
                      "+++ b/docs/new/more.md\n@@ -0,0 +1 @@\n+More.\n", diff)
        self.assertIn("diff --git a/old.txt b/old.txt\ndeleted file mode 100644\n--- a/old.txt\n+++ /dev/null\n", diff)
        self.assertIn("-two\n\\ No newline at end of file\n+2\n+three\n\\ No newline at end of file\n", diff)
        self.assertEqual(coding.counted(diff), (4, 4))
        if not shutil.which("git"):
            self.skipTest("git is not installed")
        with tempfile.TemporaryDirectory() as d:
            write_tree(d, self.ORIGINALS)
            patch = os.path.join(d, "..", os.path.basename(d) + ".patch")
            self.addCleanup(lambda: os.path.exists(patch) and os.remove(patch))
            with open(patch, "w", newline="") as f:
                f.write(diff)
            done = subprocess.run(["git", "apply", os.path.abspath(patch)], cwd=d, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            wanted = {**self.ORIGINALS, **self.CHANGES["changed"], **self.CHANGES["added"]}
            del wanted["old.txt"]
            self.assertEqual(read_tree(d), wanted)

    def test_only_a_line_feed_ends_a_line_and_lines_are_counted_exactly(self):
        # a form feed, a line separator and a lone carriage return inside lines; Windows line ends; and lines
        # of SQL and of a diff, which in a patch look like its own headings
        originals = {"page.txt": "one\x0ctwo\r\nthree\u2028four\rfive\r\n",
                     "drop.sql": "-- drop it\nselect 1;\n", "old.diff": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n"}
        changes = {"changed": {"page.txt": "one\x0cTWO\r\nthree\u2028four\rfive\r\nsix\r\n",
                               "drop.sql": "select 1;\n++ odd but allowed\n"},
                   "added": {"new.diff": "diff --git a/y b/y\n--- a/y\n+++ b/y\n@@ -1 +1 @@\n-1\n+2\n"},
                   "deleted": ["old.diff"], "skipped": []}
        diff = coding.diff_text(originals, changes)
        self.assertIn("-one\x0ctwo\r\n+one\x0cTWO\r\n three\u2028four\rfive\r\n+six\r\n", diff)
        self.assertEqual(coding.by_file(diff), [("drop.sql", 1, 1), ("page.txt", 2, 1), ("new.diff", 6, 0),
                                                ("old.diff", 0, 3)])
        self.assertEqual(coding.counted(diff), (9, 5))
        if not shutil.which("git"):
            self.skipTest("git is not installed")
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as beside:
            write_tree(d, originals)
            with open(os.path.join(beside, "change.patch"), "w", newline="") as f:
                f.write(diff)
            done = subprocess.run(["git", "apply", os.path.join(beside, "change.patch")], cwd=d, capture_output=True,
                                  text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(read_tree(d), {**changes["changed"], **changes["added"]})

    def test_when_the_diff_is_cut_the_files_in_it_are_still_named(self):
        originals = {"calc.py": PROJECT["calc.py"]}
        changes = {"changed": {"calc.py": FIXED}, "added": {"long.txt": "".join(f"line {i}\n" for i in range(300)),
                                                            **{f"gen/f{i:03d}.txt": "x\n" for i in range(70)}},
                   "deleted": [], "skipped": [[f"big{i}.bin", "larger than 1 MB"] for i in range(25)]}
        out = io.StringIO()
        coding.show(Terminal(out), changes, coding.diff_text(originals, changes), [f"odd{i}" for i in range(30)])
        shown = out.getvalue().splitlines()
        self.assertEqual(shown[0], "Changes in the copy: 1 changed, 71 added (+371 -1 lines)")
        cut = shown.index("The files in the change:")
        self.assertEqual(cut, 122)                                        # the heading, 120 lines of the diff, the note
        self.assertRegex(shown[cut - 1], r"  \.\.\. \d+ more lines in the saved patch")
        self.assertEqual(shown[cut + 1:cut + 3], ["  changed calc.py (+1 -1)", "  added gen/f000.txt (+1 -0)"])
        self.assertEqual(shown[cut + 60:cut + 62], ["  added gen/f058.txt (+1 -0)", "  ... and 12 more files"])
        self.assertEqual(sum(line.startswith("  not taken over: ") for line in shown), 20)
        self.assertEqual(sum(line.startswith("  left out, not a change") for line in shown), 20)
        self.assertEqual(shown[-1], "  ... and more that was left out; the saved run lists 30")

    def test_only_what_the_run_could_have_changed_is_kept(self):
        said = {"changed": {"calc.py": FIXED, "never-sent.py": "x", ".git/config": "x"},
                "added": {"docs/notes.md": "it was there already", "fresh.py": "y", "../outside.py": "z"},
                "deleted": ["old.txt", "never-sent-either.py", ".env"], "skipped": [["big.bin", "larger than 1 MB"]],
                "refused": ["/etc/passwd"]}
        kept, odd = coding.known(said, self.ORIGINALS)
        self.assertEqual(kept, {"changed": {"calc.py": FIXED}, "added": {"fresh.py": "y"}, "deleted": ["old.txt"],
                                "skipped": [["big.bin", "larger than 1 MB"]]})
        self.assertEqual(sorted(odd), sorted(["/etc/passwd", "never-sent.py", ".git/config", "docs/notes.md",
                                              "../outside.py", "never-sent-either.py", ".env"]))
        self.assertTrue(coding.empty({"changed": {}, "added": {}, "deleted": []}))
        self.assertFalse(coding.empty(kept))


class WritingToTheRealFolder(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.folder = Path(self.dir.name).resolve() / "proj"
        self.originals = dict(ThePatch.ORIGINALS)
        write_tree(self.folder, self.originals)
        self.changes = {k: (dict(v) if isinstance(v, dict) else list(v)) for k, v in ThePatch.CHANGES.items()}

    def test_all_of_it_is_written_and_a_changed_file_keeps_its_permissions(self):
        os.chmod(self.folder / "calc.py", 0o755)
        done = coding.apply(self.folder, self.originals, self.changes)
        self.assertEqual(sorted(done), ["added docs/new/more.md", "added empty.txt", "changed calc.py",
                                        "changed no-newline.txt", "deleted old.txt"])
        wanted = {**self.originals, **self.changes["changed"], **self.changes["added"]}
        del wanted["old.txt"]
        self.assertEqual(read_tree(self.folder), wanted)
        self.assertEqual(stat.S_IMODE(os.stat(self.folder / "calc.py").st_mode), 0o755)
        self.assertEqual(stat.S_IMODE(os.stat(self.folder / "empty.txt").st_mode), 0o644)
        self.assertEqual([n for n in os.listdir(self.folder) if n.startswith(".bonsai-")], [])     # nothing left beside

    def test_a_file_that_changed_meanwhile_stops_everything(self):
        (self.folder / "no-newline.txt").write_text("the owner went on working here")
        before = read_tree(self.folder)
        self.assertEqual(coding.check(self.folder, self.originals, self.changes),
                         ["no-newline.txt was changed on disk after the run began"])
        with self.assertRaises(coding.Refused):
            coding.apply(self.folder, self.originals, self.changes)
        self.assertEqual(read_tree(self.folder), before)                  # not one of the other files was written
        os.remove(self.folder / "old.txt")                                # a file to delete that is gone already
        self.assertIn("old.txt was changed on disk after the run began", coding.check(self.folder, self.originals, self.changes))

    def test_a_write_that_fails_part_way_is_undone(self):
        os.chmod(self.folder / "calc.py", 0o755)
        os.chmod(self.folder / "old.txt", 0o640)
        before, real_write, real_unlink, calls = read_tree(self.folder), coding._write, Path.unlink, []

        def modes():
            return {name: stat.S_IMODE(os.stat(self.folder / name).st_mode) for name in ("calc.py", "old.txt")}

        def fourth_write_fails(target, text, mode=None):
            calls.append(target.name)
            if len(calls) == 4:
                raise OSError(28, "No space left on device")
            return real_write(target, text, mode)

        with mock.patch.object(coding, "_write", fourth_write_fails), self.assertRaises(coding.Refused) as refused:
            coding.apply(self.folder, self.originals, self.changes)
        self.assertEqual(calls, ["calc.py", "no-newline.txt", "more.md", "empty.txt", "no-newline.txt", "calc.py"])
        self.assertIn("could not write empty.txt: [Errno 28] No space left on device. The folder is as it was before.",
                      str(refused.exception))
        self.assertEqual((read_tree(self.folder), modes()), (before, {"calc.py": 0o755, "old.txt": 0o640}))
        self.assertFalse(os.path.exists(self.folder / "docs" / "new"))     # the folder made for a new file is gone again

        def old_txt_stays(path, *args, **kw):                              # everything written, then the delete fails
            if path.name == "old.txt":
                raise PermissionError(13, "Permission denied")
            return real_unlink(path, *args, **kw)

        with mock.patch.object(Path, "unlink", old_txt_stays), self.assertRaises(coding.Refused) as refused:
            coding.apply(self.folder, self.originals, self.changes)
        self.assertIn("could not write old.txt: [Errno 13] Permission denied. The folder is as it was before.",
                      str(refused.exception))
        self.assertEqual((read_tree(self.folder), modes()), (before, {"calc.py": 0o755, "old.txt": 0o640}))
        self.assertEqual([n for n in os.listdir(self.folder) if n.startswith(".bonsai-")], [])

        # a file that was deleted before the failure comes back with its text and its permissions
        gone = {"changed": {}, "added": {}, "deleted": ["old.txt", "calc.py"]}

        def calc_stays(path, *args, **kw):
            if path.name == "calc.py":
                raise PermissionError(13, "Permission denied")
            return real_unlink(path, *args, **kw)

        with mock.patch.object(Path, "unlink", calc_stays), self.assertRaises(coding.Refused):
            coding.apply(self.folder, self.originals, gone)
        self.assertEqual((read_tree(self.folder), modes()), (before, {"calc.py": 0o755, "old.txt": 0o640}))
        # and with nothing in the way the same change goes through
        self.assertEqual(len(coding.apply(self.folder, self.originals, self.changes)), 5)

    @unittest.skipIf(os.geteuid() == 0, "the administrator can write anywhere")
    def test_a_folder_that_cannot_be_written_to_is_seen_before_anything_is_written(self):
        os.chmod(self.folder / "docs", 0o555)
        self.addCleanup(os.chmod, self.folder / "docs", 0o755)
        before = read_tree(self.folder)
        self.assertEqual(coding.check(self.folder, self.originals, self.changes),
                         ["docs/new/more.md: its folder cannot be written to"])
        with self.assertRaises(coding.Refused):
            coding.apply(self.folder, self.originals, self.changes)
        self.assertEqual(read_tree(self.folder), before)

    def test_a_new_file_does_not_replace_one_that_has_appeared(self):
        (self.folder / "empty.txt").write_text("made by the owner in the meantime")
        self.assertEqual(coding.check(self.folder, self.originals, self.changes),
                         ["empty.txt is new in the change, but a file of that name is there now"])

    def test_nothing_is_written_through_a_link_or_outside_the_folder(self):
        outside = Path(self.dir.name) / "outside"
        outside.mkdir()
        (outside / "target.txt").write_text("the owner's other file")
        os.symlink(outside, self.folder / "linked")
        os.symlink(outside / "target.txt", self.folder / "link.txt")
        for changes, why in (
                ({"changed": {}, "added": {"linked/new.txt": "x"}, "deleted": []}, "linked is a link or not a folder"),
                ({"changed": {"link.txt": "x"}, "added": {}, "deleted": []}, "link.txt is a link"),
                ({"changed": {}, "added": {"../escaped.txt": "x"}, "deleted": []}, "not a plain path inside the folder"),
                ({"changed": {}, "added": {"/tmp/bonsai-abs.txt": "x"}, "deleted": []}, "not a plain path"),
                ({"changed": {}, "added": {".git/hooks/pre-commit": "x"}, "deleted": []}, "not a plain path"),
                ({"changed": {}, "added": {"calc.py/inside-a-file.txt": "x"}, "deleted": []}, "is a link or not a folder"),
                ({"changed": {"never-sent.py": "x"}, "added": {}, "deleted": []}, "was not among the files the run began with")):
            originals = {**self.originals, "link.txt": "the owner's other file"}
            problems = coding.check(self.folder, originals, changes)
            self.assertEqual(len(problems), 1, changes)
            self.assertIn(why, problems[0])
            with self.assertRaises(coding.Refused):
                coding.apply(self.folder, originals, changes)
        self.assertEqual(os.listdir(outside), ["target.txt"])
        self.assertEqual((outside / "target.txt").read_text(), "the owner's other file")
        self.assertFalse(os.path.exists(Path(self.dir.name) / "escaped.txt"))


class CodeCase(LocalBoxCase):
    """A project in a folder of its own, and `bonsai code` run on it with scripted replies."""

    LOOK = block("print(run_tests()[:60])")
    FIX = block("print(replace_in_file('calc.py', 'return a - b', 'return a + b'))\nprint(run_tests()[:60])")
    DONE = "Done.\n\n```repl\nanswer['content'] = 'add() subtracted; now it adds.'\nanswer['ready'] = True\n```"

    def setUp(self):
        super().setUp()
        self.project = os.path.join(self.home.name, "calc")
        write_tree(self.project, PROJECT)
        write_tree(self.project, {".env": "SECRET=1\n", ".git/config": "[core]\n"})
        self.before = read_tree(self.project)
        StandInModel.adapter_loaded = False
        self.test_option = ["--test", shlex.join(UNITTEST)]

    def run_code(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = coding.main(list(argv))
        return code, out.getvalue()

    def saved(self):
        folder = os.path.join(self.home.name, "changes")
        names = sorted(os.listdir(folder))
        with open(os.path.join(folder, [n for n in names if n.endswith(".json")][-1])) as f:
            return json.load(f), os.path.join(folder, [n for n in names if n.endswith(".json")][-1]), names


class TheCommand(CodeCase):
    def test_no_change_is_begun_next_to_another_model_server(self):
        from bonsai import ask, server
        ask.model_servers = lambda besides=None: [4321]                   # put back by setUp's cleanup
        code, shown = self.run_code(self.project, "Make the test pass.", *self.test_option)
        self.assertEqual(code, 1, shown)
        self.assertIn(server.held_elsewhere([4321]), shown)
        self.assertEqual((StandInModel.seen, read_tree(self.project)), ([], self.before))   # the model was asked nothing

    def test_the_change_is_made_on_a_copy_shown_and_saved_and_the_folder_waits_for_a_yes(self):
        StandInModel.replies = {"root": [self.LOOK, self.FIX, self.DONE], "sub": []}
        code, shown = self.run_code(self.project, "Make the test pass.", *self.test_option)
        self.assertEqual(code, 0, shown)
        self.assertEqual(read_tree(self.project), self.before)            # no keyboard, no yes: nothing was written
        self.assertIn("Project: calc/, 3 files, ", shown)
        self.assertIn("; left out 1 hidden, binary, linked, large or oddly named files", shown)   # .env; .git is not walked
        self.assertIn("Loading the model without the adapter", shown)
        self.assertIn("The model's summary: add() subtracted; now it adds.", shown)
        self.assertIn("Changes in the copy: 1 changed (+1 -1 lines)", shown)
        self.assertIn("  -    return a - b\n  +    return a + b\n", shown)
        self.assertIn("The tests, run once more on the copy as it is now: exit code 0: every test passed", shown)
        self.assertIn("Not applied.\nTo apply later: bin/bonsai code --apply ", shown)
        record, path, names = self.saved()
        self.assertEqual(len(names), 2)                                   # the record and the patch beside it
        self.assertEqual((record["task"], record["folder"], record["answer"], record["stop"], record["turns"]),
                         ("Make the test pass.", os.path.realpath(self.project), "add() subtracted; now it adds.",
                          "answered", 3))
        self.assertEqual((record["changes"]["changed"], record["originals"], record["adapter"]),
                         ({"calc.py": FIXED}, {"calc.py": PROJECT["calc.py"]}, None))
        self.assertTrue(record["tests"].startswith("exit code 0: every test passed"))
        with open(path[:-len(".json")] + ".patch") as f:
            self.assertEqual(f.read(), record["diff"])

        # the same run's changes, written later on a yes
        code, shown = self.run_code("--apply", path, "--yes")
        self.assertEqual(code, 0, shown)
        self.assertIn(f"Applied to {os.path.realpath(self.project)}: changed calc.py", shown)
        self.assertEqual(read_tree(self.project), {**self.before, "calc.py": FIXED})
        done = subprocess.run(UNITTEST, cwd=self.project, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)                 # and the real project's test passes now
        # a second time there is nothing left that fits
        code, shown = self.run_code("--apply", path, "--yes")
        self.assertEqual(code, 1)
        self.assertIn("calc.py was changed on disk after the run began", shown)
        # a saved run is read as carefully as a box's reply: what could not be a change of that run is left out
        record["changes"]["added"] = {"../outside.py": "x", ".git/hooks/pre-commit": "x", "half.py": "'\ud83d'"}
        record["changes"]["changed"] = {}
        with open(path, "w") as f:
            json.dump(record, f)
        code, shown = self.run_code("--apply", path, "--yes")
        self.assertEqual((code, "That run changed nothing." in shown), (2, True), shown)
        self.assertFalse(os.path.exists(os.path.join(self.home.name, "outside.py")))
        self.assertFalse(os.path.exists(os.path.join(self.project, ".git", "hooks")))

    def test_what_the_model_is_told(self):
        StandInModel.replies = {"root": [self.DONE], "sub": []}
        code, shown = self.run_code(self.project, "Rename add to plus.", *self.test_option, "--no-apply")
        self.assertEqual(code, 2, shown)                                  # it said done and changed nothing
        self.assertIn("Nothing was changed in the copy.", shown)
        prompt = StandInModel.seen[0]["prompt"]
        self.assertIn("Answer the following: The context holds the files of a project.", prompt)
        self.assertIn("Check your work with `print(run_tests())`.", prompt)
        self.assertIn("Task: Rename add to plus.\n\nYour context is a str of ", prompt)
        self.assertIn("6. Custom tools and data available in the REPL:\n- `list_files`: list_files(): the paths", prompt)
        self.assertIn("- `replace_in_file`: replace_in_file(path, old, new): change one place in a file.", prompt)
        self.assertIn("Each sub-LLM call can handle roughly ~20k tokens at once.", prompt)       # the plain model: the real size
        self.assertIn("Turn 1/20:", prompt)
        self.assertNotIn("SECRET", prompt)                                # hidden files are not part of the project
        self.assertEqual(StandInModel.seen[0]["n_predict"], 6000)

    def test_yes_writes_at_once_and_new_and_deleted_files_go_with_it(self):
        work = block("import os\nreplace_in_file('calc.py', 'return a - b', 'return a + b')\n"
                     "print(write_file('docs/usage.md', 'Call add(a, b).\\n'))\nos.remove('docs/notes.md')")
        StandInModel.replies = {"root": [work, self.DONE], "sub": []}
        code, shown = self.run_code(self.project, "Fix add and write usage notes.", *self.test_option, "--yes")
        self.assertEqual(code, 0, shown)
        self.assertIn("Changes in the copy: 1 changed, 1 added, 1 deleted (+2 -4 lines)", shown)
        self.assertIn("added docs/usage.md", shown)
        after = read_tree(self.project)
        self.assertEqual((after["calc.py"], after["docs/usage.md"], "docs/notes.md" in after), (FIXED, "Call add(a, b).\n", False))
        self.assertEqual(after[".env"], "SECRET=1\n")                     # what was never in the box is as it was

    def test_a_change_to_the_tests_is_pointed_out(self):
        cheat = block("print(replace_in_file('test_calc.py', 'self.assertEqual(add(2, 3), 5)', 'pass'))")
        StandInModel.replies = {"root": [cheat, self.DONE], "sub": []}
        code, shown = self.run_code(self.project, "Make the test pass.", *self.test_option, "--no-apply")
        self.assertEqual(code, 0, shown)
        self.assertIn("Note: the change touches test files (test_calc.py). Read those parts with care.", shown)
        self.assertIn("Not applied. To apply later: bin/bonsai code --apply ", shown)
        self.assertEqual(read_tree(self.project), self.before)

    def test_a_run_that_does_not_finish_still_shows_what_it_changed_and_what_the_tests_say(self):
        half = block("print(replace_in_file('calc.py', 'return a - b', 'return a * b'))")
        StandInModel.replies = {"root": [half, "Still thinking, no code.", "No answer yet either."], "sub": []}
        code, shown = self.run_code(self.project, "Make the test pass.", *self.test_option, "--turns", "2", "--no-apply")
        self.assertEqual(code, 0, shown)
        self.assertIn("The model did not finish (turn limit).", shown)
        self.assertIn("+    return a * b", shown)
        self.assertIn("The tests, run once more on the copy as it is now: exit code 1: NOT every test passed", shown)
        record, _, _ = self.saved()
        self.assertEqual((record["stop"], record["answer"], record["at_limit"]), ("turn limit", None, False))

    def test_the_copy_is_all_the_models_code_can_change(self):
        out = os.path.join(self.home.name, "written-from-the-box.txt")
        reach = block(f"for path in ('../outside.txt', {out!r}):\n    try:\n        write_file(path, 'x')\n"
                      "    except ValueError as e:\n        print('refused:', str(e)[:40])")
        StandInModel.replies = {"root": [reach, self.DONE], "sub": []}
        code, shown = self.run_code(self.project, "Write outside.", *self.test_option, "--yes")
        self.assertEqual(code, 2, shown)
        self.assertEqual(shown.count("refused: "), 2)
        self.assertFalse(os.path.exists(out))
        self.assertEqual(read_tree(self.project), self.before)

    def test_a_run_whose_code_ends_the_box_is_saved_with_nothing_to_show(self):
        ends_it = block("print(replace_in_file('calc.py', 'return a - b', 'return a + b'))\nimport os\nos._exit(3)")
        StandInModel.replies = {"root": [ends_it, self.DONE], "sub": []}
        code, shown = self.run_code(self.project, "Make the test pass.", *self.test_option, "--yes")
        self.assertEqual(code, 1, shown)
        self.assertIn("The model did not finish (box stopped", shown)
        self.assertIn("The box stopped before it could be asked what changed, so there is nothing to show.", shown)
        record, _, names = self.saved()
        self.assertEqual((record["changes_read"], record["changes"]["changed"], record["stop"], record["diff"]),
                         (False, {}, "box stopped", ""))
        self.assertEqual(len(record["history"]), 5)                       # what led there can be read
        self.assertTrue(record["history"][-1]["content"].startswith("REPL output:\n\nWorker error: worker closed"))
        self.assertEqual(read_tree(self.project), self.before)

    def test_what_stops_a_run_before_the_model_is_loaded(self):
        StandInModel.replies = {"root": ["never used"], "sub": []}
        self.assertEqual(self.run_code(os.path.join(self.home.name, "no-such-folder"), "x")[0], 1)
        code, shown = self.run_code(self.doc, "a file is not a project")
        self.assertEqual((code, "not a folder" in shown), (1, True))
        empty = os.path.join(self.home.name, "empty")
        os.makedirs(empty)
        self.assertIn("no text files found", self.run_code(empty, "x")[1])
        os.remove(self.adapter)
        code, shown = self.run_code(self.project, "x", "--adapter")
        self.assertEqual((code, "no adapter file at" in shown), (1, True))
        code, shown = self.run_code("--apply", self.doc)
        self.assertEqual((code, "is not a saved run of `bonsai code`" in shown), (1, True))
        self.assertEqual(StandInModel.seen, [])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            coding.main([self.project])                                   # a folder and no task

    def test_the_adapter_only_on_request(self):
        StandInModel.replies, StandInModel.adapter_loaded = {"root": [self.DONE], "sub": []}, True
        code, shown = self.run_code(self.project, "x", *self.test_option, "--adapter", "--no-apply")
        self.assertEqual(code, 2, shown)
        self.assertIn("Loading the model with the trained adapter", shown)
        self.assertIn("roughly ~100k tokens at once", StandInModel.seen[0]["prompt"])       # the size it was trained with
        self.assertEqual(self.saved()[0]["adapter"], "adapter.gguf")


TRIPLE = {"tri.py": "def triple(a):\n    return a * 2\n",
          "test_tri.py": "import unittest\n\nfrom tri import triple\n\n\nclass Tripling(unittest.TestCase):\n"
                         "    def test_triple(self):\n        self.assertEqual(triple(2), 6)\n"}
TRIPLE_FIXED = {"tri.py": "def triple(a):\n    return a * 3\n"}


class TaskSet(LocalBoxCase):
    """measure/code_set.py: tasks with tests that decide, given to `bonsai code` and checked afterwards."""

    FIX_ADD = block("print(replace_in_file('calc.py', 'return a - b', 'return a + b'))")
    FIX_TRIPLE = block("print(replace_in_file('tri.py', 'a * 2', 'a * 3'))")
    DONE = CodeCase.DONE

    def setUp(self):
        super().setUp()
        StandInModel.adapter_loaded = False
        self.tasks = os.path.join(self.home.name, "tasks")
        self.write_task("adds", "Make add add.", PROJECT, {"calc.py": FIXED})
        self.write_task("triples", "Make triple triple.", TRIPLE, TRIPLE_FIXED)
        real = code_set.ROOT
        code_set.ROOT = self.home.name                # results are written under here
        self.addCleanup(setattr, code_set, "ROOT", real)

    def write_task(self, name, text, project, solution):
        base = os.path.join(self.tasks, name)
        shutil.rmtree(base, ignore_errors=True)
        write_tree(os.path.join(base, "project"), project)
        write_tree(os.path.join(base, "solution"), solution)
        write_tree(base, {"task.txt": text + "\n"})

    def run_set(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = code_set.main(["--tasks", self.tasks, *argv])
        return code, out.getvalue()

    def rows(self, path=None):
        folder = os.path.join(self.home.name, "measure", "results")
        path = path or os.path.join(folder, sorted(os.listdir(folder))[-1])
        with open(path) as f:
            return json.load(f), path

    def test_which_files_decide_and_what_is_tested_afterwards(self):
        self.assertEqual([code_set.decides(p) for p in ("test_calc.py", "pkg/test_more.py", "tests/helpers.py", "calc.py",
                                                        "latest_results.py", "docs/tests.md")],
                         [True, True, True, False, False, False])
        tasks = code_set.load_tasks(self.tasks)
        self.assertEqual([(t["id"], t["task"], t["tests"], sorted(t["solution"])) for t in tasks],
                         [("adds", "Make add add.", ["test_calc.py"], ["calc.py"]),
                          ("triples", "Make triple triple.", ["test_tri.py"], ["tri.py"])])
        # the project as a run left it, but with the tests that decide as the task has them
        left = code_set.result_of(PROJECT, {"changed": {"calc.py": FIXED, "test_calc.py": "# emptied\n"},
                                            "added": {"extra.py": "x = 1\n"}, "deleted": ["docs/notes.md"]}, ["test_calc.py"])
        self.assertEqual(left, {"calc.py": FIXED, "test_calc.py": PROJECT["test_calc.py"], "extra.py": "x = 1\n"})
        gone = code_set.result_of(PROJECT, {"changed": {}, "added": {}, "deleted": ["test_calc.py"]}, ["test_calc.py"])
        self.assertEqual(gone, PROJECT)                                   # a deleted test file is back too

    def test_the_tasks_are_checked_in_the_box_before_any_model_time_is_spent(self):
        self.assertEqual(self.run_set("--verify"), (0, "2 tasks checked in the box: each fails as given and passes with "
                                                       "its solution\n"))
        StandInModel.replies = {"root": [self.FIX_ADD, self.DONE], "sub": []}
        self.write_task("adds", "Make add add.", PROJECT, {"calc.py": PROJECT["calc.py"].replace("a - b", "a * b")})
        self.write_task("triples", "Make triple triple.", {**TRIPLE, **TRIPLE_FIXED}, TRIPLE_FIXED)
        self.write_task("no-tests", "Nothing decides this.", {"calc.py": "x = 1\n"}, {"calc.py": "x = 2\n"})
        self.write_task("solved-by-its-tests", "x", TRIPLE, {**TRIPLE_FIXED, "test_tri.py": "# nothing\n"})
        code, shown = self.run_set()
        self.assertEqual(code, 1)
        self.assertEqual(shown.splitlines(), [
            "stale: adds: with its solution the tests should pass, but: exit code 1: NOT every test passed",
            "stale: no-tests: needs a task text, a test file and a solution",
            "stale: solved-by-its-tests: the solution changes the tests",
            "stale: triples: as given, the tests should fail, but: exit code 0: every test passed"])
        self.assertEqual(StandInModel.seen, [])
        # the real set: seven tasks, each failing as given and passing with its solution
        real = code_set.load_tasks()
        self.assertEqual(len(real), 7)
        self.assertEqual(code_set.stale(real), [])

    def test_runs_are_judged_by_the_tasks_own_tests_saved_and_can_be_continued(self):
        cheat = block("print(replace_in_file('test_tri.py', 'self.assertEqual(triple(2), 6)', 'pass'))")
        StandInModel.replies = {"root": [self.FIX_ADD, self.DONE, cheat, self.DONE], "sub": []}
        code, shown = self.run_set("--turns", "4")
        self.assertEqual(code, 0, shown)
        saved, path = self.rows()
        self.assertTrue(os.path.basename(path).startswith("code_set-"))
        rows = saved["rows"]
        self.assertEqual([(r["case"], r["id"], r["passed"], r["touched_tests"], r["changed"], r["stop"], r["turns"])
                          for r in rows],
                         [("plain", "adds", True, [], ["calc.py"], "answered", 2),
                          ("plain", "triples", False, ["test_tri.py"], ["test_tri.py"], "answered", 2)])
        self.assertEqual((rows[0]["tests"], rows[0]["adapter"], rows[0]["exit_code"], rows[0]["summary"]),
                         ("exit code 0: every test passed", None, 0, "add() subtracted; now it adds."))
        self.assertEqual(rows[1]["its_own_tests"], ["exit code 0: every test passed"])    # with its test emptied
        self.assertEqual(rows[1]["tests"], "exit code 1: NOT every test passed")  # with the task's tests back, it is not
        self.assertIn("2 runs to make\n[1/2] plain: adds ...\n   done: exit code 0: every test passed; answered after 2 "
                      "turns, ", shown)
        self.assertIn("[2/2] plain: triples ...\n   not done: exit code 1: NOT every test passed; it changed test_tri.py; "
                      "answered after 2 turns, ", shown)
        self.assertRegex(shown, r"plain\s+2\s+1\s+1\s+2\s+2\.0")           # tasks, done, touched tests, finished, turns
        prompt = StandInModel.seen[0]["prompt"]
        self.assertIn("Task: Make add add.\n\nYour context is a str of ", prompt)
        self.assertIn("Turn 1/4:", prompt)
        self.assertEqual(saved["options"], ["--turns", "4"])
        with open(os.path.join(self.tasks, "triples", "project", "test_tri.py")) as f:
            self.assertEqual(f.read(), TRIPLE["test_tri.py"])              # the task's own files are as they were

        # a file is one group of settings: other options are refused, the same ones continue it
        self.assertEqual(self.run_set("--turns", "9", "--resume", path)[0], 1)
        before = len(StandInModel.seen)
        code, shown = self.run_set("--resume", path)
        self.assertEqual((code, len(StandInModel.seen) - before), (0, 0), shown)
        self.assertIn("0 runs to make, 2 already in", shown)

    def test_a_run_that_lost_the_model_is_made_again_and_a_result_file_can_be_named(self):
        out = os.path.join(self.home.name, "cloud", "run-a", "code_set.json")
        StandInModel.replies = {"root": [self.FIX_ADD, self.DONE], "sub": []}       # the second task finds no reply
        code, shown = self.run_set("--out", out)
        self.assertEqual(code, 0, shown)
        self.assertEqual([(r["id"], r["passed"], r["stop"], r["tests"]) for r in self.rows(out)[0]["rows"]],
                         [("adds", True, "answered", "exit code 0: every test passed"),
                          ("triples", False, "model error", "nothing was changed")])
        StandInModel.replies = {"root": [self.FIX_TRIPLE, self.DONE], "sub": []}
        code, shown = self.run_set("--out", out)
        self.assertEqual(code, 0, shown)
        self.assertIn("1 runs to make, 1 already in code_set.json", shown)
        self.assertEqual([(r["id"], r["passed"]) for r in self.rows(out)[0]["rows"]], [("adds", True), ("triples", True)])

    def test_a_run_whose_code_ends_the_box_is_a_task_not_done_and_the_set_goes_on(self):
        StandInModel.replies = {"root": [block("import os\nos._exit(3)"), self.FIX_TRIPLE, self.DONE], "sub": []}
        code, shown = self.run_set()
        self.assertEqual(code, 0, shown)
        self.assertEqual([(r["id"], r["passed"], r["stop"], r["tests"]) for r in self.rows()[0]["rows"]],
                         [("adds", False, "box stopped", "the box stopped, so what the run changed is lost"),
                          ("triples", True, "answered", "exit code 0: every test passed")])

    def test_only_some_tasks_and_what_stops_the_set(self):
        StandInModel.replies = {"root": [self.FIX_TRIPLE, self.DONE], "sub": []}
        code, shown = self.run_set("--only", "triples")
        self.assertEqual((code, len(StandInModel.seen)), (0, 2), shown)
        self.assertEqual(self.run_set("--only", "nope"), (1, "no such task: nope\n"))
        os.remove(self.adapter)                                           # a case that cannot start is not a row
        code, shown = self.run_set("--cases", "adapter", "--only", "adds")
        self.assertEqual(code, 1)
        self.assertIn("could not run: no adapter file at", shown)
        self.assertEqual(len(StandInModel.seen), 2)


@unittest.skipUnless(DOCKER_READY, "needs Docker and the box's image")
class InARealBox(AskCase):
    """The same through a real box: the copy lives in the container, and the tests run there with pytest."""

    def test_a_fix_is_made_and_tested_in_the_container_and_written_on_a_yes(self):
        project = os.path.join(self.home.name, "calc")
        write_tree(project, PROJECT)
        StandInModel.adapter_loaded = False
        StandInModel.replies = {"sub": [], "root": [
            block("import os\nprint(os.getcwd(), os.getuid(), os.path.exists(" + repr(project) + "))\nprint(run_tests()[:60])"),
            CodeCase.FIX, CodeCase.DONE]}
        boxes_before = set(lockdown.run(["ps", "-aq", "--filter", f"label={lockdown.LABEL}"]).stdout.split())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = coding.main([project, "Make the test pass.", "--fast", "--yes"])
        shown = out.getvalue()
        self.assertEqual(code, 0, shown)
        self.assertIn("│ /work/project 65534 False", shown)              # in the container, as nobody, far from this folder
        self.assertIn("exit code 1: NOT every test passed", shown)
        self.assertIn("The tests, run once more on the copy as it is now: exit code 0: every test passed", shown)
        self.assertIn("changed calc.py", shown)
        self.assertEqual(read_tree(project), {**PROJECT, "calc.py": FIXED})
        boxes_after = set(lockdown.run(["ps", "-aq", "--filter", f"label={lockdown.LABEL}"]).stdout.split())
        self.assertEqual(boxes_after - boxes_before, set())
        self.assertEqual(rlm.Box.__module__, "bonsai.box.box")           # the real box, not a stand-in for it

    def test_the_real_tasks_fail_as_given_and_pass_with_their_solutions_under_pytest_in_the_container(self):
        tasks = code_set.load_tasks()
        self.assertEqual(code_set.stale(tasks), [])
        passed, said = code_set.tests_pass(tasks[0]["files"])
        self.assertEqual((passed, said), (False, "exit code 1: NOT every test passed"))


if __name__ == "__main__":
    unittest.main()
