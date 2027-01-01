"""The engine behind the command-line program (bonsai/engine.py): what it says over the pipe.

Whole runs are made as in the tests of the window's runs: the loop is real, the box session is a
local process, and the model is a stand-in that answers like llama.cpp's server. No Docker, no model.
The program at the other end of the pipe is checked by itself, in cli/ (cargo test, cli/check.py).
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_ask  # noqa: E402
from bonsai import engine  # noqa: E402
from test_box import block  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rlm_tail() -> str:
    from bonsai import rlm
    return rlm.THINKING_OFF_TAIL


class Pipe:
    """Stands where the pipe to the command-line program stands: keeps every event that is written."""

    def __init__(self):
        self.lines: list[str] = []
        self._more = threading.Condition()

    def write(self, text: str) -> None:
        with self._more:
            self.lines.append(text)
            self._more.notify_all()

    def flush(self) -> None:
        pass

    def events(self) -> list[dict]:
        with self._more:
            return [json.loads(line) for line in self.lines]

    def wait(self, *kinds: str, after: int = 0, seconds: float = 30.0) -> tuple[dict, int]:
        """(the first event of one of these kinds from number `after` on, the number after it)."""
        deadline = time.monotonic() + seconds
        with self._more:
            while True:
                for n in range(after, len(self.lines)):
                    event = json.loads(self.lines[n])
                    if event["type"] in kinds:
                        return event, n + 1
                left = deadline - time.monotonic()
                if left <= 0:
                    raise AssertionError(f"no {kinds} came; what came: {[json.loads(x)['type'] for x in self.lines[after:]]}")
                self._more.wait(timeout=left)


class TheNoteOfEarlierTasks(unittest.TestCase):
    def test_nothing_is_added_to_a_sessions_first_task(self):
        self.assertEqual(engine.session_note([]), "")

    def test_the_last_three_tasks_are_told_each_on_a_line_with_what_came_of_it(self):
        earlier = [{"task": f"task {n}", "answer": f"did {n}", "state": None} for n in range(1, 5)]
        earlier[2]["state"], earlier[3]["state"] = "written", "undone"
        self.assertEqual(engine.session_note(earlier),
                         "\n\n" + engine.EARLIER_HEAD + "\n"
                         "1. Task: task 2 Result: did 2 (not written to the folder)\n"
                         "2. Task: task 3 Result: did 3 (written to the folder)\n"
                         "3. Task: task 4 Result: did 4 (written to the folder, then taken back)")

    def test_a_long_task_is_cut_and_put_on_one_line(self):
        note = engine.session_note([{"task": "first line\nsecond   line " + "x" * 500, "answer": None, "state": None}])
        line = note.splitlines()[-1]
        self.assertTrue(line.startswith("1. Task: first line second line xxx"))
        self.assertIn("… Result: no summary was given (not written to the folder)", line)
        self.assertLess(len(line), engine.EARLIER_TASK_CHARS + 100)


class WhatGitIgnores(unittest.TestCase):
    """The folder as this program reads it: as `bonsai ask` does, less what the project's own .gitignore names."""

    def setUp(self):
        import shutil
        import tempfile
        if not shutil.which("git"):
            self.skipTest("git is not installed")
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = os.path.realpath(self.dir.name)
        for path, text in (("README.md", "# proj\n"), ("pkg/core.py", "def one():\n    return 1\n"), ("pkg/new.py", "# not added yet\n"),
                           ("out/made.txt", "built\n" * 1000), ("data/big/trace.json", "{}\n" * 1000), ("data/kept.txt", "kept\n"),
                           ("notes.log", "a log\n"), (".env", "SECRET=1\n"), ("node_modules/x/index.js", "x\n"),
                           (".gitignore", "out/\ndata/big/\n*.log\n")):
            full = os.path.join(self.root, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write(text)

    def git(self, *args):
        done = subprocess.run(["git", "-C", self.root, "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_a_folder_git_does_not_keep_is_read_as_before(self):
        from pathlib import Path
        from bonsai import ask
        self.assertEqual(engine.folder_files(Path(self.root)), ask.folder_files(Path(self.root)))
        self.assertIn("out/made.txt", engine.folder_files(Path(self.root))[0])

    def test_what_git_ignores_is_not_read_and_what_it_does_not_track_yet_is(self):
        from pathlib import Path
        from bonsai import ask
        self.git("init", "-q")
        self.git("add", "README.md", "pkg/core.py", ".gitignore")
        files, skipped = engine.folder_files(Path(self.root))
        # tracked files and new ones; not out/, data/big/ or *.log; and, as ever, no hidden file and no dependency folder
        self.assertEqual(list(files), ["README.md", "data/kept.txt", "pkg/core.py", "pkg/new.py"])
        self.assertEqual(files["pkg/core.py"], "def one():\n    return 1\n")
        self.assertEqual(skipped, 2)                                   # .env and .gitignore: hidden, as before
        self.assertEqual(list(ask.folder_files(Path(self.root))[0]),   # the same order as the reading it stands in for
                         ["README.md", "notes.log", "data/kept.txt", "data/big/trace.json", "out/made.txt", "pkg/core.py", "pkg/new.py"])
        # a folder inside the one git keeps: its own files, by their paths from it
        self.assertEqual(list(engine.folder_files(Path(self.root, "pkg"))[0]), ["core.py", "new.py"])
        # a folder that git ignores as a whole, pointed at all the same, is read
        self.assertEqual(list(engine.folder_files(Path(self.root, "out"))[0]), ["made.txt"])

    def test_a_session_reads_its_folder_this_way_and_puts_the_old_reading_back(self):
        from bonsai import ask
        self.git("init", "-q")
        before = ask.folder_files
        home = os.path.join(self.root, "out", "home")              # anywhere git ignores
        saved = os.environ.get("BONSAI_HOME")
        os.environ["BONSAI_HOME"] = home
        self.addCleanup(lambda: os.environ.__setitem__("BONSAI_HOME", saved) if saved is not None else os.environ.pop("BONSAI_HOME", None))
        pipe = Pipe()
        session = engine.Engine(pipe)
        try:
            session.handle({"cmd": "source", "path": self.root})
            source = pipe.events()[-1]
            self.assertEqual((source["type"], source["files"]), ("source", 4))
            self.assertEqual(sorted(session.copy_for(self.root, None)[0]), ["README.md", "data/kept.txt", "pkg/core.py", "pkg/new.py"])
        finally:
            session.close()
        self.assertIs(ask.folder_files, before)


class TheMachine(unittest.TestCase):
    READING = {"memory": {"ram_total": 19327352832, "ram_usage": 13368137482, "swap_total": 2147483648, "swap_usage": 1254293504},
               "battery_percent": 87, "battery_plugged": False, "battery_charging": False, "cpu_usage_pct": 0.098, "gpu_usage": [338, 0.025],
               "sys_power": 12.4, "temp": {"cpu_temp_avg": 43.7, "gpu_temp_avg": 36.9}, "fans": [{"name": "fan0", "rpm": 0}, {"name": "fan1", "rpm": 1200}],
               "soc": {"chip_name": "Apple M3 Pro", "gpu_cores": 14, "gpu_freqs": [0, 338, 1242, 1380],
                       "cpu_tiers": [{"cores": 6, "freqs": [744, 2748], "label": "E"}, {"cores": 5, "freqs": [696, 4056], "label": "P"}]}}

    def test_one_reading_of_macmon_as_the_prompt_is_told(self):
        said = engine.system_shown(self.READING)
        self.assertEqual(said["memory"], {"used": 13368137482.0, "total": 19327352832.0, "swap_used": 1254293504.0})
        self.assertEqual(said["battery"], {"percent": 87, "plugged": False, "charging": False})
        self.assertEqual(said["cpu"], {"name": "Apple M3 Pro", "cores": 11, "ghz": 4.06, "usage": 0.098, "temp": 43.7})
        self.assertEqual(said["gpu"], {"name": "Apple M3 Pro", "cores": 14, "ghz": 1.38, "usage": 0.025, "temp": 36.9})
        self.assertEqual((said["type"], said["watts"], said["fans"], said["measured"]), ("system", 12.4, [0, 1200], True))
        self.assertEqual((said["disk"]["path"], said["disk"]["used"] <= said["disk"]["total"]), ("/", True))   # this machine's own

    def test_without_a_reading_nothing_is_made_up(self):
        said = engine.system_shown(None)
        self.assertEqual((said["battery"], said["gpu"], said["watts"], said["fans"], said["measured"]), (None, None, None, [], False))
        self.assertEqual((said["memory"]["used"], said["cpu"]["name"], said["cpu"]["usage"], said["cpu"]["ghz"]), (None, None, None, None))
        self.assertGreater(said["memory"]["total"], 0)                  # how much there is, the system says itself
        self.assertEqual(said["cpu"]["cores"], os.cpu_count())
        odd = engine.system_shown({"memory": "full", "soc": [], "fans": "fast", "battery_percent": "all", "gpu_usage": 3})
        self.assertEqual((odd["battery"], odd["gpu"], odd["fans"]), (None, None, []))

    def test_a_session_is_told_how_the_machine_is(self):
        pipe = Pipe()
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        saved = os.environ.get("BONSAI_HOME")
        os.environ["BONSAI_HOME"] = home.name
        self.addCleanup(lambda: os.environ.__setitem__("BONSAI_HOME", saved) if saved is not None else os.environ.pop("BONSAI_HOME", None))
        session = engine.Engine(pipe, read_machine=lambda: self.READING)
        self.addCleanup(session.close)
        session.handle({"cmd": "system"})
        told, _ = pipe.wait("system")
        self.assertEqual((told["cpu"]["cores"], told["memory"]["total"]), (11, 19327352832.0))
        session._read_machine = lambda: 1 / 0                            # a reading that cannot be made is one with nothing in it
        session.handle({"cmd": "system"})
        told, _ = pipe.wait("system", after=1)
        self.assertEqual((told["measured"], told["battery"]), (False, None))


class CuttingARequest(unittest.TestCase):
    def test_a_request_the_model_does_not_answer_is_ended_by_cutting_it(self):
        import socket as sockets
        listener = sockets.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.addCleanup(listener.close)
        held = []
        threading.Thread(target=lambda: held.append(listener.accept()), daemon=True).start()   # takes the request and never answers
        client = engine.Cuttable(f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=60)
        self.assertFalse(client.cut())                                   # nothing in flight: nothing to cut
        got = []
        asking = threading.Thread(target=lambda: got.append(self.ask(client)), daemon=True)
        started = time.monotonic()
        asking.start()
        deadline = time.monotonic() + 5
        while client.live is None and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.2)                                                  # it waits for the first line of a reply that never comes
        self.assertTrue(asking.is_alive())
        self.assertTrue(client.cut())
        asking.join(5)
        self.assertFalse(asking.is_alive(), "the request went on although its line was cut")
        self.assertLess(time.monotonic() - started, 6)
        self.assertEqual((got[0]["text"], got[0]["stop"]), ("", "unknown"))   # it ended with nothing, and not with an error
        for conn, _ in held:
            conn.close()

    def test_a_request_that_is_answered_goes_as_ever_and_an_error_is_an_error(self):
        from http.server import ThreadingHTTPServer
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), test_ask.StandInModel)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        client = engine.Cuttable(f"http://127.0.0.1:{httpd.server_address[1]}")
        test_ask.StandInModel.replies = {"root": ["Hello there."], "sub": []}
        pieces = []
        reply = client.generate("a prompt", 10, {"id_slot": 0}, on_text=pieces.append)
        self.assertEqual((reply["text"], "".join(pieces), reply["stop"], reply["reply_tokens"]), ("Hello there.", "Hello there.", "eos", 7))
        self.assertTrue(client.healthy())
        with self.assertRaises(engine.ServerError) as failed:           # nothing scripted: the server says 500
            client.generate("a prompt", 10, {"id_slot": 0})
        self.assertIn("/completion failed with HTTP 500", str(failed.exception))
        nobody = engine.Cuttable("http://127.0.0.1:9")
        with self.assertRaises(engine.ServerError) as unreachable:
            nobody.generate("a prompt", 10)
        self.assertIn("cannot reach the model server", str(unreachable.exception))

    @staticmethod
    def ask(client):
        try:
            return client.generate("a prompt", 10)
        except Exception as e:  # noqa: BLE001
            return e


class FakeServer:
    made: list = []

    def __init__(self, cfg, adapter_on):
        self.cfg, self.adapter_on, self.abliterated = cfg, adapter_on, False
        self.ensured = self.stopped = 0
        self.fails = None
        self.client = object()
        FakeServer.made.append(self)

    def ensure(self):
        if self.fails:
            raise self.fails
        self.ensured += 1
        return self.ensured == 1

    def pid(self):
        return 42

    def stop(self):
        self.stopped += 1


class TheModelBetweenRuns(unittest.TestCase):
    CFG = {"server": {"port": 8721, "context": 49152}, "model": {"path": "model.gguf"}}

    def setUp(self):
        FakeServer.made = []

    def test_the_next_run_gets_the_server_of_the_run_before(self):
        kept = engine.Kept(FakeServer, 0)
        first = kept.lease(self.CFG, False)
        self.assertTrue(first.ensure())
        self.assertEqual((first.pid(), first.client), (42, FakeServer.made[0].client))
        first.stop()                                                   # the run is over: the model stays
        self.assertEqual((FakeServer.made[0].stopped, kept.loaded()), (0, True))
        second = kept.lease(self.CFG, False)
        self.assertFalse(second.ensure())                              # it was there already
        self.assertEqual((len(FakeServer.made), FakeServer.made[0].ensured), (1, 2))
        self.assertTrue(kept.unload())
        self.assertEqual((FakeServer.made[0].stopped, kept.loaded()), (1, False))
        self.assertFalse(kept.unload())

    def test_another_model_or_the_adapter_means_another_server(self):
        kept = engine.Kept(FakeServer, 0)
        kept.lease(self.CFG, False).ensure()
        with_adapter = kept.lease(self.CFG, True)
        with_adapter.ensure()
        self.assertEqual((len(FakeServer.made), FakeServer.made[0].stopped, FakeServer.made[1].adapter_on), (2, 1, True))
        other = kept.lease(self.CFG, False)
        other.abliterated = True                                       # as runs.py sets it, before the server is asked for
        other.ensure()
        self.assertEqual((len(FakeServer.made), FakeServer.made[1].stopped, FakeServer.made[2].abliterated), (3, 1, True))
        kept.lease({**self.CFG, "server": {**self.CFG["server"], "context": 8192}}, False).ensure()
        self.assertEqual(len(FakeServer.made), 4)                      # other settings, too

    def test_a_server_that_does_not_start_is_not_kept(self):
        kept = engine.Kept(FakeServer, 0)
        lease = kept.lease(self.CFG, False)
        original = FakeServer.ensure

        def failing(server):
            raise RuntimeError("llama-server exited while starting")

        FakeServer.ensure = failing
        self.addCleanup(setattr, FakeServer, "ensure", original)
        with self.assertRaises(RuntimeError):
            lease.ensure()
        self.assertEqual((kept.loaded(), FakeServer.made[0].stopped), (False, 1))
        self.assertIsNone(lease.pid())

    def test_the_model_is_unloaded_when_nothing_was_asked_of_it_for_a_while(self):
        told = []
        kept = engine.Kept(FakeServer, 0.05, on_unload=lambda: told.append("unloaded"))
        lease = kept.lease(self.CFG, False)
        lease.ensure()
        time.sleep(0.15)
        self.assertTrue(kept.loaded())                                 # a run has it: time does not count
        lease.stop()
        again = kept.lease(self.CFG, False)
        again.ensure()                                                 # the next run came before the time was up
        time.sleep(0.15)
        self.assertEqual((kept.loaded(), told), (True, []))
        again.stop()
        deadline = time.monotonic() + 5
        while kept.loaded() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual((kept.loaded(), told, FakeServer.made[0].stopped), (False, ["unloaded"], 1))


class ASession(test_ask.LocalBoxCase):
    """Requests and events, with whole runs behind them."""

    CHANGE = [block('print(write_file("NOTES.md", "made in the box\\n"))\n'
                    'print(replace_in_file("pkg/core.py", "return 1", "return 2"))'),
              block('answer["content"] = "Two files."\nanswer["ready"] = True')]

    def setUp(self):
        super().setUp()
        test_ask.StandInModel.adapter_loaded = False
        real_meter = engine.EnergyMeter
        engine.EnergyMeter = lambda: type("NoMeter", (), {"start": lambda s: False, "stop": lambda s: None,
                                                          "latest": lambda s: None})()
        self.addCleanup(setattr, engine, "EnergyMeter", real_meter)
        self.pipe = Pipe()                                             # (the config of these tests starts no embedding model for a question)
        self.engine = engine.Engine(self.pipe, model_in_use=lambda cfg: False)
        self.addCleanup(self.engine.close)
        self.project = self.new_project("proj")

    def new_project(self, name: str) -> str:
        folder = os.path.join(self.home.name, name)
        os.makedirs(os.path.join(folder, "pkg"))
        for path, text in (("README.md", "# proj\n"), ("pkg/core.py", "def one():\n    return 1\n")):
            with open(os.path.join(folder, path), "w") as f:
                f.write(text)
        return folder

    def run_task(self, task: str, replies: list[str], folder: str | None = None, **more) -> dict:
        test_ask.StandInModel.replies = {"root": list(replies), "sub": []}
        at = len(self.pipe.lines)
        self.assertTrue(self.engine.handle({"cmd": "run", "kind": "change", "path": folder or self.project, "task": task,
                                            "pace": "fast", "test": "python3 -c pass", **more}))
        result, _ = self.pipe.wait("result", "refused", after=at)
        return result

    def asked(self, request: dict, *kinds: str) -> dict:
        at = len(self.pipe.lines)
        self.assertTrue(self.engine.handle(request))
        return self.pipe.wait(*kinds, "refused", after=at)[0]

    def read(self, *path: str) -> str:
        with open(os.path.join(self.project, *path)) as f:
            return f.read()

    def record(self, run_id: str) -> dict:
        with open(os.path.join(self.home.name, "changes", run_id.partition("-")[2] + ".json")) as f:
            return json.load(f)

    def test_what_is_said_at_the_start(self):
        self.engine.hello()
        hello = self.pipe.events()[0]
        self.assertEqual((hello["type"], hello["protocol"], hello["limits"], hello["test_command"]),
                         ("hello", 1, {"turns": 20, "minutes": 30.0}, "pytest"))
        self.assertEqual((hello["model"]["name"], hello["model"]["present"], hello["adapter"]),
                         ("model.gguf", False, {"available": True, "name": "adapter.gguf"}))
        self.assertIsInstance(hello["abliterated"]["available"], bool)      # the config's default names a file that may be on this machine
        source = self.asked({"cmd": "source", "path": self.project}, "source")
        self.assertEqual((source["kind"], source["files"], source["chars"], source["leftOut"]), ("folder", 2, 31, 0))
        missing = self.asked({"cmd": "source", "path": os.path.join(self.home.name, "nowhere")}, "source")
        self.assertEqual((missing["type"], missing["cmd"]), ("refused", "source"))
        self.assertIn("not found", missing["message"])

    def test_a_change_from_the_task_to_the_folder_and_back(self):
        result = self.run_task("Change it.", self.CHANGE)
        self.assertEqual(result["type"], "result", result)
        events = [e for e in self.pipe.events() if e["type"] not in ("clock", "text")]
        self.assertEqual([e["type"] for e in events][:5], ["started", "phase", "phase", "phase", "turn"])
        self.assertEqual((events[0]["task"], events[0]["of"], events[0]["model"], events[0]["pace"], events[0]["told_of"]),
                         ("Change it.", 20, "plain", "fast", 0))
        said = "".join(e["piece"] for e in self.pipe.events() if e["type"] == "text")
        self.assertIn('replace_in_file("pkg/core.py", "return 1", "return 2")', said)
        run = result["run"]
        self.assertEqual((result["result"]["answer"], result["result"]["stop"], result["changes_read"], run["question"]),
                         ("Two files.", "answered", True, "Change it."))
        self.assertEqual(result["files"], [["changed", "pkg/core.py", 1, 1], ["added", "NOTES.md", 1, 0]])
        self.assertEqual(result["tests_touched"], [])
        self.assertRegex(result["result"]["tests"], r"^exit code 0")
        self.assertTrue(run["folder"].endswith("/proj") and run["patch"].endswith(".patch"))
        self.assertNotIn("turns", run)                                 # the turns came as events; they are not sent twice
        self.assertFalse(os.path.exists(os.path.join(self.project, "NOTES.md")))    # nothing is written until it is asked for

        applied = self.asked({"cmd": "apply", "id": run["id"]}, "applied")
        self.assertEqual((applied["type"], sorted(applied["done"])), ("applied", ["added NOTES.md", "changed pkg/core.py"]))
        self.assertEqual((self.read("NOTES.md"), self.read("pkg", "core.py")), ("made in the box\n", "def one():\n    return 2\n"))
        twice = self.asked({"cmd": "apply", "id": run["id"]}, "applied")
        self.assertEqual((twice["type"], twice["cmd"], len(twice["problems"])), ("refused", "apply", 2))

        undone = self.asked({"cmd": "undo", "id": run["id"]}, "undone")
        self.assertEqual((undone["type"], sorted(undone["done"])), ("undone", ["removed NOTES.md", "restored pkg/core.py"]))
        self.assertFalse(os.path.exists(os.path.join(self.project, "NOTES.md")))
        self.assertEqual(self.read("pkg", "core.py"), "def one():\n    return 1\n")
        record = self.record(run["id"])
        self.assertEqual((record["applied"], sorted(record["undone"])), (None, ["removed NOTES.md", "restored pkg/core.py"]))
        again = self.asked({"cmd": "undo", "id": run["id"]}, "undone")
        self.assertEqual(again["type"], "refused")
        self.assertIn("nothing to take back", again["message"])
        # the folder is as the run found it, so the change can be written once more
        self.assertEqual(self.asked({"cmd": "apply", "id": run["id"]}, "applied")["type"], "applied")

    def test_a_change_is_not_taken_back_over_work_done_since(self):
        run = self.run_task("Change it.", self.CHANGE)["run"]
        self.asked({"cmd": "apply", "id": run["id"]}, "applied")
        with open(os.path.join(self.project, "pkg", "core.py"), "a") as f:
            f.write("\n\ndef two():\n    return 2\n")                  # the owner went on working in a file the run wrote
        refused = self.asked({"cmd": "undo", "id": run["id"]}, "undone")
        self.assertEqual((refused["type"], refused["cmd"]), ("refused", "undo"))
        self.assertEqual(refused["problems"], ["pkg/core.py was changed on disk after the run began"])
        self.assertTrue(os.path.exists(os.path.join(self.project, "NOTES.md")))     # all of it or none: the other file stays too
        self.assertTrue(self.read("pkg", "core.py").endswith("def two():\n    return 2\n"))
        self.assertTrue(self.record(run["id"])["applied"])

    def test_a_file_that_a_run_deleted_comes_back_with_undo(self):
        gone = [block('import os\nos.remove("README.md")\nprint(list_files())'),
                block('answer["content"] = "Removed the readme."\nanswer["ready"] = True')]
        result = self.run_task("Remove the readme.", gone)
        self.assertEqual(result["files"], [["deleted", "README.md", 0, 1]])
        self.asked({"cmd": "apply", "id": result["run"]["id"]}, "applied")
        self.assertFalse(os.path.exists(os.path.join(self.project, "README.md")))
        undone = self.asked({"cmd": "undo", "id": result["run"]["id"]}, "undone")
        self.assertEqual(undone["done"], ["restored README.md"])
        self.assertEqual(self.read("README.md"), "# proj\n")

    def test_the_next_task_is_told_of_the_one_before_and_the_saved_run_names_the_task_as_typed(self):
        first = self.run_task("Change it.", self.CHANGE)
        self.asked({"cmd": "apply", "id": first["run"]["id"]}, "applied")
        at = len(self.pipe.lines)
        second = self.run_task("now say why", [block('answer["content"] = "Nothing more."\nanswer["ready"] = True')])
        started, _ = self.pipe.wait("started", after=at)
        self.assertEqual((started["task"], started["told_of"]), ("now say why", 1))
        self.assertEqual(second["run"]["question"], "now say why")
        told = "1. Task: Change it. Result: Two files. (written to the folder)"
        record = self.record(second["run"]["id"])
        self.assertEqual(record["task"], "now say why")
        self.assertEqual(record["session_note"], "\n\n" + engine.EARLIER_HEAD + "\n" + told)
        self.assertIn("Task: now say why\n\n" + engine.EARLIER_HEAD + "\n" + told, record["history"][1]["content"])
        self.assertIsNone(self.record(first["run"]["id"]).get("session_note"))
        # the list of runs names the tasks as they were typed
        listed = self.asked({"cmd": "runs", "path": self.project}, "runs")["runs"]
        self.assertEqual([(r["question"], r["files"], r["added"], r["removed"], r["applied"]) for r in listed],
                         [("now say why", 0, 0, 0, False), ("Change it.", 2, 2, 1, True)])
        # after "clear" a task is told of nothing
        self.assertEqual(self.asked({"cmd": "clear"}, "cleared")["type"], "cleared")
        third = self.run_task("and again", [block('answer["content"] = "Still nothing."\nanswer["ready"] = True')])
        self.assertIsNone(self.record(third["run"]["id"]).get("session_note"))
        self.assertNotIn(engine.EARLIER_HEAD, self.record(third["run"]["id"])["history"][1]["content"])

    def test_the_runs_of_another_folder_are_not_listed_and_a_saved_run_can_be_shown(self):
        other = self.new_project("other")
        here = self.run_task("Change it.", self.CHANGE)["run"]
        time.sleep(1.1)                                                # runs are named by the second they were saved in
        there = self.run_task("Change that.", self.CHANGE, folder=other)["run"]
        listed = self.asked({"cmd": "runs", "path": self.project}, "runs")["runs"]
        self.assertEqual([r["id"] for r in listed], [here["id"]])
        everywhere = self.asked({"cmd": "runs"}, "runs")["runs"]
        self.assertEqual([r["id"] for r in everywhere], [there["id"], here["id"]])
        shown = self.asked({"cmd": "show", "id": here["id"]}, "run")
        self.assertEqual((shown["type"], shown["run"]["question"], shown["files"], shown["changes_read"]),
                         ("run", "Change it.", [["changed", "pkg/core.py", 1, 1], ["added", "NOTES.md", 1, 0]], True))
        self.assertIn("+made in the box", shown["result"]["diff"])
        self.assertEqual(self.asked({"cmd": "show", "id": "code-19990101-000000"}, "run")["type"], "refused")
        self.assertEqual(self.asked({"cmd": "show", "id": "../../etc/passwd"}, "run")["type"], "refused")

    def test_the_owners_command_runs_in_a_box_on_a_copy_of_the_folder(self):
        listing = "python3 -c \"import os; print(sorted(os.listdir('.')), os.path.basename(os.getcwd()))\""
        tried = self.asked({"cmd": "try", "path": self.project, "command": listing}, "tried")
        self.assertEqual((tried["type"], tried["exit"], tried["output"], tried["files"], tried["with_change"], tried["error"]),
                         ("tried", 0, "['README.md', 'pkg'] project\n", 2, None, None))
        kinds = [e["type"] for e in self.pipe.events() if e["type"] != "clock"]
        self.assertEqual(kinds, ["phase", "phase", "tried"])
        # what the command does to its copy is not done to the folder
        wrecked = self.asked({"cmd": "try", "path": self.project,
                              "command": "rm README.md && echo changed > pkg/core.py && echo new > made.txt && ls && exit 3"}, "tried")
        self.assertEqual((wrecked["exit"], wrecked["output"]), (3, "made.txt\npkg\n"))
        self.assertEqual((sorted(os.listdir(self.project)), self.read("README.md"), self.read("pkg", "core.py")),
                         (["README.md", "pkg"], "# proj\n", "def one():\n    return 1\n"))
        late = self.asked({"cmd": "try", "path": self.project, "command": "echo begun; sleep 30", "seconds": 1}, "tried")
        self.assertEqual((late["exit"], late["timed_out"], late["output"], late["limit"]), (None, True, "begun\n", 1.0))
        self.assertLess(late["seconds"], 20)

    def test_a_change_can_be_run_before_it_is_written(self):
        run = self.run_task("Change it.", self.CHANGE)["run"]
        look = "cat NOTES.md && python3 -c \"from pkg.core import one; print('one is', one())\""
        tried = self.asked({"cmd": "try", "path": self.project, "command": look, "id": run["id"]}, "tried")
        self.assertEqual((tried["exit"], tried["output"], tried["with_change"], tried["files"]),
                         (0, "made in the box\none is 2\n", run["id"], 3))
        self.assertFalse(os.path.exists(os.path.join(self.project, "NOTES.md")))       # the folder does not have the change
        self.assertEqual(self.read("pkg", "core.py"), "def one():\n    return 1\n")
        without = self.asked({"cmd": "try", "path": self.project, "command": "python3 -c \"from pkg.core import one; print(one())\""}, "tried")
        self.assertEqual((without["output"], without["with_change"]), ("1\n", None))
        # once it is written, the folder holds it, and nothing is laid over
        self.asked({"cmd": "apply", "id": run["id"]}, "applied")
        written = self.asked({"cmd": "try", "path": self.project, "command": look, "id": run["id"]}, "tried")
        self.assertEqual((written["output"], written["with_change"], written["files"]), ("made in the box\none is 2\n", None, 3))

    def test_a_change_is_not_laid_over_a_folder_that_has_moved_on(self):
        run = self.run_task("Change it.", self.CHANGE)["run"]
        with open(os.path.join(self.project, "pkg", "core.py"), "a") as f:
            f.write("# edited since\n")
        refused = self.asked({"cmd": "try", "path": self.project, "command": "ls", "id": run["id"]}, "tried")
        self.assertEqual((refused["type"], refused["cmd"], refused["problems"]),
                         ("refused", "try", ["pkg/core.py was changed on disk after the run began"]))
        other = self.new_project("other")
        elsewhere = self.asked({"cmd": "try", "path": other, "command": "ls", "id": run["id"]}, "tried")
        self.assertIn("that run was made for another folder", elsewhere["message"])
        for request, said in (({"cmd": "try", "path": self.project, "command": "  "}, "the command is missing"),
                              ({"cmd": "try", "path": os.path.join(self.home.name, "nowhere"), "command": "ls"}, "not a folder"),
                              ({"cmd": "try", "path": self.project, "command": "ls", "id": "code-19990101-000000"}, "there is no such run"),
                              ({"cmd": "try", "path": self.project, "command": "ls", "seconds": "long"}, "seconds is a number")):
            got = self.asked(request, "tried")
            self.assertEqual(got["type"], "refused", request)
            self.assertIn(said, got["message"], request)

    def test_a_command_in_the_box_can_be_stopped(self):
        at = len(self.pipe.lines)
        self.engine.handle({"cmd": "try", "path": self.project, "command": "sleep 60"})
        self.pipe.wait("phase", after=at)
        deadline = time.monotonic() + 20
        while (self.engine._trying or {}).get("box") is None and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)
        busy = self.asked({"cmd": "try", "path": self.project, "command": "ls"}, "nothing-else")
        self.assertIn("a command is running in the box already", busy["message"])
        self.engine.handle({"cmd": "stop"})
        tried, _ = self.pipe.wait("tried", after=at)
        self.assertEqual((tried["stopped"], tried["exit"], tried["error"]), (True, None, None))
        self.assertLess(tried["seconds"], 30)
        self.assertIsNone(self.engine._trying)

    def said(self, message: str, sub: list[str], root: list[str] = (), **more) -> tuple[dict, list[dict]]:
        """Send a message without saying what it is. (How it ended, every event it made but the clock.)"""
        test_ask.StandInModel.replies = {"root": list(root), "sub": list(sub)}
        at = len(self.pipe.lines)
        self.assertTrue(self.engine.handle({"cmd": "run", "path": self.project, "task": message, "pace": "fast",
                                            "test": "python3 -c pass", **more}))
        end, upto = self.pipe.wait("result", "refused", "said", after=at)
        return end, [e for e in self.pipe.events()[at:upto] if e["type"] != "clock"]

    def test_talk_is_answered_as_talk_and_nothing_is_run(self):
        end, events = self.said("hey", ["CHAT", "Hello. Tell me what to change, or ask about the code."])
        self.assertEqual([e["type"] for e in events if e["type"] != "text"], ["phase", "phase", "taken", "said"])
        self.assertEqual((events[2]["as"], end["text"], end["stopped"]), ("chat", "Hello. Tell me what to change, or ask about the code.", False))
        self.assertEqual("".join(e["piece"] for e in events if e["type"] == "text"), end["text"])
        self.assertFalse(os.path.exists(os.path.join(self.home.name, "changes")))     # no run, no box, nothing saved
        self.assertFalse(os.path.exists(os.path.join(self.home.name, "asks")))
        sort, talk = test_ask.StandInModel.seen[-2:]
        self.assertIn(engine.SORT_SYSTEM, sort["prompt"])
        self.assertTrue(sort["prompt"].endswith("hey<|im_end|>\n" + rlm_tail()) and (sort["n_predict"], sort["id_slot"]) == (8, 1))
        self.assertIn(engine.TALK_SYSTEM, talk["prompt"])
        self.assertNotIn("def one()", talk["prompt"])                    # the folder was not read for it
        # the next talk is given the talk before it
        self.said("thanks", ["chat.", "You are welcome."])
        self.assertIn("Hello. Tell me what to change, or ask about the code.<|im_end|>", test_ask.StandInModel.seen[-1]["prompt"])
        self.assertEqual(len(self.engine.talk), 4)

    def test_a_question_is_answered_by_a_run_that_changes_nothing(self):
        answer = [block('print(context.count("return"))'), block('answer["content"] = "It returns 1."\nanswer["ready"] = True')]
        end, events = self.said("what does one() return?", ["QUESTION"], root=answer)
        kinds = [e["type"] for e in events if e["type"] != "text"]
        self.assertEqual(kinds[:4], ["phase", "phase", "taken", "started"])
        self.assertEqual((events[2]["as"], events[3]["kind"], events[3]["of"]), ("question", "question", 12))
        self.assertEqual((end["type"], end["kind"], end["result"]["answer"], end["result"]["diff"], end["files"]),
                         ("result", "question", "It returns 1.", "", []))
        self.assertTrue(end["run"]["id"].startswith("ask-"))
        self.assertFalse(os.path.exists(os.path.join(self.home.name, "changes")))
        self.assertEqual(self.asked({"cmd": "apply", "id": end["run"]["id"]}, "applied")["type"], "refused")   # there is nothing to write
        # the task after it is told of the question, and that it changed nothing
        self.run_task("Change it.", self.CHANGE)
        changes = sorted(os.listdir(os.path.join(self.home.name, "changes")))
        with open(os.path.join(self.home.name, "changes", changes[0])) as f:
            note = json.load(f)["session_note"]
        self.assertIn("1. Task: what does one() return? Result: It returns 1. (a question: nothing was changed)", note)

    def test_a_task_is_a_run_as_before_and_an_answer_that_is_no_word_of_the_three_is_talk(self):
        end, events = self.said("Change it.", ["Change"], root=self.CHANGE)
        self.assertEqual((events[2]["as"], end["type"], end["kind"]), ("change", "result", "change"))
        self.assertEqual(end["files"], [["changed", "pkg/core.py", 1, 1], ["added", "NOTES.md", 1, 0]])
        end, events = self.said("do the thing", ["I think the user wants something.", "Say what to change."])
        self.assertEqual((events[2]["as"], end["type"], end["text"]), ("chat", "said", "Say what to change."))   # the mistake that costs least
        for words, kind in (("QUESTION", "question"), (" change.\n", "change"), ("**CHAT**", "chat"), ("", "chat"), ("Sure! CHANGE", "change"),
                            ("The user wants a change made", "chat")):          # the word, among the first three; not a sentence about it
            client = type("C", (), {"apply_template": lambda s, m, thinking=False: "p", "generate": lambda s, p, n, o: {"text": words}})()
            self.assertEqual(engine.sorted_as(client, "x"), kind, words)

    def test_nothing_is_loaded_for_a_message_while_the_box_cannot_be_used(self):
        self.engine._box_ready = lambda: (False, "Docker is not running. Start it with: docker desktop start")
        end, events = self.said("hey", ["CHAT", "Hello."])
        self.assertEqual((end["type"], end["message"], [e["type"] for e in events]), ("refused", "Docker is not running. Start it with: docker desktop start", ["refused"]))
        self.assertEqual(test_ask.StandInModel.replies["sub"], ["CHAT", "Hello."])   # the model was not asked anything

    def test_a_limit_given_with_the_task_holds_for_that_run_only(self):
        result = self.run_task("Change it.", ["Let me think.", "Still thinking."], turns=1)
        self.assertEqual((result["result"]["stop"], result["result"]["turns"]), ("turn limit", 1))
        started = next(e for e in self.pipe.events() if e["type"] == "started")
        self.assertEqual(started["of"], 1)
        self.assertEqual(self.engine.base_cfg["code"]["max_turns"], 20)

    def test_what_is_refused(self):
        for request, said in (({"cmd": "dance"}, "not a request this engine knows"),
                              ({"cmd": "run", "path": self.project, "task": "   "}, "the task is missing"),
                              ({"cmd": "run", "path": self.project, "task": "x", "model": "large"}, "the model is one of"),
                              ({"cmd": "run", "path": self.project, "task": "x", "turns": "many"}, "turns and minutes are numbers"),
                              ({"cmd": "run", "path": os.path.join(self.home.name, "nowhere"), "task": "x"}, "not found"),
                              ({"cmd": "apply", "id": "code-19990101-000000"}, "there is no such run"),
                              ({"cmd": "undo", "id": "ask-19990101-000000"}, "there is no such run")):
            refused = self.asked(request, "result", "applied", "undone")
            self.assertEqual((refused["type"], refused["cmd"]), ("refused", request["cmd"]), request)
            self.assertIn(said, refused["message"], request)
        self.assertEqual([e["type"] for e in self.pipe.events() if e["type"] in ("started", "phase")], [])     # nothing began

    def test_no_run_while_another_bonsai_has_the_model(self):
        self.engine.model_server.client.healthy = lambda: True         # the window's chat holds it
        refused = self.asked({"cmd": "run", "path": self.project, "task": "x"}, "result")
        self.assertIn("bonsai's window is holding the model", refused["message"])
        self.engine.model_server.client.healthy = lambda: False
        self.engine._model_in_use = lambda cfg: True                   # a server this session did not start answers on a run's port
        refused = self.asked({"cmd": "run", "path": self.project, "task": "x"}, "result")
        self.assertIn("Another bonsai has the model loaded", refused["message"])
        self.assertIn("bin/bonsai --stop-server", refused["message"])

    def test_quit_is_the_last_request(self):
        self.assertFalse(self.engine.handle({"cmd": "quit"}))


class OverARealPipe(unittest.TestCase):
    """`python3 -m bonsai.engine` as the command-line program starts it."""

    def test_only_events_are_written_to_the_pipe_and_quit_ends_it(self):
        import tempfile
        with tempfile.TemporaryDirectory() as home:
            env = dict(os.environ, BONSAI_HOME=home, PYTHONPATH=ROOT)
            done = subprocess.run([sys.executable, "-m", "bonsai.engine"], input='not json\n{"cmd": "dance"}\n[1]\n\n{"cmd": "quit"}\n',
                                  capture_output=True, text=True, timeout=60, env=env, cwd=home)
            self.assertEqual(done.returncode, 0, done.stderr)
            events = [json.loads(line) for line in done.stdout.splitlines()]
            self.assertEqual([e["type"] for e in events], ["hello", "refused", "refused", "refused", "bye"])
            self.assertEqual(events[0]["home"], home)
            self.assertIn("one JSON object on a line", events[1]["message"])

    def test_it_ends_when_the_other_end_goes_away(self):
        import tempfile
        with tempfile.TemporaryDirectory() as home:
            env = dict(os.environ, BONSAI_HOME=home, PYTHONPATH=ROOT)
            done = subprocess.run([sys.executable, "-m", "bonsai.engine"], input="", capture_output=True, text=True, timeout=60,
                                  env=env, cwd=home)
            self.assertEqual((done.returncode, [json.loads(line)["type"] for line in done.stdout.splitlines()]), (0, ["hello", "bye"]))

    def test_it_takes_no_arguments(self):
        done = subprocess.run([sys.executable, "-m", "bonsai.engine", "--help"], capture_output=True, text=True, timeout=60,
                              env=dict(os.environ, PYTHONPATH=ROOT))
        self.assertEqual((done.returncode, done.stdout), (2, ""))
        self.assertIn("takes no arguments", done.stderr)


if __name__ == "__main__":
    unittest.main()
