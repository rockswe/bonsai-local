#!/usr/bin/env python3
"""The command-line program, start to finish, at a terminal that nobody sees. No model, no Docker.

    cli/build.sh && python3 cli/check.py            # every check
    python3 cli/check.py --show                     # ...and the screen after each step

The program runs at a pseudo-terminal, keys are typed into it, and what it draws is read by a small
terminal of this file's own, so a check is about the screen as a person would see it. Behind the
program is bonsai's engine with the stand-ins of measure/cli_standin.py: a model that writes canned
replies and a "box" that runs those and nothing else. Everything between is real: the pipe, the
loop, what is saved, the checks before a file is written, undo.
"""

from __future__ import annotations

import argparse
import codecs
import fcntl
import os
import pty
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "cli" / "target" / "release" / "bonsai"
STANDIN = ROOT / "measure" / "cli_standin.py"


class Screen:
    """As much of a terminal as the program uses: where the cursor is, and what is on each row."""

    def __init__(self, columns: int = 100, rows: int = 40):
        self.columns, self.rows = columns, rows
        self.lines: list[list[str]] = [[]]
        self.row = self.col = 0
        self.pending = ""
        self.unknown: list[str] = []

    def feed(self, text: str) -> None:
        text = self.pending + text
        self.pending = ""
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "\x1b":
                m = re.match(r"\x1b\[([0-9;?]*)([A-Za-z~])", text[i:])
                if not m:
                    if re.fullmatch(r"\x1b(\[[0-9;?]*)?", text[i:]):
                        self.pending = text[i:]         # the rest of it has not come yet (a color can be 40 characters)
                        return
                    self.unknown.append(repr(text[i:i + 6]))
                    i += 1
                    continue
                self.escape(m.group(1), m.group(2))
                i += m.end()
                continue
            if ch == "\r":
                self.col = 0
            elif ch == "\n":
                self.row += 1
                while self.row >= len(self.lines):
                    self.lines.append([])
            elif ch >= " ":
                line = self.lines[self.row]
                while len(line) < self.col:
                    line.append(" ")
                if self.col < len(line):
                    line[self.col] = ch
                else:
                    line.append(ch)
                self.col += 1
                if self.col == self.columns + 1:
                    self.unknown.append(f"row {self.row} ran past the right edge: {''.join(line)[:50]!r}...")
            i += 1

    def escape(self, args: str, kind: str) -> None:
        n = int(args) if args.isdigit() else 1
        if kind == "m" or args.startswith("?"):
            return                                       # colors, and marks for pasted text
        if kind == "A":
            self.row = max(0, self.row - n)
        elif kind == "C":
            self.col += n
        elif kind == "K" and args == "2":
            self.lines[self.row] = []
        elif kind == "J" and args == "":
            del self.lines[self.row][self.col:]
            del self.lines[self.row + 1:]
        elif kind == "J" and args == "2":
            self.lines = [[]]
            self.row = self.col = 0
        elif kind == "H":
            self.row = self.col = 0
        else:
            self.unknown.append(f"ESC[{args}{kind}")

    def text(self) -> str:
        return "\n".join("".join(line).rstrip() for line in self.lines)


class Session:
    """The program at a pseudo-terminal."""

    def __init__(self, home: str, folder: str, *args: str, standin: tuple[str, ...] = (), columns: int = 100, rows: int = 40,
                 show: bool = False, env: dict | None = None):
        self.screen, self.show = Screen(columns, rows), show
        env = {**os.environ, "BONSAI_ENGINE": " ".join([sys.executable, str(STANDIN), "--home", home, *standin]),
               "TERM": "xterm-256color", "PAGER": "cat", **(env or {})}
        env.pop("NO_COLOR", None)
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(folder)
            os.execve(str(BINARY), [str(BINARY), *args], env)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
        self.raw = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")    # a character may come in two pieces

    def read(self, seconds: float = 0.05) -> None:
        end = time.monotonic() + seconds
        while True:
            left = end - time.monotonic()
            ready, _, _ = select.select([self.fd], [], [], max(0.0, left))
            if not ready:
                return
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                return
            if not data:
                return
            text = self.decoder.decode(data)
            self.raw += text
            self.screen.feed(text)

    def wait(self, what: str, seconds: float = 20.0, gone: bool = False) -> str:
        """Until `what` is on the screen (or, with `gone`, no longer is). Returns the screen."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.read(0.05)
            if (what in self.screen.text()) != gone:
                self.read(0.15)                          # and what follows it at once
                if self.show:
                    print(f"\n{'=' * 30} after {'no ' if gone else ''}{what!r}\n{self.screen.text()}\n{'=' * 30}")
                return self.screen.text()
        raise AssertionError(f"{'still' if gone else 'not'} on the screen after {seconds:g} s: {what!r}\n--- the screen:\n{self.screen.text()}")

    def wait_times(self, what: str, times: int, seconds: float = 20.0) -> str:
        """Until `what` is on the screen this many times. Returns the screen."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.read(0.05)
            if self.screen.text().count(what) >= times:
                self.read(0.15)
                return self.screen.text()
        raise AssertionError(f"not {times} times on the screen after {seconds:g} s: {what!r}\n--- the screen:\n{self.screen.text()}")

    def type(self, keys: str) -> None:
        os.write(self.fd, keys.encode())
        self.read(0.1)

    def last_line(self) -> str:
        return self.screen.text().rstrip("\n").split("\n")[-1]

    def typed_rows(self) -> list[str] | None:
        """The rows of text on the line that is typed; None if that line is not what the screen ends with."""
        lines = self.screen.text().rstrip("\n").split("\n")
        at = self.screen.row                             # the cursor is in the text, and under the text there is one line
        if at >= len(lines) - 1:
            return None
        while at > 0 and not lines[at].startswith("> "):
            at -= 1
        if not lines[at].startswith("> ") or any(line[:2].strip() for line in lines[at + 1:-1]):
            return None                                  # no mark, or a row after it that does not begin under the text
        return [line[2:] for line in lines[at:-1]]       # without the mark or the space under it

    def typed(self) -> str | None:
        """What stands on the line that is typed ("" if only its dim words do)."""
        rows = self.typed_rows()
        if rows is None:
            return None
        text = "\n".join(rows)
        return "" if text == "say what you want changed, or /help for command list" else text

    def end(self, seconds: float = 10.0) -> int:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.read(0.05)
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                return os.waitstatus_to_exitcode(status)
        os.kill(self.pid, signal.SIGKILL)
        raise AssertionError(f"the program did not end\n--- the screen:\n{self.screen.text()}")


def project(folder: Path) -> None:
    (folder / "pkg").mkdir(parents=True)
    (folder / "README.md").write_text("# proj\n")
    (folder / "pkg" / "core.py").write_text("def one():\n    return 1\n")


CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


@check
def a_task_from_the_prompt_to_the_folder_and_back(home, folder, show):
    s = Session(home, folder, show=show)
    s.wait("or /help for command list")
    s.wait("2 files, 31 characters")                                             # what the folder holds is written into the head ...
    screen = s.wait("GPU      Standin M3 Pro (14) @ 1.38 GHz · 1% in use")       # ... and so is how the machine is, a moment later
    for part in ("Standin_Model-9B-Q4_K_M · mode box", "Memory   12.45 GiB / 18.00 GiB (69%)", "Battery  100%, on power",
                 "CPU      Standin M3 Pro (11) @ 4.06 GHz · 4% in use", "Heat     CPU 44 °C · GPU 38 °C · fans off"):
        assert part in screen, f"{part!r} is not on the screen:\n{screen}"
    assert re.search(r"Disk     [\d.]+ GiB / [\d.]+ GiB \(\d+%\)", screen), screen   # the disk is this machine's own
    assert len(re.findall(r"  [█▀]▀▀ [█▀]   [█▀]$", screen, re.M)) == 1 and screen.count("or /help for command list") == 1, screen   # drawn again in its place, not twice
    assert re.search(r"  [█▀]▄▄ [█▀]▄▄ [█▀]  v\d+\.\d+\.\d+$", screen, re.M), screen   # "cli" in squares beside the tree (a cell of two colors is an upper half over a ground), and after it the version
    assert re.search(r"/proj · 2 files, 31 characters$", screen, re.M), screen   # the folder and what it holds, on one line
    assert "▄███▄▄▄▄▄" in screen and not re.search("[╭╮╰╯]", screen), screen     # the tree, and no lines around it or around what is typed
    assert "/help lists the commands." not in screen and "Shift-Tab changes the mode." not in screen, screen   # both are said once, at the line that is typed
    assert "\n⏵⏵ mode box: a change is run in the box first, then you are asked" in screen, screen   # at the left edge, as the mark above it
    assert s.typed() == "", s.screen.text()
    s.type("Add a notes file.\r")
    screen = s.wait("Write this to")
    for part in ("● I'll list the project's files first.", "  → Listed the files", "  ⎿ 1 line", "● A note file is added, and the tests are run.",
                 "  → Wrote NOTES.md · Ran the tests", "  ✓ the tests pass", "● Done", "  A file NOTES.md was added. Nothing else was changed.", "  1 added (+1 −0)",
                 "   A NOTES.md  +1 −0", "  +Added by the stand-in for the model.", "✓ exit code 0: every test passed"):
        assert part in screen, f"{part!r} is not on the screen:\n{screen}"
    assert "esc to stop" not in screen, screen                                 # the line that says what is going on is gone
    assert "print(list_files())" not in screen and "Turn 1 of 20" not in screen, screen   # in short: no code, no count of turns
    assert "Gave its answer" not in screen, screen                             # the answer follows at once and says so itself
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))                # nothing is written before the yes
    s.type("y")
    s.wait("✓ Written: added NOTES.md")
    assert Path(folder, "NOTES.md").read_text() == "Added by the stand-in for the model.\n"
    s.type("/undo\r")
    s.wait("✓ Taken back: removed NOTES.md")
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))
    s.type("/undo\r")
    s.wait("Nothing was written in this session.")
    s.type("/apply\r")                                                           # the folder is as the run found it: it can be written again
    s.wait("✓ Written: added NOTES.md")
    s.type("/apply\r")
    s.wait("That change is in the folder already.")
    s.type("/quit\r")
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown


@check
def a_change_that_is_not_wanted_is_not_written_and_can_be_looked_at_again(home, folder, show):
    s = Session(home, folder, show=show)
    s.wait("or /help for command list")
    s.type("Add a notes file.\r")
    s.wait("Write this to")
    s.type("d")                                                                  # the whole diff, then the question again
    screen = s.wait_times("Write this to", 2)
    assert screen.count("+Added by the stand-in for the model.") == 2, screen
    s.type("n")
    s.wait("Not written. /apply writes it later")
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))
    s.type("/runs\r")
    screen = s.wait("/diff n shows one of them")
    assert re.search(r" 1  \d\d-\d\d \d\d:\d\d  Add a notes file\. +1 file \+1 −0\n", screen), screen
    s.type("/diff 1\r")
    s.wait("+Added by the stand-in for the model.")
    s.type("/apply 1\r")
    s.wait("Task: Add a notes file.")
    s.wait("Write this to")
    s.type("y")
    s.wait("✓ Written: added NOTES.md")
    assert os.path.exists(os.path.join(folder, "NOTES.md"))
    s.type("/runs\r")
    s.wait("1 file +1 −0, written")
    s.type("\x04")                                                               # Ctrl-D on an empty line
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown


@check
def the_next_task_is_told_of_the_one_before(home, folder, show):
    import json
    s = Session(home, folder, show=show)
    s.wait("or /help for command list")
    s.type("Add a notes file.\r")
    s.wait("Write this to")
    s.type("y")
    s.wait("✓ Written")
    s.type("now say more in it\r")
    s.wait("Nothing was changed in the copy.")                                   # the stand-in writes the same file again
    s.type("/clear\r")
    s.wait("or /help for command list")
    s.type("and a third\r")
    s.wait("Nothing was changed in the copy.")
    s.type("/quit\r")
    assert s.end() == 0
    saved = sorted(Path(home, "changes").glob("*.json"))
    first, second, third = (json.loads(p.read_text()) for p in saved)
    assert (first["task"], first.get("session_note")) == ("Add a notes file.", None)
    assert second["task"] == "now say more in it"                                # the saved run names the task as it was typed
    assert "1. Task: Add a notes file. Result: A file NOTES.md was added. Nothing else was changed. (written to the folder)" in second["session_note"]
    assert second["history"][1]["content"].count("Earlier in this session") == 1  # ...and the model was told
    assert third.get("session_note") is None and "Earlier in this session" not in third["history"][1]["content"]   # /clear forgot them


@check
def a_run_is_stopped_with_escape(home, folder, show):
    s = Session(home, folder, standin=("--speed", "4"), show=show)
    s.wait("or /help for command list")
    s.type("a slow one\r")
    s.wait("turn 1 of 20")                                                       # in the line that says what is going on
    s.wait("esc to stop")
    s.type("\x1b")
    s.wait("Stopped before the model had finished.", seconds=30)
    assert s.typed() == "", s.screen.text()
    assert "Write this to" not in s.screen.text()
    s.type("\x03")
    s.wait("Ctrl-C again to leave")
    s.type("\x03")
    assert s.end() == 0


@check
def a_run_stopped_after_it_changed_something_is_kept_and_not_written(home, folder, show):
    s = Session(home, folder, standin=("--speed", "6"), show=show)
    s.wait("or /help for command list")
    s.type("a slow one\r")
    s.wait("✓ the tests pass", seconds=60)                                       # the second turn added a file in the copy
    s.type("\x03")                                                               # Ctrl-C stops a run as Escape does
    screen = s.wait("Not written, because the run was stopped", seconds=30)
    assert "● Stopped before the model had finished." in screen and " A NOTES.md  +1 −0" in screen, screen
    assert "Write this to" not in screen and s.typed() == "", screen
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))
    s.type("/apply\r")                                                           # ...and written when it is asked for
    s.wait("✓ Written: added NOTES.md")
    s.type("/quit\r")
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown


@check
def a_command_is_run_in_the_box_and_a_change_is_tried_before_it_is_written(home, folder, show):
    s = Session(home, folder, show=show)
    s.wait("or /help for command list")
    s.type("/run python3 -m pkg.core\r")
    screen = s.wait("✓ ended with exit code 0")
    assert "the stand-in ran nothing; it was asked for: python3 -m pkg.core" in screen, screen
    assert "files in the copy: ['README.md', 'pkg/core.py']" in screen, screen           # the folder as it is now
    s.wait("on a copy of 2 text files.")
    s.wait("Nothing it did reached this machine")
    assert s.typed() == "", s.screen.text()
    s.type("Add a notes file.\r")
    s.wait("Write this to")
    s.type("r")                                                                  # try it before it is written
    s.wait("What to run, on a copy with this change laid over it?")
    assert s.typed() == "python3 -m pkg.core", s.screen.text()         # what was run last is offered (at first: the tests' command)
    s.type("\x15cat NOTES.md\r")
    screen = s.wait("with this change laid over them")
    assert "files in the copy: ['NOTES.md', 'README.md', 'pkg/core.py']" in screen, screen   # the change is in the copy ...
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))                  # ... and not in the folder
    s.wait_times("Write this to", 2)                                             # and the question is asked again
    s.type("r")
    s.wait_times("What to run, on a copy", 2)
    assert s.typed() == "cat NOTES.md", s.screen.text()                # what was run last is offered
    s.type("\x1b")                                                               # Esc: back to the question
    s.wait_times("Write this to", 3)
    s.type("r")
    s.wait_times("What to run, on a copy", 3)
    s.type("\x15it will fail\r")
    s.wait("✗ ended with exit code 1")
    s.wait_times("Write this to", 4)
    s.type("n")
    s.wait("Not written.")
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))
    s.type("/run sleep 100\r")
    s.wait("Running it in the box")
    s.type("\x1b")
    s.wait("● Stopped. Its box is gone.")
    assert s.typed() == "", s.screen.text()
    s.type("/run\r")
    s.wait("/run needs a command")
    s.type("/box\r")
    screen = s.wait("no other folder, gone afterwards")
    assert "proj/ ──text files, copied──▶  /work/project, in memory" in screen, screen
    s.type("/quit\r")
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown
    env = dict(os.environ, BONSAI_ENGINE=f"{sys.executable} {STANDIN} --home {home}")
    once = subprocess.run([str(BINARY), "-C", folder, "box", "run", "python3", "-c", "print('a b')"], env=env, capture_output=True, text=True, timeout=60)
    assert once.returncode == 0 and "it was asked for: python3 -c 'print('\\''a b'\\'')'" in once.stdout, once
    assert "✓ ended with exit code 0" in once.stderr and "\x1b" not in once.stdout + once.stderr, once
    failing = subprocess.run([str(BINARY), "-C", folder, "box", "run", "this will fail"], env=env, capture_output=True, text=True, timeout=60)
    assert failing.returncode == 1 and "✗ ended with exit code 1" in failing.stderr, failing


@check
def the_mode_says_what_happens_to_a_change(home, folder, show):
    s = Session(home, folder, show=show)
    screen = s.wait("or /help for command list")
    assert "⏵⏵ mode box:" in screen and "mode box: a change is run in the box first" in screen, screen   # the box is the default
    s.type("Add a notes file.\r")
    screen = s.wait("Write this to")
    # before the question, the change was run in the box, on a copy that has it, without being asked for
    assert "In the box first, on a copy with this change: pytest (/mode changes this)" in screen, screen
    assert "it was asked for: pytest" in screen and "files in the copy: ['NOTES.md', 'README.md', 'pkg/core.py']" in screen, screen
    assert screen.index("it was asked for: pytest") < screen.index("Write this to"), screen
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))
    s.type("\r")                                                                 # Enter at the question is no
    s.wait("Not written.")
    s.type("/mode\r")
    screen = s.wait("/mode NAME changes it")
    for part in ("Now: mode box:", "  ask     the change is shown and you are asked", "  yes     the change is written without asking"):
        assert part in screen, f"{part!r} is not on the screen:\n{screen}"
    assert "What is run: the tests' command (pytest)" in " ".join(screen.split()), screen
    s.type("/mode box python3 -m pkg.core\r")
    s.wait("python3 -m pkg.core.")
    s.type("again\r")
    s.wait("it was asked for: python3 -m pkg.core")
    s.wait_times("Write this to", 2)
    s.type("n")
    s.wait_times("Not written.", 2)
    s.type("/mode ask\r")
    s.wait("mode ask: the change is shown and you are asked.")
    s.type("once more\r")
    screen = s.wait_times("Write this to", 3)
    assert screen.count("In the box first") == 2, screen                         # nothing was run this time
    s.type("n")
    s.wait_times("Not written.", 3)
    s.type("/mode no\r")
    s.wait("mode no: the change is shown and kept")
    s.type("and again\r")
    s.wait("mode no: not written. /apply writes it")
    assert s.screen.text().count("Write this to") == 3 and s.typed() == "", s.screen.text()
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))
    s.type("\x1b[Z")                                                             # Shift-Tab: the next mode
    s.wait("⏵⏵ mode yes: changes are written without asking")
    s.type("write it\r")
    s.wait("mode yes: written without asking. /undo takes it back.")
    s.wait("✓ Written: added NOTES.md")
    assert s.screen.text().count("Write this to") == 3, s.screen.text()          # it was not asked
    assert os.path.exists(os.path.join(folder, "NOTES.md"))
    s.type("/undo\r")
    s.wait("✓ Taken back: removed NOTES.md")
    s.type("\x1b[Z")                                                             # and round to the first again
    s.wait("⏵⏵ mode box: a change is run in the box first")
    s.type("/mode fast\r")
    s.wait("The mode is one of: box, ask, diff, no, yes.")
    s.type("/status\r")
    s.wait("· mode: box")
    s.type("/system\r")                                                          # the machine, asked again
    screen = s.wait("Measured just now, with macmon.")
    for part in ("  Memory   12.45 GiB / 18.00 GiB (69%) · 1.00 GiB swapped out", "  CPU      Standin M3 Pro (11) @ 4.06 GHz · 4% in use",
                 "  Heat     CPU 44 °C · GPU 38 °C · fans off", "  Power    12.7 W"):
        assert part in screen, f"{part!r} is not on the screen:\n{screen}"
    assert s.typed() == "", screen
    s.type("/quit\r")
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown
    # without the prompt: the box first there too, unless the mode says otherwise
    env = dict(os.environ, BONSAI_ENGINE=f"{sys.executable} {STANDIN} --home {home}")
    first = subprocess.run([str(BINARY), "-C", folder, "-p", "Add a notes file."], env=env, capture_output=True, text=True, timeout=60)
    assert first.returncode == 0 and "In the box first, on a copy with this change: pytest" in first.stderr, first
    assert "it was asked for: pytest" in first.stderr and "Not written. To write it: bonsai apply" in first.stderr, first.stderr
    plain = subprocess.run([str(BINARY), "-C", folder, "--mode", "ask", "-p", "Add a notes file."], env=env, capture_output=True, text=True, timeout=60)
    assert plain.returncode == 0 and "In the box first" not in plain.stderr, plain.stderr
    never = subprocess.run([str(BINARY), "-C", folder, "--mode", "no", "--yes", "-p", "Add a notes file."], env=env, capture_output=True, text=True, timeout=60)
    assert never.returncode == 0 and "✓ Written" in never.stderr, never.stderr     # --yes is a yes, whatever the mode
    assert os.path.exists(os.path.join(folder, "NOTES.md"))
    started = Session(home, folder, "--mode", "diff", show=show)
    assert "⏵⏵ mode diff:" in started.wait("or /help for command list")
    started.type("/quit\r")
    assert started.end() == 0


@check
def talk_is_answered_a_question_is_answered_and_only_a_task_changes_anything(home, folder, show):
    s = Session(home, folder, show=show)
    s.wait("or /help for command list")
    s.type("hey\r")
    screen = s.wait("● This is the stand-in for the model")                      # the model's own words, and nothing else
    s.wait("esc to stop", gone=True)
    screen = s.screen.text()
    for never in ("Listed the files", "Write this to", "In the box first", "Done", "Testing the box"):
        assert never not in screen, f"{never!r} is on the screen after talk:\n{screen}"
    assert s.typed() == "", screen
    assert not os.path.exists(os.path.join(home, "changes")) and not os.path.exists(os.path.join(home, "asks"))   # no run was made
    s.type("what does one return?\r")
    s.wait("Taken as a question: it is answered, and nothing is changed.")
    screen = s.wait("● Answer")
    assert "It is the text that was handed over" in screen and "Asked the model about a piece of the text" in screen, screen
    s.wait("esc to stop", gone=True)
    screen = s.screen.text()
    assert "Write this to" not in screen and "Nothing was changed in the copy" not in screen and s.typed() == "", screen
    assert len(os.listdir(os.path.join(home, "asks"))) == 1 and not os.path.exists(os.path.join(home, "changes"))
    s.type("/code hey\r")                                                        # said outright: a task, whatever it looks like
    s.wait("Write this to")
    s.type("n")
    s.wait("Not written.")
    s.type("/ask Add a notes file.\r")                                           # and a question, whatever it looks like
    s.wait_times("● Answer", 2)
    s.wait("esc to stop", gone=True)
    assert s.screen.text().count("Write this to") == 1, s.screen.text()
    assert len(os.listdir(os.path.join(home, "asks"))) == 2
    s.type("/verbose\r")
    s.wait("Every turn is shown in full from now on")
    s.type("Add a notes file.\r")
    screen = s.wait_times("Write this to", 2)
    for part in ("● Turn 1 of 20", "  │ print(list_files())", "  ⎿ ['README.md', 'pkg/core.py']", "  │ print(run_tests())"):
        assert part in screen, f"{part!r} is not on the screen:\n{screen}"
    s.type("n")
    s.type("/verbose\r")
    s.wait("A turn is shown in short from now on")
    s.type("/ask\r")
    s.wait("/ask needs a question")
    s.type("/quit\r")
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown


@check
def escape_stops_a_model_that_is_still_reading_and_a_message_that_is_still_being_sorted(home, folder, show):
    # This stand-in reads 12 tokens a second and says nothing meanwhile, not even the first line of a reply.
    # The instructions of a run are about a thousand tokens: left alone, the first word comes after 80 seconds.
    s = Session(home, folder, standin=("--reading", "12"), show=show)
    s.wait("or /help for command list")
    s.type("/code a slow one\r")
    s.wait("The model is thinking")
    s.wait("turn 1 of 20")
    time.sleep(1.0)
    pressed = time.monotonic()
    s.type("\x1b")
    s.wait("Stopping")
    s.wait("Stopped before the model had finished.", seconds=20)
    assert time.monotonic() - pressed < 12, f"the stop took {time.monotonic() - pressed:.0f} s"
    assert s.typed() == "", s.screen.text()
    s.type("hey\r")                                                              # sorted by the model first: ten seconds of reading here
    s.wait("Reading what you said")
    time.sleep(0.5)
    pressed = time.monotonic()
    s.type("\x1b")
    s.wait("  Stopped.", seconds=20)                                             # the prompt is told, whatever it was stopped in
    assert time.monotonic() - pressed < 12, f"the stop took {time.monotonic() - pressed:.0f} s"
    s.wait("esc to stop", gone=True)
    assert s.typed() == "" and "This is the stand-in" not in s.screen.text(), s.screen.text()
    s.type("/status\r")                                                          # and the prompt goes on as before
    s.wait("· mode: box")
    s.type("/quit\r")
    assert s.end() == 0


@check
def talk_that_is_being_written_is_stopped_at_the_next_word(home, folder, show):
    s = Session(home, folder, standin=("--speed", "2"), show=show)
    s.wait("or /help for command list")
    s.type("hey\r")
    s.wait("● This is")
    s.type("\x03")                                                               # Ctrl-C stops as Escape does
    s.wait("  Stopped.", seconds=15)
    s.wait("esc to stop", gone=True)
    screen = s.screen.text()
    assert "numbers under this reply" not in screen and s.typed() == "", screen  # it did not go on to its end
    s.type("/quit\r")
    assert s.end() == 0


@check
def the_line_that_is_typed(home, folder, show):
    s = Session(home, folder, columns=60, show=show)
    s.wait("or /help for command list")
    s.type("/")
    s.wait("/help  /ask  /code  /diff  /apply  /undo  /run")
    s.type("st\t")                                                               # Tab finishes a command
    assert s.typed() == "/status", s.screen.text()
    s.type("\x15")                                                               # Ctrl-U
    s.type("x" * 130)                                                            # three rows of it; none runs past the edge
    rows = s.typed_rows()
    assert [len(r) for r in rows] == [57, 57, 16] and "".join(rows) == "x" * 130, rows   # 59 columns, 2 of them the mark or the space under it
    assert all(len(line) <= 59 for line in s.screen.text().split("\n")), s.screen.text()
    s.type("\x15")
    assert s.typed() == "", s.screen.text()
    s.type("one\\\rtwo")                                                         # a backslash before Enter: another line
    assert s.typed_rows() == ["one", "two"], s.screen.text()
    s.type("\x03")                                                               # Ctrl-C empties a line that holds something
    s.type("\x1b[200~pasted\r\nlines\x1b[201~")                                  # pasted text does not send itself
    assert s.typed_rows() == ["pasted", "lines"], s.screen.text()
    s.type("\x03")                                                               # Ctrl-C empties a line that holds something
    s.type("/nope\r")
    s.wait("There is no /nope. /help lists the commands.")
    s.type("/model\r")
    s.wait("The model is plain. Also there: adapter, abliterated.")
    s.type("/model abliterated\r")
    s.wait("The next task runs with the abliterated model.")
    s.type("/fast\r")
    s.wait("flat out from now on")
    s.type("/test python3 -m unittest\r")
    s.wait("The tests are run in the box with: python3 -m unittest")
    s.type("/status\r")
    screen = s.wait("✓ the box")
    assert "(abliterated) · fast pace" in screen and "tests: python3 -m unittest" in screen, screen
    assert "a run gets 20 turns and 30 minutes at most" in screen, screen
    s.type("!echo from-the-shell\r")
    s.wait("from-the-shell")
    s.type("/help\r")
    s.wait("Esc stops a run.")
    s.type("\x1b[A\x1b[A")                                                       # Up, twice: what was typed before
    assert s.typed() == "!echo from-the-shell", s.screen.text()
    s.type("\x15/quit\r")
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown


@check
def what_is_typed_after_an_answer_out_of_habit_is_not_a_task_and_the_last_change_stays_the_last(home, folder, show):
    s = Session(home, folder, show=show)
    s.wait("or /help for command list")
    s.type("Add a notes file.\r")
    s.wait("Write this to")
    s.type("no\r")                                                               # "no" and Enter, as at a shell's question
    s.wait("Not written. /apply writes it later")
    time.sleep(1.5)
    screen = s.screen.text()
    assert "> o" not in screen and "Starting" not in screen and s.typed() == "", screen   # the "o" was not sent as a task
    assert len(list(Path(home, "changes").glob("*.json"))) == 1
    s.type("/ask what did that change do?\r")                                    # a question in between ...
    s.wait("● Answer")
    s.wait("esc to stop", gone=True)
    s.type("/diff\r")                                                            # ... and the last change is still that change
    s.wait_times("+Added by the stand-in for the model.", 2)
    s.type("/apply\r")
    s.wait("✓ Written: added NOTES.md")
    s.type("/undo\r")
    s.wait("✓ Taken back: removed NOTES.md")
    s.type("again\r")
    s.wait_times("Write this to", 2)
    s.type("yes\r")
    s.wait_times("✓ Written: added NOTES.md", 2)
    time.sleep(1.0)
    assert s.typed() == "" and len(list(Path(home, "changes").glob("*.json"))) == 2, s.screen.text()
    s.type("/quit\r")
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown


@check
def a_text_taller_than_the_screen_code_in_talk_and_what_comes_back_from_the_history(home, folder, show):
    s = Session(home, folder, rows=30, show=show)
    s.wait("or /help for command list")
    s.type("\x1b[200~" + "\n".join(f"line {i:02d}" for i in range(60)) + "\x1b[201~")
    s.type("x")
    lines = s.screen.text().rstrip("\n").split("\n")
    top = max((i for i, line in enumerate(lines) if line.startswith("↑ line ")), default=None)
    # drawn in part, around the cursor, so that all of it is on the screen and can be drawn again in its place
    assert top is not None and len(lines) - top == 29, lines[-32:]
    assert lines[-2] == "  line 59x" and lines[-1].startswith("⏵⏵ mode box"), lines[-32:]
    s.type("\x03")
    assert s.typed() == "", s.screen.text()
    s.type("/ask why does split('\\n') miss the last line?\r")
    s.wait("● Answer")
    s.wait("esc to stop", gone=True)
    s.type("hey, how would I write a test for fib?\r")                           # talk: nothing runs its code, so it is shown
    s.wait("Run it with")
    screen = s.screen.text()
    assert "  │ class FibTest(unittest.TestCase):\n  │     def test_first_values(self):" in screen, screen
    s.type("/quit\r")
    assert s.end() == 0
    assert s.screen.unknown == [], s.screen.unknown
    s = Session(home, folder, show=show)                                         # another session: the history is read back
    s.wait("or /help for command list")
    s.type("\x1b[A\x1b[A\x1b[A")
    assert s.typed() == "/ask why does split('\\n') miss the last line?", s.screen.text()   # the backslash is not a line break
    s.type("\x15/quit\r")
    assert s.end() == 0


@check
def what_stands_in_the_way_is_said_at_the_start(home, folder, show):
    s = Session(home, folder, standin=("--box", "not-built"), show=show)
    s.wait("or /help for command list")
    screen = s.wait("! The box's image is not built yet.")
    assert "/box setup" in screen and "bin/bonsai" not in screen, screen         # named as it is called here, and on one line
    s.type("Add a notes file.\r")
    s.wait("Starting", gone=True)
    screen = s.screen.text()
    assert screen.count("The box's image is not built yet.") == 2 and screen.count("/box setup") == 2, screen
    assert "Turn 1" not in screen, screen
    assert s.typed() == "", s.screen.text()
    s.type("/quit\r")
    assert s.end() == 0


@check
def one_task_without_the_prompt(home, folder, show):
    env = dict(os.environ, BONSAI_ENGINE=f"{sys.executable} {STANDIN} --home {home}")
    done = subprocess.run([str(BINARY), "-C", folder, "-p", "Add a notes file."], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done
    assert "● Done\n  A file NOTES.md was added." in done.stdout and "  +Added by the stand-in for the model.\n" in done.stdout, done.stdout
    assert "\x1b" not in done.stdout + done.stderr                               # no colors and no drawing where nobody watches
    assert "● I'll list the project's files first." in done.stderr and "→ Listed the files" in done.stderr, done.stderr
    assert "print(list_files())" not in done.stderr and "Not written. To write it: bonsai apply code-" in done.stderr, done.stderr
    full = subprocess.run([str(BINARY), "-C", folder, "--mode", "ask", "-p", "-v", "Add a notes file."], env=env, capture_output=True, text=True, timeout=60)
    assert "● Turn 1 of 20" in full.stderr and "  │ print(list_files())" in full.stderr and "  ⎿ ['README.md', 'pkg/core.py']" in full.stderr, full.stderr
    assert not os.path.exists(os.path.join(folder, "NOTES.md"))
    listed = subprocess.run([str(BINARY), "-C", folder, "runs"], env=env, capture_output=True, text=True, timeout=60)
    assert re.search(r"  code-\d{8}-\d{6}  \d\d-\d\d \d\d:\d\d  Add a notes file\. +1 file \+1 −0\n", listed.stdout), listed.stdout
    written = subprocess.run([str(BINARY), "-C", folder, "apply", "--yes"], env=env, capture_output=True, text=True, timeout=60)
    assert written.returncode == 0 and "✓ Written: added NOTES.md" in written.stderr, written
    assert os.path.exists(os.path.join(folder, "NOTES.md"))
    again = subprocess.run([str(BINARY), "-C", folder, "-p", "--yes", "--json", "once more"], env=env, capture_output=True, text=True, timeout=60)
    import json
    events = [json.loads(line) for line in again.stdout.splitlines()]
    assert again.returncode == 2 and events[-1]["type"] == "result" and events[-1]["result"]["diff"] == "", again   # nothing changed
    assert {"started", "phase", "turn", "text", "reply", "output", "result"} <= {e["type"] for e in events}
    doctor = subprocess.run([str(BINARY), "doctor"], env=env, capture_output=True, text=True, timeout=60)
    assert doctor.returncode == 0 and "Everything bonsai needs is there." in doctor.stdout, doctor


def main() -> int:
    ap = argparse.ArgumentParser(description="The command-line program at a terminal nobody sees, with stand-ins for the model and the box.")
    ap.add_argument("--show", action="store_true", help="print the screen after each step")
    ap.add_argument("only", nargs="*", help="run only the checks whose names hold one of these words")
    args = ap.parse_args()
    if not BINARY.exists():
        print(f"{BINARY} is not built yet: cli/build.sh")
        return 2
    failed = 0
    for fn in CHECKS:
        if args.only and not any(word in fn.__name__ for word in args.only):
            continue
        work = tempfile.mkdtemp(prefix="bonsai-cli-check-")
        home, folder = os.path.join(work, "home"), os.path.join(work, "proj")
        project(Path(folder))
        started = time.monotonic()
        try:
            fn(home, folder, args.show)
            print(f"  ok      {fn.__name__.replace('_', ' ')}  ({time.monotonic() - started:.1f} s)")
        except AssertionError as e:
            failed += 1
            said = str(e)
            print(f"  FAILED  {fn.__name__.replace('_', ' ')}\n{said if len(said) < 6000 else said[:6000] + ' ...'}")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    print(f"\n{len(CHECKS) - failed} of {len(CHECKS)} hold." if not args.only else "")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
