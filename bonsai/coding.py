"""`bonsai code`: a change to a project, made by the model on a copy of it in the box.

The model gets the project twice. As one text in `context`, to search as in `bonsai ask`; and as
files on disk in the box, which its code can change and whose tests it can run. The real files are
not in the box, and the box cannot reach them.

When the run ends, the box says which files of its copy differ. That is text from a stranger: it is
checked, shown as a diff and saved. Nothing is written to the real folder until the owner says so,
and then only if every file is still as it was when the run began. The saved diff is an ordinary
patch, so `git apply` takes it as well.
"""

from __future__ import annotations

import argparse
import datetime
import difflib
import json
import os
import shlex
import shutil
import stat
import sys
import tempfile
from pathlib import Path

from . import ask, config, rlm
from .box import lockdown, selftest
from .box.box import BoxError, checked_changes, plain_path
from .client import ServerError
from .server import ServerStartError, abliterated_file, adapter_file
from .terminal import Terminal

# What the model is told before the task. No model was trained on this; it is written to be read cold.
CODE_NOTE = (
    "The context holds the files of a project. Each file begins with a line in the format "
    "`<File>: relative_path`, followed by the content of that file. The same files are on disk in the "
    "current folder, and you can change them there with the custom tools. `context` stays as the files "
    "were at the start; `read_file` shows a file as it is now.\n\n"
    "Do the task below by changing the files. Check your work with `print(run_tests())`. Change as "
    "little as the task needs, and do not change the tests unless the task asks for it. When the task is "
    "done, set `answer[\"content\"]` to one or two sentences on what you changed and set "
    "`answer[\"ready\"] = True`.\n\n"
    "Task: ")
DIFF_LINES_SHOWN = 120
FILES_LISTED = 60                 # when the diff is cut: how many of the files in the change are named, at most
LEFT_OUT_SHOWN = 20


class Refused(ValueError):
    """A change that will not be written, and why."""


# ---------------------------------------------------------------------- the changes as a diff

def _lines(text: str) -> list[str]:
    """The lines of a text, each with its line break. Only a line feed ends a line, as in git: a form
    feed or a lone carriage return inside a line stays inside it."""
    parts = text.split("\n")
    return [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def diff_text(originals: dict[str, str], changes: dict) -> str:
    """The changes as one patch in git's format: `git apply` and `patch -p1` both take it."""
    out: list[str] = []

    def one(path: str, before: str | None, after: str | None) -> None:
        out.append(f"diff --git a/{path} b/{path}\n")
        if before is None:
            out.append("new file mode 100644\n")
        if after is None:
            out.append("deleted file mode 100644\n")
        body = difflib.unified_diff(_lines(before or ""), _lines(after or ""),
                                    "/dev/null" if before is None else f"a/{path}",
                                    "/dev/null" if after is None else f"b/{path}")
        for line in body:
            # a last line without a line break needs the marker that patch programs expect
            out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")

    for path in sorted(changes["changed"]):
        one(path, originals[path], changes["changed"][path])
    for path in sorted(changes["added"]):
        one(path, None, changes["added"][path])
    for path in sorted(changes["deleted"]):
        one(path, originals[path], None)
    return "".join(out)


def by_file(diff: str) -> list[tuple[str, int, int]]:
    """(path, lines added, lines taken away) for each file of a patch that diff_text made."""
    out: list[list] = []
    in_hunk = False                    # the lines from a file's heading to its first "@@" are not content
    for line in diff.split("\n"):
        if line.startswith("diff --git a/"):                           # never content: that begins with " ", "+" or "-"
            rest = line[len("diff --git a/"):]                         # "PATH b/PATH"
            out.append([rest[:(len(rest) - 3) // 2], 0, 0])
            in_hunk = False
        elif line.startswith("@@ "):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            out[-1][1] += 1
        elif in_hunk and line.startswith("-"):
            out[-1][2] += 1
    return [(path, added, removed) for path, added, removed in out]


def counted(diff: str) -> tuple[int, int]:
    """(lines added, lines taken away) in a patch that diff_text made."""
    files = by_file(diff)
    return sum(f[1] for f in files), sum(f[2] for f in files)


def empty(changes: dict) -> bool:
    return not (changes["changed"] or changes["added"] or changes["deleted"])


def known(changes: dict, originals: dict[str, str]) -> tuple[dict, list[str]]:
    """The changes that can be told from what was sent, and the paths that cannot.

    The box may only say "changed" or "deleted" of a file it was given, and "added" of one it was
    not. Anything else is left out here, as a path is that is not plain."""
    out = {"changed": {}, "added": {}, "deleted": [], "skipped": list(changes.get("skipped") or [])}
    odd = list(changes.get("refused") or [])
    for path, text in changes["changed"].items():
        if path in originals and plain_path(path):
            out["changed"][path] = text
        else:
            odd.append(path)
    for path, text in changes["added"].items():
        if path not in originals and plain_path(path):
            out["added"][path] = text
        else:
            odd.append(path)
    for path in changes["deleted"]:
        if path in originals and plain_path(path):
            out["deleted"].append(path)
        else:
            odd.append(path)
    return out, odd


# ---------------------------------------------------------------------- writing them to the real folder

def _target(folder: Path, path: str) -> Path:
    """Where a change goes in the real folder. Refuses a path that could land anywhere else."""
    if not plain_path(path):
        raise Refused(f"{path!r} is not a plain path inside the folder")
    here = folder
    for part in path.split("/")[:-1]:
        here = here / part
        if here.is_symlink() or (here.exists() and not here.is_dir()):
            raise Refused(f"{path}: {here.relative_to(folder)} is a link or not a folder")
    target = folder / path
    if target.is_symlink():
        raise Refused(f"{path} is a link")
    return target


def _now(target: Path) -> str | None:
    """The file's text as it is on disk now; None if it is not there or not text."""
    try:
        return target.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _there(target: Path) -> Path:
    """The nearest folder above a file that exists: where a write for it begins."""
    here = target.parent
    while not here.exists() and here != here.parent:
        here = here.parent
    return here


def check(folder: Path, originals: dict[str, str], changes: dict) -> list[str]:
    """What stands in the way of writing these changes to the folder (an empty list if nothing does)."""
    problems = []
    for kind in ("changed", "added", "deleted"):
        for path in changes[kind]:
            try:
                target = _target(folder, path)
            except Refused as e:
                problems.append(str(e))
                continue
            if kind == "added":
                if os.path.lexists(target):
                    problems.append(f"{path} is new in the change, but a file of that name is there now")
                    continue
            elif path not in originals:
                problems.append(f"{path} was not among the files the run began with")
                continue
            elif not target.is_file() or _now(target) != originals[path]:
                problems.append(f"{path} was changed on disk after the run began")
                continue
            if not os.access(_there(target), os.W_OK | os.X_OK):
                problems.append(f"{path}: its folder cannot be written to")
    return problems


def _write(target: Path, text: str, mode: int | None = None) -> None:
    """Write a file beside its place and then move it there, so a crash leaves the old file or the new one.
    A file that is there keeps its permissions; a new one gets `mode`, an ordinary file's if none is given."""
    handle, temp = tempfile.mkstemp(dir=target.parent, prefix=".bonsai-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        if mode is None and target.exists():
            shutil.copymode(target, temp)
        else:
            os.chmod(temp, 0o644 if mode is None else mode)
        os.replace(temp, target)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def _undo(folder: Path, originals: dict[str, str], done: list[tuple], made: list[Path]) -> list[str]:
    """Put back what a write that failed had done so far. Returns what could not be put back."""
    stuck = []
    for kind, path, mode in reversed(done):
        try:
            if kind == "added":
                (folder / path).unlink()
            else:
                _write(folder / path, originals[path], mode)
        except (OSError, ValueError) as e:
            stuck.append(f"{path} ({e})")
    for made_folder in made:                   # the folders made for new files, deepest first
        try:
            made_folder.rmdir()
        except OSError:
            pass
    return stuck


def apply(folder: Path, originals: dict[str, str], changes: dict) -> list[str]:
    """Write the changes to the folder: all of them, or none. Returns what was done.

    None if `check` finds anything; and if a write fails part-way, what was written before it is put
    back. A changed file is written beside the old one and then put in its place, so a crash leaves
    either the old file or the new one. A changed file keeps its permissions; a new one is an
    ordinary file."""
    problems = check(folder, originals, changes)
    if problems:
        raise Refused("; ".join(problems))
    done: list[tuple] = []                     # (what was done, path, the permissions the file had), in order
    made: list[Path] = []
    path = ""
    try:
        for path, text in list(changes["changed"].items()) + list(changes["added"].items()):
            target = folder / path
            kind = "changed" if path in changes["changed"] else "added"
            mode = stat.S_IMODE(target.stat().st_mode) if kind == "changed" else None
            missing = [p for p in target.parents if folder in p.parents and not p.exists()]      # deepest first
            target.parent.mkdir(parents=True, exist_ok=True)
            made = missing + made
            _write(target, text)
            done.append((kind, path, mode))
        for path in changes["deleted"]:
            target = folder / path
            mode = stat.S_IMODE(target.stat().st_mode)
            target.unlink()
            done.append(("deleted", path, mode))
    except BaseException as e:
        # A write that check() could not foresee failed (a full disk, a file locked meanwhile). What was
        # written before it is put back, so the folder is as it was.
        stuck = _undo(folder, originals, done, made)
        if not isinstance(e, (OSError, ValueError)):
            raise
        raise Refused(f"could not write {path}: {e}. " + ("The folder is as it was before." if not stuck else
                      "Could not put back: " + ", ".join(stuck))) from e
    return [f"{kind} {path}" for kind, path, _ in done]


# ---------------------------------------------------------------------- the command

def save(record: dict) -> tuple[Path, Path]:
    """Keep a run: everything as JSON, and the diff beside it as a patch file."""
    folder = config.app_dir() / "changes"
    folder.mkdir(parents=True, exist_ok=True)
    stem, n = f"{datetime.datetime.now():%Y%m%d-%H%M%S}", 1
    while (folder / f"{stem}.json").exists():          # two runs within one second
        n += 1
        stem = f"{stem.split('_')[0]}_{n}"
    (folder / f"{stem}.json").write_text(json.dumps(record, indent=1))
    (folder / f"{stem}.patch").write_text(record["diff"])
    return folder / f"{stem}.json", folder / f"{stem}.patch"


def show(term: Terminal, changes: dict, diff: str, odd: list[str]) -> None:
    added, removed = counted(diff)
    names = [f"{len(changes[k])} {k}" for k in ("changed", "added", "deleted") if changes[k]]
    term.line(f"Changes in the copy: {', '.join(names)} (+{added} -{removed} lines)")
    lines = ask.clean(diff).splitlines()
    for line in lines[:DIFF_LINES_SHOWN]:
        term.line("  " + line[:220])
    if len(lines) > DIFF_LINES_SHOWN:
        term.line(term.dim(f"  ... {len(lines) - DIFF_LINES_SHOWN} more lines in the saved patch"))
        files = by_file(diff)                  # the diff was cut, so the files in it are named at least
        term.line("The files in the change:")
        for path, more, fewer in files[:FILES_LISTED]:
            kind = next(k for k in ("changed", "added", "deleted") if path in changes[k])
            term.line(f"  {kind} {ask.clean(path)} (+{more} -{fewer})")
        if len(files) > FILES_LISTED:
            term.line(f"  ... and {len(files) - FILES_LISTED} more files")
    for path, why in (changes.get("skipped") or [])[:LEFT_OUT_SHOWN]:
        term.line(term.dim(f"  not taken over: {ask.clean(path)} ({ask.clean(why)})"))
    for path in odd[:LEFT_OUT_SHOWN]:
        term.line(term.dim(f"  left out, not a change this run could have made: {ask.clean(str(path))[:120]}"))
    if len(odd) > LEFT_OUT_SHOWN:
        term.line(term.dim(f"  ... and more that was left out; the saved run lists {len(odd)}"))
    touched = sorted(p for k in ("changed", "added", "deleted") for p in changes[k] if "test" in p.lower())
    if touched:
        term.line(f"Note: the change touches test files ({', '.join(touched)}). Read those parts with care.")


def confirm(question: str) -> bool:
    """Ask at the keyboard. Without a keyboard the answer is no."""
    if not sys.stdin.isatty():
        return False
    try:
        return input(question + " [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def write_out(term: Terminal, folder: Path, originals: dict[str, str], changes: dict, yes: bool) -> int:
    """Check, ask (unless `yes`), write. 0 if the changes are in the folder afterwards."""
    problems = check(folder, originals, changes)
    if problems:
        term.line("Not applied:")
        for line in problems:
            term.line("  " + ask.clean(line))
        return 1
    if not yes and not confirm(f"Write these changes to {folder}?"):
        term.line("Not applied.")
        return 3
    try:
        done = apply(folder, originals, changes)
    except (Refused, OSError) as e:
        term.line(f"Not applied: {ask.clean(str(e))}")
        return 1
    term.line(f"Applied to {folder}: " + ", ".join(done))
    return 0


def apply_saved(term: Terminal, saved: str, yes: bool) -> int:
    try:
        record = json.loads(Path(saved).expanduser().read_text())
        folder, originals = Path(record["folder"]), record["originals"]
        changes, odd = known(checked_changes(record["changes"]), originals)   # a file on disk is a stranger's text too
        diff = diff_text(originals, changes)
    except (OSError, ValueError, KeyError, TypeError) as e:
        term.line(f"{saved} is not a saved run of `bonsai code`: {e}")
        return 1
    if not folder.is_dir():
        term.line(f"the folder the change was made for is gone: {folder}")
        return 1
    if empty(changes):
        term.line("That run changed nothing.")
        return 2
    term.line(f"Task: {ask.clean(str(record.get('task')))}")
    show(term, changes, diff, odd)
    return write_out(term, folder, originals, changes, yes)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="bonsai code",
        description="Have the model make a change to a project. It works on a copy inside the box and can run the "
                    "tests there. You are shown the changes as a diff, and nothing is written to the folder until "
                    "you say yes. Ctrl-C stops everything.")
    ap.add_argument("path", nargs="?", help="the project's folder")
    ap.add_argument("task", nargs="?", help="what to change, in a sentence or two")
    ap.add_argument("--test", metavar="COMMAND", default=None,
                    help="how the tests are run inside the box (default: from the config; pytest if nothing is set)")
    ap.add_argument("--adapter", action="store_true", help="use the trained adapter (it was not trained for this)")
    ap.add_argument("--abliterated", action="store_true", help=ask.ABLITERATED_HELP)
    ap.add_argument("--turns", type=int, default=None, help="most turns the model gets (default: from the config)")
    ap.add_argument("--minutes", type=float, default=None, help="stop after this long (default: from the config)")
    ap.add_argument("--fast", action="store_true",
                    help="let the model run flat out: about three times quicker, and the machine gets hot")
    ap.add_argument("--max-temp", type=float, default=None, metavar="CELSIUS",
                    help="hold the model still while the CPU or GPU is hotter than this (default: from the config)")
    ap.add_argument("--yes", action="store_true", help="write the changes to the folder without asking")
    ap.add_argument("--no-apply", action="store_true", help="only show and save the changes")
    ap.add_argument("--apply", metavar="FILE", help="write the changes of an earlier run (its saved .json file), then exit")
    args = ap.parse_args(argv)
    term = Terminal(sys.stdout)
    if args.apply:
        return apply_saved(term, args.apply, args.yes)
    if not args.path or not args.task:
        ap.error("give the project's folder and the task (or --apply FILE)")

    folder = Path(args.path).expanduser().resolve()
    if not folder.is_dir():
        term.line(f"not a folder: {folder}")
        return 1
    try:
        files, skipped = ask.folder_files(folder)
    except ask.Unreadable as e:
        term.line(str(e))
        return 1
    plain = {path: text for path, text in files.items() if plain_path(path)}
    skipped, files = skipped + len(files) - len(plain), plain          # a name with a colon in it, and the like
    if not files:
        term.line(f"no text files found in {folder}")
        return 1
    ok, why = lockdown.ready()
    if not ok:
        term.line(why)
        return 1

    cfg = config.load()
    code, ask_cfg = cfg["code"], cfg["ask"]
    if args.max_temp is not None:
        cfg["cooling"]["max_temp"] = args.max_temp
    taken = ask.model_taken(cfg)
    if taken:
        term.line(taken)
        return 1
    adapter = adapter_file(cfg) if args.adapter else None
    if args.adapter and not adapter:
        term.line(f"no adapter file at {cfg['model'].get('adapter') or '(not set in the config)'}")
        return 1
    other = abliterated_file(cfg) if args.abliterated else None
    if args.abliterated and not other:
        term.line(f"no model file at {cfg['model'].get('abliterated') or '(not set in the config)'}")
        return 1
    if other and adapter:
        term.line("the adapter was trained for the default model: choose --adapter or --abliterated, not both")
        return 1
    try:
        layout, _ = ask.history_layout(ask_cfg["history"], adapter)
        test_command = shlex.split(args.test if args.test is not None else code["test_command"]) or None
    except (ask.WrongLayout, ValueError) as e:
        term.line(str(e))
        return 1
    size_told = ask.sub_call_size(ask_cfg["sub_call_size"] if ask_cfg["sub_call_size"] in ask.SUB_CALL_SIZES else "auto",
                                  adapter)

    left_out = f"; left out {skipped} hidden, binary, linked, large or oddly named files" if skipped else ""
    term.line(f"Project: {folder.name}/, {len(files)} files, {sum(map(len, files.values())):,} characters{left_out}")
    term.line(term.dim(lockdown.CHECKING))
    box = rlm.Box()
    result, verdict, told_size = None, None, None
    try:
        box.start()
        term.line(term.dim(lockdown.CHECKED + " The model gets a copy of the project there. "
                           + (f"Loading the abliterated model ({os.path.basename(other)}) ..." if other else "Loading the model "
                              + ("with the trained adapter ..." if adapter else "without the adapter ..."))))
        with ask.loaded_model(cfg, term, use_adapter=bool(adapter), layout=layout, fast=args.fast,
                              abliterated=bool(other)) as session:
            if size_told == "real":
                told_size = session.model.sub_call_room()
            result = rlm.run(CODE_NOTE + args.task, ask.as_one_text(files), session.model, box=box,
                             max_turns=args.turns or code["max_turns"],
                             max_seconds=(args.minutes or code["max_minutes"]) * 60, stop_on_repeats=2,
                             on_event=session.display.event, code_block_feedback=bool(ask_cfg["code_block_feedback"]),
                             sub_call_tokens=told_size, project={"files": files, "test_command": test_command})
            # No request for a best answer at a limit here: what counts is the state of the copy, and that is
            # collected and tested however the run ends.
        if result.changes is not None and not box.dead and result.stop != "interrupted":
            try:                              # the tests once more, run by this program on the copy as it now is
                verdict = box.execute("print(run_tests())").stdout.strip() or None
            except BoxError:
                pass
    except (ServerStartError, ServerError, lockdown.DockerError, selftest.GuardrailError, BoxError) as e:
        term.line(str(e))
        return 1
    except KeyboardInterrupt:
        term.line("\nstopped")
        return 130
    finally:
        box.close()

    term.line()
    if result.answer is not None:
        term.line("The model's summary: " + ask.clean(result.answer))
    elif result.stop == "interrupted":
        term.line("Stopped before the model had finished.")
    else:
        term.line(f"The model did not finish ({result.stop}"
                  + (f": {ask.clean(str(result.error))[:300]}" if result.error else "") + ").")
    used = ask.tokens(result.calls)
    throttle = session.throttle
    paused = f", {throttle.rested_s:.0f} s of that resting" if throttle.rested_s else ""
    term.line(term.dim(f"{result.turns} turns, {result.blocks_run} blocks run in the box, {result.sub_calls} sub-calls, "
                       f"{used['written']} tokens written, {result.seconds:.0f} s{paused}"))
    # A box that stopped in the middle (the model's code can end it) cannot say what changed. The run is
    # still saved, with no changes, so that what led there can be read.
    changes_read = result.changes is not None
    changes, odd = known(result.changes or {"changed": {}, "added": {}, "deleted": []}, files)
    diff = diff_text(files, changes)
    originals = {path: files[path] for path in list(changes["changed"]) + changes["deleted"]}
    record = {"folder": str(folder), "task": args.task, "adapter": os.path.basename(adapter) if adapter else None,
              "model": os.path.basename(other) if other else None, "test_command": test_command, "answer": result.answer, "at_limit": result.at_limit, "stop": result.stop,
              "error": result.error, "turns": result.turns, "sub_calls": result.sub_calls,
              "seconds": round(result.seconds, 1), "tests": verdict, "changes": changes, "changes_read": changes_read,
              "left_out": odd,
              "originals": originals, "diff": diff, "history_layout": layout, "sub_call_tokens": told_size,
              "tokens": used, "rested_seconds": round(throttle.rested_s, 1), "history": result.history,
              "sub_log": result.sub_log, "calls": result.calls}
    saved, patch = save(record)
    if not changes_read:
        term.line("The box stopped before it could be asked what changed, so there is nothing to show.")
        term.line(term.dim(f"saved: {saved}"))
        return 1
    if empty(changes):
        term.line("Nothing was changed in the copy.")
        term.line(term.dim(f"saved: {saved}"))
        return 130 if result.stop == "interrupted" else 2
    show(term, changes, diff, odd)
    if verdict:
        term.line("The tests, run once more on the copy as it is now: " + ask.clean(verdict.splitlines()[0]))
    term.line(term.dim(f"saved: {saved}\npatch: {patch}"))
    if result.stop == "interrupted":
        return 130
    if args.no_apply:
        term.line(f"Not applied. To apply later: bin/bonsai code --apply {saved}")
        return 0
    code_out = write_out(term, folder, originals, changes, args.yes)
    if code_out == 3:
        term.line(f"To apply later: bin/bonsai code --apply {saved}")
        return 0
    return code_out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
