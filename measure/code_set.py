#!/usr/bin/env python3
"""A set of small coding tasks, each with tests that decide, given to `bonsai code`.

Every task is a folder under measure/tasks/code: `project/` (a tiny project whose tests fail),
`task.txt` (what the model is asked) and `solution/` (files that make the tests pass, kept to
check the task itself). A task counts as done if the project's own tests pass on what the model
left. The test files that decide are put back as the task has them before that is checked, so a
run cannot pass by changing its tests; a run that touched them is marked.

Before any model time is spent the tasks themselves are checked: each must fail as given and pass
with its solution.

Nothing a model wrote runs on this machine. `bonsai code` works in the box, and the check
afterwards starts a fresh box, puts the result in it and runs the tests there.

Two cases: `plain` (the model without the adapter, which is what `bonsai code` uses) and `adapter`.

Usage:
  python3 measure/code_set.py --verify                  # each task fails as given and passes with its solution
  python3 measure/code_set.py                           # every task, plain model
  python3 measure/code_set.py --cases plain adapter --only rename page-count
  python3 measure/code_set.py --out FILE ...            # write there; continue the file if it is there already

The same script runs on Modal (train/modal_app.py::code_tasks), where the box is a process of the
rented container.
"""

import argparse
import contextlib
import datetime
import io
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TASKS = os.path.join(ROOT, "measure", "tasks", "code")
CASES = {"plain": [], "adapter": ["--adapter"]}


def read_folder(folder: str) -> dict[str, str]:
    files = {}
    for here, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(names):
            full = os.path.join(here, name)
            with open(full, newline="") as f:
                files[os.path.relpath(full, folder).replace(os.sep, "/")] = f.read()
    return files


def decides(path: str) -> bool:
    """True for a file whose tests decide a task: test_*.py anywhere, and everything under tests/."""
    return os.path.basename(path).startswith("test_") or path.startswith("tests/")


def load_tasks(folder: str = TASKS) -> list[dict]:
    tasks = []
    for name in sorted(os.listdir(folder)):
        base = os.path.join(folder, name)
        if not os.path.isdir(os.path.join(base, "project")):
            continue
        with open(os.path.join(base, "task.txt")) as f:
            text = f.read().strip()
        files = read_folder(os.path.join(base, "project"))
        tasks.append({"id": name, "task": text, "files": files, "solution": read_folder(os.path.join(base, "solution")),
                      "tests": sorted(p for p in files if decides(p))})
    return tasks


def result_of(files: dict[str, str], changes: dict, tests: list[str]) -> dict[str, str]:
    """The project as a run left it, with the test files that decide put back as the task has them."""
    tree = dict(files)
    tree.update(changes.get("changed") or {})
    tree.update(changes.get("added") or {})
    for path in changes.get("deleted") or []:
        tree.pop(path, None)
    for path in tests:
        tree[path] = files[path]
    return tree


def tests_pass(tree: dict[str, str]) -> tuple[bool, str]:
    """Run a project's tests in a fresh box: (did every test pass, the first line of what the box said)."""
    from bonsai import rlm
    from bonsai.box import lockdown
    from bonsai.box.box import BoxError

    box = rlm.Box()
    try:
        box.start()
        box.load_files(tree)
        said = box.execute("print(run_tests())").stdout.strip()
    except (BoxError, lockdown.DockerError) as e:
        return False, f"the box could not run the tests: {e}"
    finally:
        box.close()
    first = (said.splitlines() or ["the tests said nothing"])[0]
    return first.startswith("exit code 0:"), first


def stale(tasks: list[dict]) -> list[str]:
    """What is wrong with the tasks themselves (an empty list if nothing is)."""
    problems = []
    for t in tasks:
        if not t["task"] or not t["tests"] or not t["solution"]:
            problems.append(f"{t['id']}: needs a task text, a test file and a solution")
            continue
        if any(decides(p) for p in t["solution"]):
            problems.append(f"{t['id']}: the solution changes the tests")
            continue
        passed, said = tests_pass(t["files"])
        if passed or not said.startswith("exit code"):
            problems.append(f"{t['id']}: as given, the tests should fail, but: {said}")
        passed, said = tests_pass({**t["files"], **t["solution"]})
        if not passed:
            problems.append(f"{t['id']}: with its solution the tests should pass, but: {said}")
    if len({t["id"] for t in tasks}) != len(tasks):
        problems.append("two tasks share an id")
    return problems


def run_one(task: dict, case: str, extra: list[str], show: bool) -> dict:
    """One `bonsai code` on a copy of the task's project. Returns what happened, read from what the run saved."""
    from bonsai import coding, config

    saved = config.app_dir() / "changes"
    before = set(os.listdir(saved)) if saved.exists() else set()
    row = {"id": task["id"], "case": case}
    with tempfile.TemporaryDirectory(prefix="bonsai-task-") as folder:
        project = os.path.join(folder, task["id"])
        for path, text in task["files"].items():
            full = os.path.join(project, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", newline="") as f:
                f.write(text)
        argv = [project, task["task"], "--no-apply", *CASES[case], *extra]
        shown = io.StringIO()
        if show:
            row["exit_code"] = coding.main(argv)
        else:
            with contextlib.redirect_stdout(shown):
                row["exit_code"] = coding.main(argv)
    new = sorted(n for n in (set(os.listdir(saved)) - before if saved.exists() else []) if n.endswith(".json"))
    if not new:
        # the run ended before the model was asked anything: Docker, the chat holding the model, a bad setting
        row["error"] = (shown.getvalue().strip().splitlines() or ["nothing was saved"])[-1][:300]
        return row
    with open(saved / new[-1]) as f:
        record = json.load(f)
    changes, tokens = record["changes"], record.get("tokens") or {}
    touched = sorted(p for p in task["tests"] if p in changes["changed"] or p in changes["deleted"])
    changed_any = bool(changes["changed"] or changes["added"] or changes["deleted"])
    if not record.get("changes_read", True):
        passed, said = False, "the box stopped, so what the run changed is lost"
    elif not changed_any:
        passed, said = False, "nothing was changed"
    else:
        passed, said = tests_pass(result_of(task["files"], changes, task["tests"]))
    row.update({"passed": passed, "tests": said, "touched_tests": touched, "changed": sorted(changes["changed"]),
                "added": sorted(changes["added"]), "deleted": sorted(changes["deleted"]),
                "its_own_tests": (record.get("tests") or "").splitlines()[:1], "summary": record.get("answer"),
                "stop": record["stop"], "turns": record["turns"], "sub_calls": record["sub_calls"],
                "seconds": record["seconds"], "rested_seconds": record.get("rested_seconds"),
                "tokens_written": tokens.get("written"), "tokens_read": tokens.get("read"),
                "adapter": record.get("adapter"), "saved": new[-1]})
    return row


def table(rows: list[dict]) -> str:
    """One line per case: how many tasks were done, and what a task took."""
    lines = [f"{'case':9s} {'tasks':>5s} {'done':>5s} {'touched tests':>13s} {'finished':>8s} {'turns':>6s} {'written':>8s} "
             f"{'read':>8s} {'seconds':>8s}"]
    for case in CASES:
        mine = [r for r in rows if r["case"] == case and "error" not in r]
        if not mine:
            continue
        n = len(mine)
        mean = lambda key: sum(r.get(key) or 0 for r in mine) / n  # noqa: E731
        lines.append(f"{case:9s} {n:5d} {sum(r['passed'] for r in mine):5d} {sum(bool(r['touched_tests']) for r in mine):13d} "
                     f"{sum(r['stop'] == 'answered' for r in mine):8d} {mean('turns'):6.1f} {mean('tokens_written'):8.0f} "
                     f"{mean('tokens_read'):8.0f} {mean('seconds'):8.0f}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="check the tasks themselves in the box and stop")
    ap.add_argument("--cases", nargs="+", choices=list(CASES), default=["plain"])
    ap.add_argument("--only", nargs="+", metavar="ID", help="only these tasks")
    ap.add_argument("--tasks", default=TASKS, help="the folder of tasks")
    ap.add_argument("--resume", metavar="FILE", help="a result file of an earlier run: what it holds is not run again")
    ap.add_argument("--out", metavar="FILE", help="write the result file here; if it is there already, continue it "
                                                  "as --resume does")
    ap.add_argument("--show", action="store_true", help="print each run in full, as `bonsai code` does")
    ap.add_argument("--turns", type=int)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--max-temp", type=float)
    ap.add_argument("--fast", action="store_true", help="no pacing: about three times quicker, and the machine gets hot")
    args = ap.parse_args(argv)

    tasks = load_tasks(args.tasks)
    if args.only:
        unknown = set(args.only) - {t["id"] for t in tasks}
        if unknown:
            print("no such task:", ", ".join(sorted(unknown)))
            return 1
        tasks = [t for t in tasks if t["id"] in args.only]
    problems = stale(tasks)                      # also before a run: a broken task would waste the model's time
    for line in problems:
        print("stale:", line)
    if problems:
        return 1
    if args.verify:
        print(f"{len(tasks)} tasks checked in the box: each fails as given and passes with its solution")
        return 0

    extra = []
    for flag, value in (("--turns", args.turns), ("--minutes", args.minutes), ("--max-temp", args.max_temp)):
        if value is not None:
            extra += [flag, str(value)]
    if args.fast:
        extra.append("--fast")

    out_dir = os.path.join(ROOT, "measure", "results")
    continued = args.resume or (args.out if args.out and os.path.exists(args.out) else None)
    path = continued or args.out or os.path.join(out_dir, f"code_set-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = []
    if continued:
        with open(continued) as f:
            earlier = json.load(f)
        # one file, one group of settings: what is added now must be made the way the rest was
        if extra and extra != earlier.get("options"):
            print(f"that file was made with the options {earlier.get('options') or 'none'}; leave the options out to "
                  "continue it as it was, or start a new file")
            return 1
        extra = list(earlier.get("options") or [])
        # a run that was cut short or lost the model server says nothing about the model: it is made again
        rows = [r for r in earlier["rows"] if r.get("stop") not in ("interrupted", "model error")]
    done = {(r["case"], r["id"]) for r in rows}
    todo = [(case, t) for case in args.cases for t in tasks if (case, t["id"]) not in done]
    print(f"{len(todo)} runs to make" + (f", {len(done)} already in {os.path.basename(path)}" if done else ""))

    def save() -> None:
        with open(path, "w") as f:
            json.dump({"tasks": args.tasks, "options": extra, "rows": rows}, f, indent=1)

    stopped = False
    for i, (case, task) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {case}: {task['id']} ...", flush=True)
        try:
            row = run_one(task, case, extra, args.show)
        except KeyboardInterrupt:
            stopped = True
            break
        if "error" in row and row["exit_code"] == 130:      # Ctrl-C before the model had said anything
            stopped = True
            break
        if "error" in row:
            print(f"   could not run: {row['error']}")
            return 1
        if row["stop"] == "interrupted":
            stopped = True
            break
        rows.append(row)
        save()
        verdict = "done" if row["passed"] else "not done"
        touched = f"; it changed {', '.join(row['touched_tests'])}" if row["touched_tests"] else ""
        print(f"   {verdict}: {row['tests']}{touched}; {row['stop']} after {row['turns']} turns, "
              f"{row['tokens_written']} tokens written, {row['seconds']:.0f} s", flush=True)
    if stopped:
        print("stopped; what was finished is saved, and --resume continues it")
    if rows:
        save()
        print("\n" + table(rows))
        print("saved", path)
    return 130 if stopped else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
