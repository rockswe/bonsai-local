#!/usr/bin/env python3
"""Sum up result files of the three scripts that measure this project's own loop, over several runs.

  python3 measure/loop_report.py train/results/folder-*            # folders, or the files themselves

Takes the result files of measure/ask_set.py (ask_set*.json), of measure/box_check.py
(box_check-*.json) and of measure/code_set.py (code_set*.json), wherever they were made: on the
Mac, or on Modal and brought home with `modal volume get`. Runs made with the same settings are
put together, so that repeats of a small set of questions or tasks add up to a number worth reading.
"""

import glob
import json
import os
import sys


def files_of(paths: list[str]) -> list[str]:
    """The result files among `paths`, and in the folders among them."""
    found = []
    for path in paths:
        if os.path.isdir(path):
            found += sorted(glob.glob(os.path.join(path, "ask_set*.json")) + glob.glob(os.path.join(path, "box_check-*.json"))
                            + glob.glob(os.path.join(path, "code_set*.json")))
        else:
            found.append(path)
    return found


def loop_settings(answer_at_limit, sub_call_size) -> str:
    """One name for how the loop was set."""
    return f"answer at a limit {'on' if answer_at_limit else 'off'}, sub-call size {sub_call_size}"


def folder_rows(paths: list[str]) -> list[dict]:
    """Every row of the question-set files, each with the name of its loop settings."""
    rows = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data.get("rows"), list) or not all("case" in r and "correct" in r for r in data["rows"]):
            continue
        for r in data["rows"]:
            # a file made before 2026-11-26 names neither setting: the loop had neither
            size = "real" if r.get("sub_call_tokens") else "paper"
            rows.append({**r, "settings": loop_settings(r.get("answer_at_limit"), size), "file": path})
    return rows


def item_rows(paths: list[str]) -> list[dict]:
    """Every row of the benchmark files, each with the name of its loop settings."""
    rows = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data.get("rows"), list) or not all("reward" in r for r in data["rows"]):
            continue
        name = loop_settings(data.get("answer_at_limit"), data.get("sub_call_size") or "paper")
        rows += [{**r, "settings": name, "file": path} for r in data["rows"]]
    return rows


def code_rows(paths: list[str]) -> list[dict]:
    """Every row of the coding-task files, each with the options its file was made with."""
    rows = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data.get("rows"), list) or not all("case" in r and "passed" in r for r in data["rows"]):
            continue
        made = " ".join(data.get("options") or []) or "none"
        rows += [{**r, "settings": made, "file": path} for r in data["rows"]]
    return rows


def code_table(rows: list[dict]) -> str:
    """One line for each group of options and case, then one line for each task: in how many of its runs it was done."""
    lines = [f"{'options':24s} {'case':9s} {'runs':>4s} {'done':>5s} {'touched tests':>13s} {'finished':>8s} {'turns':>5s} "
             f"{'seconds':>7s}"]
    groups = sorted({(r["settings"], r["case"]) for r in rows})
    for settings, case in groups:
        mine = [r for r in rows if (r["settings"], r["case"]) == (settings, case)]
        n = len(mine)
        lines.append(f"{settings:24s} {case:9s} {n:4d} {sum(bool(r['passed']) for r in mine):5d} "
                     f"{sum(bool(r.get('touched_tests')) for r in mine):13d} "
                     f"{sum(r.get('stop') == 'answered' for r in mine):8d} {sum(r['turns'] for r in mine) / n:5.1f} "
                     f"{sum(r['seconds'] for r in mine) / n:7.0f}")
    lines += ["", f"{'task':24s} " + " ".join(f"{case + ' (' + settings + ')':>24s}" for settings, case in groups)]
    for task in sorted({r["id"] for r in rows}):
        cells = []
        for group in groups:
            mine = [r for r in rows if (r["settings"], r["case"]) == group and r["id"] == task]
            cells.append(f"{sum(bool(r['passed']) for r in mine)} of {len(mine)}" if mine else "-")
        lines.append(f"{task:24s} " + " ".join(f"{c:>24s}" for c in cells))
    return "\n".join(lines)


def folder_table(rows: list[dict]) -> str:
    """One line for each group of settings and case: how many runs, answered, right, and what a run took."""
    lines = [f"{'loop settings':46s} {'case':13s} {'runs':>4s} {'answered':>8s} {'right':>5s} {'at a limit: asked':>17s} "
             f"{'answered':>8s} {'right':>5s} {'turns':>5s} {'seconds':>7s}"]
    groups = sorted({(r["settings"], r["case"]) for r in rows})
    for settings, case in groups:
        mine = [r for r in rows if (r["settings"], r["case"]) == (settings, case)]
        n = len(mine)
        limit = [r for r in mine if r.get("stop") in ("turn limit", "time limit")]
        asked = [r for r in limit if r.get("answer_at_limit")]
        lines.append(f"{settings:46s} {case:13s} {n:4d} {sum(bool(r['answered']) for r in mine):8d} "
                     f"{sum(bool(r['correct']) for r in mine):5d} {len(asked):17d} "
                     f"{sum(bool(r.get('at_limit')) for r in asked):8d} "
                     f"{sum(bool(r.get('at_limit')) and bool(r['correct']) for r in asked):5d} "
                     f"{sum(r['turns'] for r in mine) / n:5.1f} {sum(r['seconds'] for r in mine) / n:7.0f}")
    return "\n".join(lines)


def item_table(rows: list[dict]) -> str:
    """One line for each group of settings: the score, beside the paper's harness on the same items."""
    lines = [f"{'loop settings':46s} {'items':>5s} {'score':>6s} {'paper harness':>13s} {'answered':>8s} "
             f"{'at a limit: answered':>20s} {'scored':>6s} {'no answer':>9s} {'seconds':>7s}"]
    for settings in sorted({r["settings"] for r in rows}):
        mine = [r for r in rows if r["settings"] == settings]
        n = len(mine)
        beside = [r["modal"]["reward"] for r in mine if "modal" in r]
        asked = [r for r in mine if r.get("at_limit")]
        lines.append(f"{settings:46s} {n:5d} {sum(r['reward'] for r in mine) / n * 100:6.1f} "
                     f"{(sum(beside) / len(beside) * 100 if beside else float('nan')):13.1f} "
                     f"{sum(r['answer'] is not None for r in mine):8d} {len(asked):20d} "
                     f"{sum(r['reward'] > 0 for r in asked):6d} {sum(r['answer'] is None for r in mine):9d} "
                     f"{sum(r['seconds'] for r in mine) / n:7.0f}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    paths = files_of(argv)
    if not paths:
        print(__doc__)
        return 1
    folder, items, tasks = folder_rows(paths), item_rows(paths), code_rows(paths)
    if folder:
        print(f"questions about a folder: {len(folder)} runs in {len({r['file'] for r in folder})} files\n")
        print(folder_table(folder))
    if items:
        print(("\n" if folder else "") + f"benchmark items: {len(items)} runs in {len({r['file'] for r in items})} files\n")
        print(item_table(items))
    if tasks:
        print(("\n" if folder or items else "")
              + f"coding tasks: {len(tasks)} runs in {len({r['file'] for r in tasks})} files\n")
        print(code_table(tasks))
    if not folder and not items and not tasks:
        print("no result files of ask_set.py, box_check.py or code_set.py among these")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
