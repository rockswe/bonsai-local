#!/usr/bin/env python3
"""A set of questions with known answers, asked with `bonsai ask` under different settings.

The questions are about this project's own `bonsai` folder (measure/questions/bonsai.json). Each has
a rule for a right answer and a pointer to the lines of code that prove it, so the set can be
checked against the code before any model time is spent.

Four cases, to see what the trained adapter and the paper's second set of instructions each do:

  adapter        the trained adapter, the usual instructions
  adapter+text   the trained adapter, with the second set of instructions (--orchestrate)
  plain          the model without the adapter
  plain+text     the model without the adapter, with the second set of instructions

Every run is a real `bonsai ask`: the model server, the box (Docker must be running), and the
pacing that keeps the machine cool. A question takes minutes, so the whole set in all four cases
takes hours; --cases and --only choose a part, and --resume continues a stopped run.

Usage:
  python3 measure/ask_set.py --verify                      # only check the questions against the code
  python3 measure/ask_set.py --cases adapter --only freeze-signal web-max-body
  python3 measure/ask_set.py --cases adapter adapter+text  # one pair of cases, every question
  python3 measure/ask_set.py --resume measure/results/ask_set-<stamp>.json
  python3 measure/ask_set.py --out FILE ...                # write there; continue the file if it is there already
  python3 measure/ask_set.py --show ...                    # let each run print as `bonsai ask` does
"""

import argparse
import contextlib
import datetime
import io
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

QUESTIONS = os.path.join(ROOT, "measure", "questions", "bonsai.json")
CASES = {"adapter": [], "adapter+text": ["--orchestrate"], "plain": ["--plain"], "plain+text": ["--plain", "--orchestrate"]}


def load_questions(path: str = QUESTIONS) -> dict:
    with open(path) as f:
        return json.load(f)


def right(question: dict, answer: str | None) -> bool:
    """The question's own rule: every `accept` pattern is in the answer and no `reject` pattern is."""
    if not answer:
        return False
    return (all(re.search(p, answer, re.IGNORECASE) for p in question["accept"])
            and not any(re.search(p, answer, re.IGNORECASE) for p in question.get("reject") or []))


def stale(questions: list[dict], root: str | None = None) -> list[str]:
    """What is wrong with the set as the code stands now (an empty list if nothing is)."""
    root = root or ROOT
    problems = []
    for q in questions:
        for e in q["evidence"]:
            try:
                with open(os.path.join(root, e["file"])) as f:
                    text = f.read()
            except OSError:
                problems.append(f"{q['id']}: {e['file']} is gone")
                continue
            if not re.search(e["pattern"], text, re.MULTILINE):
                problems.append(f"{q['id']}: {e['file']} no longer has the lines that prove the answer ({e['pattern']})")
        if not right(q, q["answer"]):
            problems.append(f"{q['id']}: the listed answer does not pass the question's own rule")
    if len({q["id"] for q in questions}) != len(questions):
        problems.append("two questions share an id")
    return problems


def run_one(folder: str, question: dict, case: str, extra: list[str], show: bool, flags: list[str] | None = None) -> dict:
    """One `bonsai ask`. Returns what happened, read from the transcript the run saved.

    `flags` are the options of a case that is not one of the four above (measure/long_check.py has one more)."""
    from bonsai import ask, config

    asks = config.app_dir() / "asks"
    before = set(os.listdir(asks)) if asks.exists() else set()
    flags = CASES[case] if flags is None else flags
    argv = [folder, question["question"], *flags, *extra]
    if "--orchestrate" not in flags:
        argv.append("--no-orchestrate")              # whatever the config says, this case is without it
    shown = io.StringIO()
    if show:
        code = ask.main(argv)
    else:
        with contextlib.redirect_stdout(shown):
            code = ask.main(argv)
    new = sorted(set(os.listdir(asks)) - before) if asks.exists() else []
    row = {"id": question["id"], "kind": question["kind"], "case": case, "exit_code": code}
    if not new:
        # the run ended before the model was asked anything: Docker, the chat holding the model, a bad setting
        row["error"] = (shown.getvalue().strip().splitlines() or ["no transcript was saved"])[-1][:300]
        return row
    with open(asks / new[-1]) as f:
        record = json.load(f)
    tokens = record.get("tokens") or {}
    row.update({"answer": record["answer"], "answered": record["answer"] is not None,
                "correct": right(question, record["answer"]), "stop": record["stop"], "turns": record["turns"],
                "sub_calls": record["sub_calls"], "seconds": record["seconds"],
                "rested_seconds": record.get("rested_seconds"), "tokens_written": tokens.get("written"),
                "tokens_read": tokens.get("read"), "tokens_reused": tokens.get("reused"),
                "adapter": record.get("adapter"), "history_layout": record.get("history_layout"),
                "orchestrator": record.get("orchestrator"), "at_limit": bool(record.get("at_limit")),
                "answer_at_limit": record.get("answer_at_limit"), "sub_call_tokens": record.get("sub_call_tokens"),
                "transcript": new[-1]})
    return row


def table(rows: list[dict]) -> str:
    """One line per case: how many questions were answered and right, and what a question cost."""
    lines = [f"{'case':14s} {'asked':>5s} {'answered':>8s} {'right':>5s} {'turns':>6s} {'sub-calls':>9s} "
             f"{'written':>8s} {'read':>8s} {'seconds':>8s}"]
    for case in CASES:
        mine = [r for r in rows if r["case"] == case and "error" not in r]
        if not mine:
            continue
        n = len(mine)
        mean = lambda key: sum(r.get(key) or 0 for r in mine) / n  # noqa: E731
        lines.append(f"{case:14s} {n:5d} {sum(r['answered'] for r in mine):8d} {sum(r['correct'] for r in mine):5d} "
                     f"{mean('turns'):6.1f} {mean('sub_calls'):9.1f} {mean('tokens_written'):8.0f} "
                     f"{mean('tokens_read'):8.0f} {mean('seconds'):8.0f}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="check the questions against the code and stop")
    ap.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    ap.add_argument("--only", nargs="+", metavar="ID", help="ask only these questions")
    ap.add_argument("--folder", default=os.path.join(ROOT, "bonsai"), help="the folder the questions are about")
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--resume", metavar="FILE", help="a result file of an earlier run: what it holds is not asked again")
    ap.add_argument("--out", metavar="FILE", help="write the result file here; if it is there already, continue it "
                                                  "as --resume does")
    ap.add_argument("--show", action="store_true", help="print each run in full, as `bonsai ask` does")
    ap.add_argument("--turns", type=int)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--max-temp", type=float)
    ap.add_argument("--history", choices=("auto", "template", "keep-think"))
    ap.add_argument("--fast", action="store_true", help="no pacing: about three times quicker, and the machine gets hot")
    args = ap.parse_args(argv)

    questions = load_questions(args.questions)["questions"]
    problems = stale(questions)
    for line in problems:
        print("stale:", line)
    if problems:
        print("The code has changed under the questions. Correct them before spending model time.")
        return 1
    print(f"{len(questions)} questions checked against the code: the lines that prove each answer are there")
    if args.verify:
        return 0
    if args.only:
        unknown = set(args.only) - {q["id"] for q in questions}
        if unknown:
            print("no such question:", ", ".join(sorted(unknown)))
            return 1
        questions = [q for q in questions if q["id"] in args.only]

    extra = []
    for flag, value in (("--turns", args.turns), ("--minutes", args.minutes), ("--max-temp", args.max_temp),
                        ("--history", args.history)):
        if value is not None:
            extra += [flag, str(value)]
    if args.fast:
        extra.append("--fast")

    out_dir = os.path.join(ROOT, "measure", "results")
    continued = args.resume or (args.out if args.out and os.path.exists(args.out) else None)
    path = continued or args.out or os.path.join(out_dir, f"ask_set-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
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
        if os.path.abspath(earlier.get("folder") or args.folder) != os.path.abspath(args.folder):
            print(f"that file is about {earlier.get('folder')}, not {args.folder}")
            return 1
        # a run that was cut short or lost the model server says nothing about the model: it is asked again
        rows = [r for r in earlier["rows"] if r.get("stop") not in ("interrupted", "model error")]
    done = {(r["case"], r["id"]) for r in rows}
    todo = [(case, q) for case in args.cases for q in questions if (case, q["id"]) not in done]
    print(f"{len(todo)} runs to make" + (f", {len(done)} already in {os.path.basename(path)}" if done else ""))

    def save() -> None:
        with open(path, "w") as f:
            json.dump({"folder": args.folder, "questions": args.questions, "options": extra, "rows": rows}, f, indent=1)

    stopped = False
    for i, (case, q) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {case}: {q['id']} ...", flush=True)
        try:
            row = run_one(args.folder, q, case, extra, args.show)
        except KeyboardInterrupt:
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
        verdict = "right" if row["correct"] else "wrong" if row["answered"] else f"no answer ({row['stop']})"
        print(f"   {verdict}: {str(row['answer'])[:80]!r} (expected {q['answer']!r}); {row['turns']} turns, "
              f"{row['sub_calls']} sub-calls, {row['tokens_written']} tokens written, {row['seconds']:.0f} s", flush=True)
    if stopped:
        print("stopped; what was finished is saved, and --resume continues it")
    if rows:
        save()
        print("\n" + table(rows))
        print("saved", path)
    return 130 if stopped else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
