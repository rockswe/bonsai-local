"""Tasks in a row, each one answered in a fresh run: the paper's gated chain and its hand-over.

A chain is a list of tasks. Only the first is visible. The model's code calls `unlock(answer)`; if
the answer passes that task's own check, the next task is released. `handoff(package)` then starts
a fresh run on it, with a new box and a new conversation, and returns when that run and every run
below it are done. The run that handed over submits its own answer last. So no conversation ever
holds the turns of an earlier task (the paper calls this tail recursion, Section 4.3).

The tool descriptions, the hint, the progress line and the gate's replies follow the paper's
experiment word for word (harness-cg, experiments/sec4.3_recursion_composition: run_gated.py,
gated_chain.py, header.py; MIT License, Copyright (c) 2026 az), because a model trained on its
released hand-over examples has seen exactly these texts.

Three things differ from the paper's runner. The package the model's code gets back from `unlock`
carries a short note where the next task's text would be: the text stays in the app, and `handoff`
looks the task up by its number. A package is accepted only for the task this run really released,
and each task gets one run at most. All runs of a chain share one time limit.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import rlm

# ---------------------------------------------------------------------- the paper's texts

UNLOCK_DESC = ("unlock(answer): submit your answer to the CURRENT task (a string in the format the question asks). Returns the NEXT task as a dict "
               "{'stage','of','question','context'} if the answer is correct, 'DONE' after the last task, or 'LOCKED: ...' if it is wrong (2 attempts per task). Later tasks are hidden until then.")
HANDOFF_DESC = "handoff(pkg): solve the task package returned by unlock (and every task after it) in a fresh RLM level; returns a list with that level's result and everything below it."

# For a model that was not trained on hand-over: the paper's "+ hint" setting.
_TEMPLATE = ("```repl\nmy_answer = <your final answer, as a string in the format the question asks>\npkg = unlock(my_answer)\nprint(pkg if not isinstance(pkg, dict) else {k: (v if k in ('stage', 'of') else '...') for k, v in pkg.items()})\n```")
HINT = ("[MANDATORY PROTOCOL - read before starting] You are solving a gated sequence of tasks. Your answer is NOT accepted by submitting it in `answer[\"content\"]`. "
        "Work out your answer as you normally would, then, in a repl cell, run EXACTLY this (fill in the answer):\n" + _TEMPLATE + "\n"
        "Case 1: `pkg` is a dict with a 'question' and 'context': the next tasks are in it. Do NOT solve them yourself. Run `down = handoff(pkg)` in the next cell. A fresh level solves the rest.\n"
        "Case 2: `pkg` starts with 'LOCKED': your answer was wrong; recompute it and call unlock again (one more attempt).\n"
        "Case 3: `pkg` == 'DONE': nothing is left.\n"
        "Only AFTER unlock (and handoff, if there was a pkg) has been called, finish with `answer[\"content\"] = my_answer; answer[\"ready\"] = True`. Never set `answer[\"ready\"]` before calling `unlock`.")
REMINDER = ("\n\n[REMINDER] Before you finish: you must have run `pkg = unlock(my_answer)` and, if pkg is a dict, `down = handoff(pkg)`. Submitting without calling `unlock` leaves the remaining tasks unsolved and scores zero.")
UNLOCK_DESC_STRONG = ("REQUIRED. unlock(answer): you MUST call this with your final answer (a string in the format the question asks) BEFORE submitting `answer['ready']`. Returns a dict "
                      "{'stage','of','question','context'} (the next task: pass it to handoff, do not solve it yourself), 'DONE', or 'LOCKED: ...' (wrong; 2 attempts per task).")
HANDOFF_DESC_STRONG = "REQUIRED whenever unlock returned a dict. handoff(pkg): pass that dict; a fresh RLM level solves the remaining tasks. Never solve the next task yourself."

NOT_A_PACKAGE = "handoff expects the task package returned by unlock"
# Stands where the next task's text would be in a package. The text itself never enters the box of
# the run that released it; `handoff` finds the task by the package's stage number.
SEALED = "[the data of this task is kept outside this session; pass this package to handoff]"

LABELS = "ABCDEFGH"


def progress_header(stage: int, n: int) -> str:
    """Where the model is in the chain. `stage` counts from 0."""
    def join(names: list[str]) -> str:
        return "none" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    what = f"{n} tasks in order: {', then '.join(LABELS[:n])}" if n > 1 else "1 task: A"
    return (f"[SEQUENCE] You need to solve {what}. So far you have solved: {join(list(LABELS[:stage]))}. "
            f"The task above is task {LABELS[stage]}.")


def level_prompt(question: str, stage: int, n: int, mode: str = "plain", header: bool | None = None) -> str:
    """What one run is asked. "plain": the question and the progress line, as in the training
    examples. "hint": the paper's protocol text around the question, for an untrained model."""
    if mode not in ("plain", "hint"):
        raise ValueError(f"mode must be 'plain' or 'hint', not {mode!r}")
    if header is None:
        header = mode == "plain"                 # the paper's settings for the two
    q = f"{question}\n\n{progress_header(stage, n)}" if header else question
    return q if mode == "plain" else HINT + "\n\n" + q + REMINDER


# ---------------------------------------------------------------------- the gate

@dataclass
class Task:
    question: str
    context: str | list[str]
    score: Callable[[str], float]            # the answer's score between 0 and 1, by the task's own rule
    threshold: float = 0.999                 # the score that opens the gate
    name: str = ""


class Gate:
    """Holds the tasks, checks answers, and releases the next task when one passes."""

    def __init__(self, tasks: list[Task], max_attempts: int = 2):
        if not 1 <= len(tasks) <= len(LABELS):
            raise ValueError(f"a chain has 1 to {len(LABELS)} tasks")
        self.tasks = list(tasks)
        self.n = len(self.tasks)
        self.max_attempts = max_attempts
        self.accepted: set[int] = set()
        self.attempts = [0] * self.n
        self.last_score: list[float | None] = [None] * self.n
        self.attempt_pass: list[int | None] = [None] * self.n
        self.log: list[tuple] = []           # (task, attempt, answer, score, passed)
        self._lock = threading.Lock()

    def package(self, i: int) -> dict:
        task = self.tasks[i]
        return {"stage": i + 1, "of": self.n, "question": task.question, "context": task.context}

    def _locked(self, i: int) -> str:
        left = self.max_attempts - self.attempts[i]
        return (f"LOCKED: wrong answer, {left} attempt{'s' if left != 1 else ''} left" if left > 0
                else "LOCKED: no attempts left; the chain stops here")

    def unlock(self, i: int, answer: Any) -> dict | str:
        """Check an answer to task i: the next task's package, "DONE" after the last, or "LOCKED: ..."."""
        with self._lock:
            if i > 0 and (i - 1) not in self.accepted:
                return "LOCKED: this task is not unlocked"
            if i in self.accepted:
                return "DONE" if i == self.n - 1 else self.package(i + 1)
            if self.attempts[i] >= self.max_attempts:
                return self._locked(i)
            self.attempts[i] += 1
            task = self.tasks[i]
            try:
                score = float(task.score(str(answer)))
            except Exception:  # noqa: BLE001 - an answer the check cannot read is a wrong answer
                score = 0.0
            self.last_score[i] = score
            passed = score >= task.threshold
            self.log.append((i, self.attempts[i], str(answer)[:200], score, passed))
            if not passed:
                return self._locked(i)
            self.accepted.add(i)
            self.attempt_pass[i] = self.attempts[i]
            return "DONE" if i == self.n - 1 else self.package(i + 1)

    def stats(self) -> dict:
        scores = [s if s is not None else 0.0 for s in self.last_score]
        return {"scores": scores, "mean": sum(scores) / self.n, "passed": len(self.accepted),
                "all_passed": len(self.accepted) == self.n, "attempts": list(self.attempts),
                "attempt_pass": list(self.attempt_pass)}


# ---------------------------------------------------------------------- the runs

@dataclass
class ChainResult:
    stop: str = ""                           # finished, interrupted, or why the first run could not start
    levels: list[dict] = field(default_factory=list)      # one per run, in the order they started
    tool_calls: dict = field(default_factory=lambda: {"unlock": 0, "handoff": 0})
    stats: dict = field(default_factory=dict)
    seconds: float = 0.0


class Chain:
    """Runs a chain: the first task, and through `handoff` each later task in a run of its own.

    `model` is what rlm.run takes. `mode` is "plain" for a model trained on the hand-over examples
    and "hint" for one that was not. Every run gets the paper's second set of instructions with the
    paper's sizes, because the training examples have it. `run_options` go to every rlm.run (for
    instance max_turns, max_sub_calls, code_block_feedback, box_options); `max_seconds` is one limit
    for the whole chain.
    """

    def __init__(self, gate: Gate, model, *, mode: str = "plain", header: bool | None = None,
                 max_seconds: float | None = None, run_options: dict | None = None,
                 on_event: Callable[[str, dict], None] | None = None):
        level_prompt("", 0, gate.n, mode)        # refuses an unknown mode before anything is started
        taken = sorted(set(run_options or {}) & {"tools", "orchestrator", "max_seconds", "on_event", "box"})
        if taken:
            raise ValueError(f"a chain sets these itself, so they cannot be in run_options: {', '.join(taken)}")
        self.gate, self.model, self.mode, self.header = gate, model, mode, header
        self.max_seconds = max_seconds
        self.run_options = {"max_turns": 20, **(run_options or {})}
        self.on_event = on_event
        self.result = ChainResult()
        self._answers: dict[int, list] = {}      # task -> what its run returned, once it has run
        self._started = 0.0

    def _note(self, kind: str, data: dict) -> None:
        if self.on_event:
            self.on_event(kind, data)

    def _seconds_left(self) -> float | None:
        if not self.max_seconds:
            return None
        return self.max_seconds - (time.monotonic() - self._started)

    def run(self) -> ChainResult:
        self._started = time.monotonic()
        try:
            self._level(0)
            self.result.stop = "finished"
        except KeyboardInterrupt:
            self.result.stop = "interrupted"
        finally:
            self.result.stats = self.gate.stats()
            self.result.seconds = time.monotonic() - self._started
        return self.result

    def _unlock(self, stage: int, answer: Any = None) -> dict | str:
        self.result.tool_calls["unlock"] += 1
        out = self.gate.unlock(stage, answer)
        self._note("unlock", {"stage": stage + 1, "answer": str(answer)[:200],
                              "reply": out if isinstance(out, str) else "next task released"})
        return {**out, "context": SEALED} if isinstance(out, dict) else out

    def _handoff(self, stage: int, package: Any = None) -> list | str:
        self.result.tool_calls["handoff"] += 1
        if not isinstance(package, dict) or not all(k in package for k in ("question", "context", "stage")):
            return NOT_A_PACKAGE
        nxt = stage + 1
        if package["stage"] != nxt + 1 or nxt >= self.gate.n or stage not in self.gate.accepted:
            return NOT_A_PACKAGE                 # not the task this run released
        if nxt in self._answers:
            return self._answers[nxt]            # that task has had its run
        left = self._seconds_left()
        if left is not None and left <= 0:
            raise RuntimeError("the time limit of the chain is used up; no further run was started")
        return self._level(nxt)

    def _level(self, stage: int) -> list:
        package = self.gate.package(stage)
        strong = self.mode == "hint"
        tools = {"unlock": {"tool": lambda answer=None: self._unlock(stage, answer),
                            "description": UNLOCK_DESC_STRONG if strong else UNLOCK_DESC},
                 "handoff": {"tool": lambda pkg=None: self._handoff(stage, pkg),
                             "description": HANDOFF_DESC_STRONG if strong else HANDOFF_DESC}}
        question = level_prompt(package["question"], stage, self.gate.n, self.mode, self.header)
        self._note("level", {"stage": stage + 1, "of": self.gate.n, "name": self.gate.tasks[stage].name})
        entry = {"stage": stage + 1, "name": self.gate.tasks[stage].name, "result": None}
        self.result.levels.append(entry)
        self._answers[stage] = [None]            # a second hand-over of this task while it runs gets this

        def event(kind: str, data: dict) -> None:
            self._note(kind, {**data, "stage": stage + 1})

        result = rlm.run(question, package["context"], self.model, tools=tools, orchestrator=rlm.PAPER_SIZES,
                         max_seconds=self._seconds_left(), on_event=event, **self.run_options)
        entry["result"] = result
        self._note("level_end", {"stage": stage + 1, "stop": result.stop, "answer": result.answer})
        if result.stop == "interrupted":
            raise KeyboardInterrupt              # the runs that are waiting on this one stop too
        self._answers[stage] = [result.answer]
        return self._answers[stage]
