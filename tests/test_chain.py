"""Tests for chains of tasks with hand-over (bonsai/chain.py): the gate, the paper's texts, and whole
chains run through real box sessions (local processes, no Docker) with a stand-in model."""

import hashlib
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paper_texts  # noqa: E402
from bonsai import chain, rlm  # noqa: E402
from test_box import LocalBox, Scripted, block  # noqa: E402

# The line the hand-over examples print after `unlock`, word for word.
STATUS = ('print(result if isinstance(result, str) else '
          'f"unlocked: next task received (stage {result[\'stage\']} of {result[\'of\']})")')


def say(prose: str, code: str) -> dict:
    return {"text": f"{prose}\n\n```repl\n{code}\n```"}


class Follows:
    """A stand-in model that works each task the way the hand-over examples do: look, unlock, hand
    over, submit. It finds the answers to try for a task by a word in the question."""

    def __init__(self, tries: dict[str, list[str]]):
        self.tries = tries
        self.calls: list[str] = []           # which task each call was about, in the order the calls came

    def root(self, messages: list[dict]) -> dict:
        key = next(k for k in self.tries if k in messages[1]["content"])
        self.calls.append(key)
        said = [m["content"] for m in messages if m["role"] == "assistant"]
        outputs = [m["content"] for m in messages if m["role"] == "user" and m["content"].startswith("REPL output")]
        last = outputs[-1] if outputs else ""
        if not said:
            return say("I'll start by probing the context.", "print(type(context).__name__, len(context), context[:20])")
        if "handoff returned" in last or "\nDONE\n" in last or "no attempts left" in last:
            return say("Submitting my answer.", 'answer["content"] = my_answer\nanswer["ready"] = True')
        if "unlocked: next task received" in last:
            return say("Handing it to a fresh level.",
                       "print(result['context'])\ndown = handoff(result)\nprint('handoff returned', len(down), 'result(s)', down)")
        guesses = self.tries[key]
        guess = guesses[min(sum("unlock(" in s for s in said), len(guesses) - 1)]
        return say("I have my answer.", f"my_answer = {guess!r}\nresult = unlock(my_answer)\n{STATUS}")

    def sub(self, prompt: str) -> dict:
        return {"text": "unused"}


def tasks(*names: str) -> list[chain.Task]:
    """Tasks named alpha, beta, ...: the answer to each is its first letter, upper case, and a 1."""
    return [chain.Task(question=f"What is the code of {name}?", context=f"{name.upper()} DATA " + "." * (i + 1),
                       score=lambda a, name=name: 1.0 if a == name[0].upper() + "1" else 0.0, name=name)
            for i, name in enumerate(names)]


class Texts(unittest.TestCase):
    def test_the_system_prompt_of_a_run_is_the_one_in_the_hand_over_examples(self):
        # every one of the 7,705 released examples has this system prompt (sha1 taken from the data set)
        tools = {"unlock": {"tool": len, "description": chain.UNLOCK_DESC},
                 "handoff": {"tool": len, "description": chain.HANDOFF_DESC}}
        text = rlm.system_prompt(tools, rlm.PAPER_SIZES)
        self.assertEqual(hashlib.sha1(text.encode()).hexdigest(), "4bc1b9e03d972e097b8f2f02ff6660c6f4841871")

    def test_the_progress_line(self):
        self.assertEqual(chain.progress_header(2, 4), "[SEQUENCE] You need to solve 4 tasks in order: A, then B, then C, "
                                                      "then D. So far you have solved: A and B. The task above is task C.")
        self.assertEqual(chain.progress_header(0, 1), "[SEQUENCE] You need to solve 1 task: A. So far you have solved: "
                                                      "none. The task above is task A.")
        self.assertIn("So far you have solved: A. The task above is task B.", chain.progress_header(1, 2))
        self.assertIn("So far you have solved: A, B and C. The task above is task D.", chain.progress_header(3, 4))

    def test_what_a_run_is_asked(self):
        self.assertEqual(chain.level_prompt("Q?", 0, 2), "Q?\n\n" + chain.progress_header(0, 2))
        self.assertEqual(chain.level_prompt("Q?", 0, 2, header=False), "Q?")
        self.assertEqual(chain.level_prompt("Q?", 1, 2, "hint"), chain.HINT + "\n\nQ?" + chain.REMINDER)
        with self.assertRaises(ValueError):
            chain.level_prompt("Q?", 0, 2, "flat")

    def test_the_copied_texts_are_the_papers_to_the_character(self):
        names = ["HINT", "REMINDER", "UNLOCK_DESC", "HANDOFF_DESC", "UNLOCK_DESC_STRONG", "HANDOFF_DESC_STRONG"]
        paper = paper_texts.strings("experiments/sec4.3_recursion_composition/run_gated.py", names)
        if paper is None:
            self.skipTest("the paper's repository is not checked out beside the project")
        for name in names:
            self.assertEqual(getattr(chain, name), paper[name], name)


class TheGate(unittest.TestCase):
    def test_a_right_answer_releases_the_next_task_and_the_last_one_ends_the_chain(self):
        gate = chain.Gate(tasks("alpha", "beta"))
        self.assertEqual(gate.unlock(1, "B1"), "LOCKED: this task is not unlocked")
        self.assertEqual(gate.unlock(0, "A1"), {"stage": 2, "of": 2, "question": "What is the code of beta?",
                                               "context": "BETA DATA .."})
        self.assertEqual(gate.unlock(0, "anything"), gate.package(1))      # asked again: the same package, no new attempt
        self.assertEqual(gate.unlock(1, "B1"), "DONE")
        self.assertEqual(gate.stats(), {"scores": [1.0, 1.0], "mean": 1.0, "passed": 2, "all_passed": True,
                                        "attempts": [1, 1], "attempt_pass": [1, 1]})

    def test_two_wrong_answers_close_the_gate_for_good(self):
        gate = chain.Gate(tasks("alpha", "beta"))
        self.assertEqual(gate.unlock(0, "no"), "LOCKED: wrong answer, 1 attempt left")
        self.assertEqual(gate.unlock(0, "nope"), "LOCKED: no attempts left; the chain stops here")
        self.assertEqual(gate.unlock(0, "A1"), "LOCKED: no attempts left; the chain stops here")     # too late
        self.assertEqual(gate.stats()["attempts"], [2, 0])
        self.assertEqual(gate.log, [(0, 1, "no", 0.0, False), (0, 2, "nope", 0.0, False)])
        three = chain.Gate(tasks("alpha"), max_attempts=3)
        self.assertEqual(three.unlock(0, "no"), "LOCKED: wrong answer, 2 attempts left")

    def test_the_tasks_own_check_decides_and_a_check_that_fails_counts_as_wrong(self):
        def broken(answer):
            raise ValueError("cannot read this")
        partial = chain.Task("q", "c", lambda a: 0.85, threshold=0.8)
        gate = chain.Gate([partial, chain.Task("q2", "c2", broken)])
        self.assertIsInstance(gate.unlock(0, "roughly right"), dict)
        self.assertEqual(gate.unlock(1, "x"), "LOCKED: wrong answer, 1 attempt left")
        self.assertEqual(gate.stats()["scores"], [0.85, 0.0])
        with self.assertRaises(ValueError):
            chain.Gate([])


class CountingBox(LocalBox):
    made: list = []

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        CountingBox.made.append(self)


class WholeChains(unittest.TestCase):
    def setUp(self):
        CountingBox.made = []
        real = rlm.Box
        rlm.Box = CountingBox
        self.addCleanup(setattr, rlm, "Box", real)
        self.seen = []

    def run_chain(self, gate, model, **kw):
        c = chain.Chain(gate, model, on_event=lambda kind, d: self.seen.append((kind, d)), **kw)
        result = c.run()
        self.assertTrue(all(box.dead for box in CountingBox.made))        # every run's box was closed
        return result

    def test_three_tasks_each_answered_in_a_run_of_its_own(self):
        model = Follows({"alpha": ["A1"], "beta": ["B1"], "gamma": ["G1"]})
        gate = chain.Gate(tasks("alpha", "beta", "gamma"))
        r = self.run_chain(gate, model)
        self.assertEqual((r.stop, r.tool_calls), ("finished", {"unlock": 3, "handoff": 2}))
        self.assertEqual(r.stats, {"scores": [1.0, 1.0, 1.0], "mean": 1.0, "passed": 3, "all_passed": True,
                                   "attempts": [1, 1, 1], "attempt_pass": [1, 1, 1]})
        self.assertEqual([(lv["stage"], lv["name"], lv["result"].answer, lv["result"].stop) for lv in r.levels],
                         [(1, "alpha", "A1", "answered"), (2, "beta", "B1", "answered"), (3, "gamma", "G1", "answered")])
        self.assertEqual(len(CountingBox.made), 3)
        # a later task is worked on while the run before it waits, and that run submits afterwards
        self.assertEqual(model.calls, ["alpha"] * 3 + ["beta"] * 3 + ["gamma"] * 3 + ["beta", "alpha"])
        first, second, third = (lv["result"].history for lv in r.levels)
        for history, name, text in ((first, "alpha", "ALPHA DATA ."), (second, "beta", "BETA DATA .."),
                                    (third, "gamma", "GAMMA DATA ...")):
            # each run starts from nothing: the hand-over system prompt, its own question, its own text
            self.assertEqual(hashlib.sha1(history[0]["content"].encode()).hexdigest(),
                             "4bc1b9e03d972e097b8f2f02ff6660c6f4841871")
            stage = ("alpha", "beta", "gamma").index(name)
            self.assertEqual(history[1]["content"],
                             f"Answer the following: What is the code of {name}?\n\n{chain.progress_header(stage, 3)}\n\n"
                             f"Your context is a str of {len(text)} total characters. Each sub-LLM call can handle roughly "
                             f"~100k tokens at once.")
            self.assertEqual(history[2]["content"][-10:], "Turn 1/20:")
            self.assertEqual(history[4]["content"].split("\n")[2], f"str {len(text)} {text}")
            others = {"alpha", "beta", "gamma"} - {name}
            self.assertFalse([m for m in history if any(f"code of {o}" in m["content"] for o in others)])
        # the run that released a task held a note in place of the task's text, and got the answer back
        self.assertIn(f"REPL output:\n\n{chain.SEALED}\nhandoff returned 1 result(s) ['B1']\n", first[10]["content"])
        self.assertIn("REPL variables: ['answer', 'context_0', 'context', 'my_answer', 'result', 'down']", first[10]["content"])
        self.assertIn("\nDONE\n", third[7]["content"])
        self.assertEqual([d["stage"] for kind, d in self.seen if kind == "level"], [1, 2, 3])
        self.assertEqual([d["stage"] for kind, d in self.seen if kind == "level_end"], [3, 2, 1])

    def test_a_wrong_answer_gets_one_more_try_and_two_end_the_chain(self):
        model = Follows({"alpha": ["bad", "A1"], "beta": ["no", "nope"], "gamma": ["G1"]})
        r = self.run_chain(chain.Gate(tasks("alpha", "beta", "gamma")), model)
        self.assertEqual(r.stats, {"scores": [1.0, 0.0, 0.0], "mean": 1 / 3, "passed": 1, "all_passed": False,
                                   "attempts": [2, 2, 0], "attempt_pass": [2, None, None]})
        self.assertEqual((r.tool_calls, len(r.levels)), ({"unlock": 4, "handoff": 1}, 2))        # gamma never started
        beta = r.levels[1]["result"]
        self.assertEqual((beta.answer, beta.stop), ("nope", "answered"))
        self.assertIn("LOCKED: wrong answer, 1 attempt left", beta.history[7]["content"])
        self.assertIn("LOCKED: no attempts left; the chain stops here", beta.history[10]["content"])
        self.assertNotIn("gamma", model.calls)

    def test_handoff_takes_only_the_package_this_run_released_and_runs_a_task_once(self):
        probe = ("print(handoff({'stage': 2, 'of': 2, 'question': 'mine', 'context': 'mine'}))\nprint(handoff('text'))\n"
                 "print(handoff({'stage': 2}))")
        go = ("result = unlock('A1')\nprint(sorted(result), result['question'])\nfake = dict(result, stage=3)\n"
              "print(handoff(fake))\ndown = handoff(result)\nagain = handoff(result)\nprint(down, again)")
        model = Scripted([block(probe), block(go),
                          block("print(context)\nr = unlock('B1')\nprint(r, handoff(r))\nanswer['content'] = 'B1'\nanswer['ready'] = True"),
                          block("answer['content'] = 'A1'\nanswer['ready'] = True")])
        r = self.run_chain(chain.Gate(tasks("alpha", "beta")), model)
        first, second = (lv["result"] for lv in r.levels)
        self.assertEqual(first.history[4]["content"].split("\n")[2:5], [chain.NOT_A_PACKAGE] * 3)      # nothing released yet
        self.assertEqual(first.history[7]["content"].split("\n")[2:5],
                         ["['context', 'of', 'question', 'stage'] What is the code of beta?", chain.NOT_A_PACKAGE,
                          "['B1'] ['B1']"])
        self.assertEqual(len(r.levels), 2)                                 # the second hand-over started no second run
        self.assertEqual(second.history[4]["content"].split("\n")[2:4], ["BETA DATA ..", f"DONE {chain.NOT_A_PACKAGE}"])
        self.assertEqual((r.stats["passed"], r.tool_calls), (2, {"unlock": 2, "handoff": 7}))

    def test_ctrl_c_in_a_later_run_stops_the_runs_that_wait_for_it(self):
        model = Scripted([block("result = unlock('A1')\ndown = handoff(result)\nprint('never printed')"),
                          KeyboardInterrupt(), block("print('never asked')")])
        r = self.run_chain(chain.Gate(tasks("alpha", "beta")), model)
        self.assertEqual(r.stop, "interrupted")
        self.assertEqual([lv["result"].stop for lv in r.levels], ["interrupted", "interrupted"])
        self.assertEqual((r.stats["passed"], len(model.replies)), (1, 1))

    def test_all_runs_share_one_time_limit(self):
        slow = "import time\ntime.sleep(0.8)\nresult = unlock('A1')\ndown = handoff(result)"
        model = Scripted([block(slow), block("print('never asked')")])
        r = self.run_chain(chain.Gate(tasks("alpha", "beta")), model, max_seconds=0.5)
        only = r.levels[0]["result"]
        self.assertEqual((len(r.levels), only.stop, r.stats["passed"]), (1, "time limit", 1))
        self.assertIn("RuntimeError: handoff() failed: RuntimeError: the time limit of the chain is used up; no further "
                      "run was started", only.history[4]["content"])

    def test_a_model_that_was_not_trained_on_hand_over_gets_the_papers_hint(self):
        model = Scripted([block("pkg = unlock('A1')\nprint(pkg)\nanswer['content'] = 'A1'\nanswer['ready'] = True")])
        r = self.run_chain(chain.Gate(tasks("alpha")), model, mode="hint", run_options={"max_turns": 60})
        history = r.levels[0]["result"].history
        self.assertIn(f"- `unlock`: {chain.UNLOCK_DESC_STRONG}\n- `handoff`: {chain.HANDOFF_DESC_STRONG}\n", history[0]["content"])
        self.assertTrue(history[1]["content"].startswith("Answer the following: " + chain.HINT + "\n\nWhat is the code of "
                                                         "alpha?" + chain.REMINDER + "\n\nYour context is a str of"))
        self.assertNotIn("[SEQUENCE]", history[1]["content"])
        self.assertEqual((history[2]["content"][-10:], r.stats["all_passed"]), ("Turn 1/60:", True))
        with self.assertRaises(ValueError):
            chain.Chain(chain.Gate(tasks("alpha")), model, mode="flat")

    def test_what_a_chain_sets_itself_cannot_be_passed_as_an_option_of_its_runs(self):
        for name in ("tools", "orchestrator", "max_seconds", "on_event", "box"):
            with self.assertRaises(ValueError) as caught:
                chain.Chain(chain.Gate(tasks("alpha")), Scripted([]), run_options={name: None})
            self.assertIn(name, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
