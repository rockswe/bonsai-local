"""The loop that lets the model work on a long text through code: the paper's harness, run locally.

The model never sees the document. It sees a question and a Python session (the box) holding the
document as `context`, writes one block of code per turn, reads what the block printed, and
submits by setting `answer`. Its code can ask the same model about a piece of text (`llm_query`).

Prompts, message layout, parsing and limits follow the harness the adapter was trained with
(harness-cg, src/rlm_train: prompts.py, env.py, proxy.py; MIT License, Copyright (c) 2026 az),
because a trained model depends on that exact format. The line that lists extra tools is worded as
in the `rlm` library the paper's hand-over runs used (rlms 0.1.3, rlm/utils/prompts.py and
rlm/environments/base_env.py; MIT License, Alex Zhang). The loop itself is plain Python with no
framework behind it. Model-written code only ever runs inside the box.
"""

from __future__ import annotations

import ast
import difflib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import prompt as chatml
from .box.box import Box, BoxError

# The harness's system prompt, to the character (including its wording slips). The one slot is for
# the list of extra tools; it is empty unless a run is given tools.
SYSTEM_PROMPT_TEMPLATE = '''You are a Recursive Language Model (RLM): a language model with a prompt, and a very important context stored in a Python REPL related to that prompt.
You can iteratively interact with the a Python REPL, which has access to LLM calls as a function. You will be queried turn-by-turn until you have an answer to the query.

To use the REPL, you need to write code in ```repl``` blocks; the REPL persists across turns. Available in the REPL:
- `context`: the important, potentially very long information related to the prompt (typically `str` or `list[str]`).
- `llm_query(prompt: str, model: str | None = None) -> str`: a single sub-LLM completion. Use for extraction, summarization, or Q&A over a chunk of text. Sub-LLM context window ≈ 500K chars.
- `llm_query_batched(prompts: list[str], model=None) -> list[str]`: concurrently call several LLM calls in parallel over a list of prompts; same order out as in.
- `rlm_query(prompt, model=None)` / `rlm_query_batched(prompts, model=None)`: recursive RLM sub-calls. Fall back to `llm_query` / `llm_query_batched` when recursion is disabled.
- `SHOW_VARS() -> str`: list every variable currently in the REPL.
- `answer`: dict initialized to `{{"content": "", "ready": False}}`. To submit, set `answer["content"]` to the final answer and `answer["ready"] = True` inside a ```repl``` block.
{custom_tools_section}

REPL outputs over ~20K characters are truncated, so for longer payloads slice `context` and pass slices through `llm_query` rather than `print`-ing them whole. The REPL is NOT a Jupyter cell — only `print(...)` output (stdout) is shown back to you between turns; a bare expression on the last line is silently discarded. Always wrap inspections in `print(...)`.

As a general strategy, you should start by probing your context to understand it better (e.g. print a few lines, count them, etc.). Then, use the REPL to build up an answer to the query.

Plan in prose, then execute one ```repl``` block every turn, get feedback from the output, then continue on the next turn. Do not flip `answer["ready"] = True` on turn 1 without first inspecting `context`.
'''
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(custom_tools_section="")

FIRST_TURN_NOTE = ("You have not interacted with the REPL environment or seen your prompt / context yet. "
                   "Look at the context first; do not provide a final answer yet.\n\n")
MAX_REPL_OUTPUT_CHARS = 20_000      # per block, as shown to the model

# What the harness's prompts say one sub-call can take: a sentence in the system prompt above, and
# one in the first message. They were written for servers with a window several times a laptop's.
# A run can be told the real size instead (`sub_call_tokens`); both sentences are then written
# with it, and nothing else changes. Left alone they are the harness's, to the character.
PAPER_SUB_CALL_WINDOW = "Sub-LLM context window ≈ 500K chars."
PAPER_SUB_CALL_NOTE = "Each sub-LLM call can handle roughly ~100k tokens at once."
# Characters to the token, for the sentence that gives the size in characters: prose has about 4
# and code about 3. Tables of figures have 2 or fewer, so one of that many characters does not fit.
CHARS_PER_TOKEN = 3


def sub_call_sentences(tokens: int | None = None) -> tuple[str, str]:
    """(the sentence in the system prompt, the one in the first message) on the size of a sub-call.

    Without a size, the harness's two. With one (in tokens of prompt), the same two with that size
    in them, in whole thousands rounded down."""
    if tokens is None:
        return PAPER_SUB_CALL_WINDOW, PAPER_SUB_CALL_NOTE
    k = max(1, int(tokens) // 1000)
    return (f"Sub-LLM context window ≈ {k * CHARS_PER_TOKEN}K chars.",
            f"Each sub-LLM call can handle roughly ~{k}k tokens at once.")


# The paper's second set of instructions (its "orchestrator prompt"), added after the system prompt
# when asked for. The two sizes in it are slots: how much text one sub-call takes, and how many
# sub-calls go in one batch. With the paper's sizes the text is the paper's, to the character.
PAPER_SIZES = (100_000, 20)
ORCHESTRATOR_TEMPLATE = "\n\n".join([
    "As an RLM, you should act as an orchestrator, not a solver.",
    ("Directly after you probe the `context` and understand your task, pause and plan: "
     "state explicitly how the task decomposes into sub-LLM / REPL steps, and sketch "
     "the concrete sequence of turns — what each turn computes and which sub-LLM call "
     "(if any) it issues — like a condensed trajectory, before you execute them. "
     "Then execute one turn at a time: after each step `print` a small sample of the "
     "result, verify it looks right, and only flip `answer[\"ready\"] = True` once you "
     "have actually printed the candidate answer. If you are running out of turns "
     "without a confirmed answer, submit your best inference rather than letting the "
     "rollout terminate unsubmitted."),
    ("Your own context window is small. Push every long-context operation that would "
     "not fit comfortably in your own working window — reading, summarizing, "
     "classifying, verifying, answering sub-questions, even recapping your own "
     "progress — into `llm_query` / `llm_query_batched` calls instead of pulling that "
     "text into your own message stream. (Conversely: if a Python keyword / regex "
     "search over `context` would already pin the answer, or if a single visible "
     "passage already contains it, just read it directly — sub-LMs are for when the "
     "raw text won't fit or the question needs semantic interpretation.) Long REPL "
     "stdout pollutes history the same way raw `context` does: if you want a recap, "
     "ask `llm_query` for a 1–2 sentence summary and `print` only that. Aggregate "
     "the small results back in the REPL."),
    ("Sub-LLMs have no REPL; they only see the prompt and the `context` slice you pass "
     "them. Hand them clean, focused inputs and ask for terse, structured outputs you "
     "can manipulate programmatically."),
    ("Sub-call budget is finite on two independent axes, and `llm_query_batched` only "
     "parallelizes — it does not relax either. (1) Per-prompt capacity: a single "
     "sub-call answers well only when its input stays modestly sized — a useful rough "
     "ceiling is ~<CHARS> characters per prompt, less when the text is dense. Pack each "
     "prompt close to that capacity (a chunk of many items, a whole document) so one "
     "call accomplishes a lot of work. (2) Per-batch fan-out: `llm_query_batched` "
     "concurrency is bounded too — a useful rough ceiling is ~<BATCH> prompts per batch. "
     "Tiny-prompt mega-batches (hundreds or thousands of single-item prompts) are the "
     "anti-pattern; fat-prompt small batches are correct. For many independent units, "
     "use several ~<BATCH>-wide batches of full-capacity prompts in sequence, not one "
     "mega-batch of tiny prompts. When the work can be expressed either as a "
     "sequential loop of `llm_query`s or as one comparably-sized batched call, "
     "prefer batched — same total work, far fewer turns burned. After Python-side "
     "filtering has narrowed the candidate set, batch-extract the survivors rather "
     "than reading them by hand. If the raw workload exceeds both budgets at once "
     "(e.g. a context far larger than ~<BATCH> × <CHARS> chars), don't brute-force it: "
     "filter aggressively in Python first to a tractable subset, or stage the task — "
     "a cheap coarse pass narrows candidates, then a targeted second pass extracts "
     "from the survivors."),
    ("Reserve your own tokens for high-level decisions: what to ask next, how to combine "
     "sub-LM outputs, when to finalize. Delegate everything else."),
])

# Names a tool may not take: the session's own.
RESERVED_NAMES = frozenset({"llm_query", "llm_query_batched", "rlm_query", "rlm_query_batched", "SHOW_VARS",
                            "answer", "context", "history"})

# What a run that works on a project has besides `context`: the same files on disk in the box, and
# these functions for them (they live in the box, beside the files). The lines go where the harness
# lists custom tools. No model was trained with them; they are written for one that reads them cold.
PROJECT_TOOLS = {
    "list_files": "list_files(): the paths of the project's files, relative to the project folder (the current folder).",
    "read_file": "read_file(path): the text of one file.",
    "replace_in_file": ("replace_in_file(path, old, new): change one place in a file. `old` is text that is in the file "
                        "exactly once, copied exactly with its indentation; it is replaced by `new`."),
    "write_file": "write_file(path, text): create a file with this text, or replace the whole of an existing one.",
    "run_tests": ("run_tests(): run the project's tests and return the exit code and the end of their output. "
                  "Run it after a change, and `print` what it returns."),
}


def _short(n: int) -> str:
    """100000 -> '100K', as the paper writes sizes."""
    return f"{n // 1000}K" if n >= 1000 and n % 1000 == 0 else f"{n:,}"


def orchestrator_prompt(sizes: tuple[int, int] = PAPER_SIZES) -> str:
    """The second set of instructions, with (characters per sub-call, sub-calls per batch) filled in."""
    chars, batch = sizes
    return ORCHESTRATOR_TEMPLATE.replace("<CHARS>", _short(int(chars))).replace("<BATCH>", str(int(batch)))


def listed_tools(tools: dict[str, dict] | None, project: bool = False) -> dict[str, dict] | None:
    """What the system prompt lists as custom tools: the project's functions first, if there is a project."""
    if not project:
        return tools
    return {**{name: {"description": text} for name, text in PROJECT_TOOLS.items()}, **(tools or {})}


def tools_section(tools: dict[str, dict] | None) -> str:
    """The system prompt's lines about extra tools, worded as the `rlm` library words them."""
    if not tools:
        return ""
    lines = [f"- `{name}`: {entry.get('description') or 'A custom function'}" for name, entry in tools.items()]
    return "\n6. Custom tools and data available in the REPL:\n" + "\n".join(lines)


# What the model is told when its code calls one of the extra tools on a line by itself, so that
# what the tool gave back goes nowhere. The prompt says that only printed output is shown, and the
# plain model still does it: on 2026-11-30 it called `search("...")` that way four times in one
# run, took the silence for an empty result, gave the search up and ran out of time. The text is
# this program's own, and only a run that was given tools can meet it. A tool may name the way to
# print what it returns (`to_print`); otherwise the note shows the call wrapped in print().
TOOL_VALUE_DISCARDED = ("Note: `{name}(...)` stood on a line by itself, so what it returned was discarded and is not "
                        "shown. Print it, for instance `{to_print}`.")


def discarded_tool_calls(code: str, tools: dict[str, dict]) -> list[str]:
    """The extra tools that a block calls as a statement of its own, in the order of the code."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []
    found = sorted((node.lineno, node.col_offset, node.value.func.id) for node in ast.walk(tree)
                   if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Name) and node.value.func.id in tools)
    return list(dict.fromkeys(name for _, _, name in found))


def discarded_note(code: str, tools: dict[str, dict]) -> str:
    """The note for each such tool, one to a line; empty if the block throws no tool's value away."""
    return "\n".join(TOOL_VALUE_DISCARDED.format(name=name, to_print=tools[name].get("to_print") or f"print({name}(...))")
                     for name in discarded_tool_calls(code, tools))


def system_prompt(tools: dict[str, dict] | None = None, orchestrator: tuple[int, int] | None = None,
                  sub_call_tokens: int | None = None) -> str:
    template = SYSTEM_PROMPT_TEMPLATE
    if sub_call_tokens is not None:
        template = template.replace(PAPER_SUB_CALL_WINDOW, sub_call_sentences(sub_call_tokens)[0])
    text = template.format(custom_tools_section=tools_section(tools))
    return f"{text}\n\n{orchestrator_prompt(orchestrator)}" if orchestrator else text


def first_messages(root_prompt: str, context: str | list[str], max_turns: int, *,
                   tools: dict[str, dict] | None = None, orchestrator: tuple[int, int] | None = None,
                   sub_call_tokens: int | None = None, project: bool = False) -> list[dict]:
    """System prompt, the question with a note on the context's size, and the first turn prompt."""
    kind = "str" if isinstance(context, str) else "list"
    total = len(context) if isinstance(context, str) else sum(len(c) for c in context)
    body = f"Your context is a {kind} of {total} total characters. {sub_call_sentences(sub_call_tokens)[1]}"
    return [{"role": "system", "content": system_prompt(listed_tools(tools, project), orchestrator, sub_call_tokens)},
            {"role": "user", "content": f"Answer the following: {root_prompt}\n\n{body}" if root_prompt else body},
            turn_prompt(0, max_turns)]


def turn_prompt(index: int, max_turns: int) -> dict:
    prompt = f"Turn {index + 1}/{max_turns}:"
    return {"role": "user", "content": (FIRST_TURN_NOTE + prompt) if index == 0 else prompt}


def strip_leaked_reasoning(text: str) -> str:
    """Drop reasoning that leaked into the reply (up to the last </think>), so code drafted there is not run."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.replace("<think>", "").lstrip("\n")


def find_code_blocks(text: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"```repl\s*\n(.*?)\n```", text, re.DOTALL)]


# What the harness tells the model after a reply with no runnable block, when that is switched on
# (its RLM_TRAIN_CODE_BLOCK_FEEDBACK=1, the setting of the paper's Section 4 evaluations). Word for word.
UNCLOSED_FENCE_MSG = (
    "No REPL output: your message ended in the middle of a ```repl block, so "
    "the block never closed and nothing ran. Your turn has a hard output "
    "limit and you exceeded it. Send a MUCH shorter block -- a few lines that "
    "print one intermediate result -- and build up what you need over several "
    "turns. Do not resend the block you just wrote."
)
NO_FENCE_MSG = (
    "No REPL output: your message contained no ```repl block, so nothing ran. "
    "Put the code you want executed inside a ```repl fenced block."
)


def missing_code_block_message(reply_text: str) -> list[dict]:
    """The message for a reply that ran nothing: one text if a block was cut off, another if there was none."""
    opens = reply_text.count("```repl")
    closes = reply_text.count("```") - opens
    return [{"role": "user", "content": UNCLOSED_FENCE_MSG if opens and closes < opens else NO_FENCE_MSG}]


# What a run is asked when it is out of turns or out of time with no answer, if that is switched on
# (`answer_at_limit`): one more request, for the best answer from what has been found so far. The
# keys are the limits it is asked at. A run that is stopped because it repeats itself is not asked:
# tried on 2026-11-26, such a run wrote its program once more or gave a wrong answer. These texts
# are this program's own. The harness has such a request as well (default_answer_at_limit, off in
# the paper's LooGLE runs): at the turn limit only, worded "Please provide a final answer to the
# user's question based on the information provided.", and it takes the reply as the answer
# whatever the reply is.
AT_LIMIT_WHY = {
    "turn limit": "That was the last turn.",
    "time limit": "The time for this task is used up.",
}
AT_LIMIT_ASK = ("Submit your best answer now, from what you have found so far: in one short ```repl``` block, set "
                "`answer[\"content\"]` to it and `answer[\"ready\"] = True`. Do not start anything new.")


def at_limit_message(stop: str) -> dict:
    return {"role": "user", "content": f"{AT_LIMIT_WHY[stop]} {AT_LIMIT_ASK}"}


# A reply to that request can give no answer: it goes on working, or its block fails. Then there is
# a second request, and its reply is begun for the model (if the model can be asked that way, see
# LlamaModel.finish), so that all it can write is the answer, into the string that stands open.
# Seen on 2026-11-30 with the trained adapter, which has never met the first request: in 8 of 14
# runs at the time limit it answered it with more work, and the run ended with no answer.
AT_LIMIT_AGAIN = "No answer was submitted. Write it now."
AT_LIMIT_BEGIN = '```repl\nanswer["content"] = "'


def begun_answer(rest: str) -> str | None:
    """The answer in a reply that was begun with AT_LIMIT_BEGIN, from what the model wrote after it.

    It ends at the quote that closes the string, which is the first one with nothing after it on
    its line. A string that is never closed (the reply ran out) ends where the block does."""
    closed = re.search(r'(?<!\\)"[ \t]*(?:\n|$)', rest)
    raw = rest[:closed.start()] if closed else re.split(r'\n```|\nanswer\[', rest, maxsplit=1)[0]
    try:
        text = ast.literal_eval(f'"{raw}"')          # what the string holds: \" and \n as the model wrote them
        if not isinstance(text, str):
            text = raw
    except (SyntaxError, ValueError):
        text = raw.replace('\\"', '"').replace("\\n", "\n")
    return text.strip() or None


# What is done when the server says a request at a limit is longer than the model's context: the
# newest output is cut until the request fits. Seen on 2026-11-30 as well: two runs with the
# adapter, whose slots are half as large (24,576 tokens), ended with no answer for this reason.
TOO_LARGE_NUMBERS = re.compile(r"\((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")
CUT_MARK = re.compile(r"\.\.\. \+ \[(\d+) chars\.\.\.\]$")
ROOM_KEPT = 1500              # tokens left free after the cut, for the reply and what follows it
SHORTEST_OUTPUT = 400         # an output is not cut below this many characters
FITTING_TRIES = 4


def make_room(history: list[dict], error: Exception, room: int = ROOM_KEPT) -> bool:
    """Cut the end off the newest output in `history` that can still be cut, for a request that
    was refused as too long. The cut is marked as the harness marks an output it has cut itself.

    How much goes is worked out from the numbers in the server's refusal, if it has them (how long
    the request was and how long it may be, in tokens); otherwise half of the output goes. Only
    the newest output is touched, so everything before it stays in the server's cache. False if
    no output is left that could be cut."""
    for i in range(len(history) - 1, -1, -1):
        text = history[i]["content"]
        if history[i]["role"] != "user" or not text.startswith("REPL output") or len(text) <= SHORTEST_OUTPUT:
            continue
        before = CUT_MARK.search(text)               # the harness cut this output already: count that in
        gone = int(before.group(1)) if before else 0
        body = text[:before.start()] if before else text
        numbers = TOO_LARGE_NUMBERS.search(str(error))
        if numbers:
            asked, there = int(numbers.group(1)), int(numbers.group(2))
            per_token = sum(len(m["content"]) for m in history) / max(asked, 1)
            drop = int((asked - there + room) * per_token)
        else:
            drop = len(body) // 2
        kept = max(SHORTEST_OUTPUT, len(body) - max(drop, 1))
        if kept >= len(body):
            continue
        history[i] = {**history[i], "content": body[:kept] + f"... + [{len(body) - kept + gone} chars...]"}
        return True
    return False


def format_repl_outputs(outputs: list[dict], max_chars: int | None = MAX_REPL_OUTPUT_CHARS) -> list[dict]:
    """One user message with what each block of a turn printed, or nothing if the turn had no block."""
    if not outputs:
        return []
    parts = []
    for i, o in enumerate(outputs):
        header = f"REPL output (block {i + 1}):" if len(outputs) > 1 else "REPL output:"
        parts.append(f"{header}\n{_format_one(o, max_chars)}")
    return [{"role": "user", "content": "\n\n".join(parts)}]


def _format_one(o: dict, max_chars: int | None) -> str:
    parts = []
    if o.get("stdout"):
        parts.append(f"\n{o['stdout']}")
    if o.get("stderr"):
        parts.append(f"\n{o['stderr']}")
    if o.get("locals_keys"):
        parts.append(f"REPL variables: {list(o['locals_keys'])}\n")
    body = "\n\n".join(parts) if parts else "No output"
    if max_chars is not None and len(body) > max_chars:
        body = body[:max_chars] + f"... + [{len(body) - max_chars} chars...]"
    return body


# ---------------------------------------------------------------------- sub-calls

SUB_LOG_MAX_CHARS = 6_000


class SubCalls:
    """Answers the box's requests for a sub-call with the model, within a budget.

    The refusal texts are the harness's, word for word: the model has seen them in training.
    The one for the time limit is this program's own: the harness has no such limit. Past
    `deadline` (a time.monotonic() value) no further sub-call reaches the model, so a run with a
    time limit cannot go on for long inside one block that asks for many of them.
    """

    OUT_OF_TIME = "time limit reached: no more sub-calls are answered in this run."

    def __init__(self, model, cap: int = 80, on_event: Callable[[str, dict], None] | None = None,
                 deadline: float | None = None):
        self.model = model
        self.cap = cap
        self.on_event = on_event
        self.deadline = deadline
        self.refused_for_time = 0        # sub-calls turned away because the run's time was up
        self.used = 0                    # successful calls only, as the harness counts them
        self.log: list[dict] = []
        self.calls: list[dict] = []

    def out_of_time(self) -> bool:
        return self.deadline is not None and time.monotonic() > self.deadline

    def __call__(self, prompts: list[str], batched: bool) -> dict:
        cap, used = self.cap, self.used
        if not batched:
            if cap and cap > 0 and used + 1 > cap:
                return {"error": f"sub-call budget exhausted ({used}/{cap}). Filter your work in Python first; "
                                 "then issue targeted llm_query / llm_query_batched calls on the survivors."}
            if self.out_of_time():
                self.refused_for_time += 1
                return {"error": self.OUT_OF_TIME}
            try:
                return {"response": self._one(prompts[0])}
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001
                return {"error": str(e), "too_large": _is_too_large(e)}
        if cap and cap > 0 and used + len(prompts) > cap:
            return {"error": f"sub-call budget would be exceeded by this batched call: used={used}, "
                             f"batch_size={len(prompts)}, cap={cap}. No sub-LM calls were dispatched. Filter the "
                             "prompts list in Python first (e.g. regex over `context`, then llm_query_batched on "
                             "the ~20 survivors)."}
        responses = []
        for p in prompts:
            if self.out_of_time():           # checked before each one: a batch runs one call after another here
                self.refused_for_time += 1
                responses.append(f"Error: {self.OUT_OF_TIME}")
                continue
            try:
                responses.append(self._one(p))
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001
                responses.append(f"Error: {e}")
        return {"responses": responses}

    def _one(self, prompt: str) -> str:
        reply = self.model.sub(prompt)
        text = reply.get("text") or ""
        self.used += 1
        self.calls.append({"root": False, **_stats(reply)})
        self.log.append({"i": len(self.log), "prompt_chars": len(prompt), "response_chars": len(text),
                         "prompt": prompt[:SUB_LOG_MAX_CHARS], "response": text[:SUB_LOG_MAX_CHARS]})
        if self.on_event:
            self.on_event("sub", {"prompt_chars": len(prompt), "response_chars": len(text), **_stats(reply)})
        return text


def _is_too_large(e: Exception) -> bool:
    msg = str(e)
    return any(s in msg for s in ("exceeds the available context size", "exceed_context_size",
                                  "exceeds the model's maximum context length", "exceeds maximum context length"))


def _stats(reply: dict) -> dict:
    return {k: reply.get(k) for k in ("prompt_tokens", "read_tokens", "reused_tokens", "reply_tokens",
                                      "read_ms", "reply_ms", "wall_ms", "stop")}


# ---------------------------------------------------------------------- the loop

@dataclass
class Result:
    answer: str | None = None
    # why it ended: answered, turn limit, time limit, repeating, interrupted, model error, box stopped, sub-call limit
    stop: str = ""
    # True if the answer is the reply to the one request made at a limit; `stop` then still names the limit
    at_limit: bool = False
    error: str | None = None
    turns: int = 0
    sub_calls: int = 0
    blocks_run: int = 0
    seconds: float = 0.0
    history: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)       # one entry per model call, root and sub
    sub_log: list[dict] = field(default_factory=list)
    box: dict = field(default_factory=dict)
    # for a run on a project: what the box says it changed (see box.checked_changes), or None if it could not be asked
    changes: dict | None = None


def nearly_the_same(a: str, b: str, threshold: float = 0.9) -> bool:
    """True if two replies are almost the same text, as when the model rewrites one program again."""
    if not a or not b:
        return False
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return matcher.real_quick_ratio() >= threshold and matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold


def check_tools(tools: dict[str, dict] | None, project: bool = False) -> None:
    for name, entry in (tools or {}).items():
        if (not isinstance(name, str) or not name.isidentifier() or name.startswith("_") or name in RESERVED_NAMES
                or (project and name in PROJECT_TOOLS)):
            raise ValueError(f"not a usable tool name: {name!r}")
        if not isinstance(entry, dict) or not callable(entry.get("tool")):
            raise ValueError(f"tool {name!r} needs a function under 'tool'")


def run(root_prompt: str, context: str | list[str], model, *, max_turns: int = 12, max_sub_calls: int = 80,
        max_seconds: float | None = None, stop_on_repeats: int = 0, box: Any = None,
        box_options: dict | None = None, on_event: Callable[[str, dict], None] | None = None,
        code_block_feedback: bool = False, orchestrator: tuple[int, int] | None = None,
        tools: dict[str, dict] | None = None, sub_call_tokens: int | None = None,
        answer_at_limit: bool = False, project: dict | None = None) -> Result:
    """Work on one question until the model submits an answer or a limit is reached.

    `model` has root(messages) and sub(prompt), each returning {"text": ...} plus optional numbers;
    if it also has final(messages), that is used for the request at a limit described below.
    A box is started for the question and removed afterwards, unless the caller passes its own.
    With `stop_on_repeats` = n, the run ends once n replies in a row nearly repeat the one before
    (the harness would let such a run go on to the turn limit). Ctrl-C ends the run and returns
    what there is, with stop = "interrupted". `max_seconds` is checked before each turn, and once
    it has passed no further sub-call is answered, so a run goes over it by one reply and the
    block it started at most.

    Five things are off unless asked for, so that a plain call builds exactly the messages of the
    harness's LooGLE runs. `code_block_feedback`: a reply that ran nothing is answered with the
    harness's "No REPL output: ..." message instead of silence. `orchestrator`: the paper's second
    set of instructions is added to the system prompt, with (characters per sub-call, sub-calls per
    batch) written into it; PAPER_SIZES gives the paper's own text. `tools`: extra functions the
    model's code may call, as {name: {"tool": function, "description": text}}. A tool runs here in
    the app, not in the box; what goes to it and comes back from it is plain data (JSON). A block
    that calls one on a line by itself gets a note with its output (TOOL_VALUE_DISCARDED).
    `sub_call_tokens`: the two sentences on the size of a sub-call name this many tokens instead of
    the harness's 100k (see sub_call_sentences). `answer_at_limit`: a run that is out of turns or
    out of time with no answer is asked once more, for its best answer from
    what it has found. A reply with a block is run, and counts if the block submits the answer; a
    reply without one is the answer as it stands. If that gives no answer and the model has
    finish(messages, begun), it is asked a second time with the reply begun for it (AT_LIMIT_BEGIN),
    and what it writes into that string is the answer. A request at a limit that is too long for
    the model's context is made again with the newest output cut (make_room). `stop` still names
    the limit, and `at_limit` marks the answer. With a time limit, the run goes over it by these
    one or two short replies as well.

    `project`: {"files": {path: text}, "test_command": [words] or None}. The box gets a copy of the
    files and the session the functions of PROJECT_TOOLS for them, which the system prompt lists.
    When the run ends, however it ends, the box is asked which files differ: `changes` in the
    result. They are a copy's changes. This function writes no file anywhere.
    """
    check_tools(tools, project is not None)
    result = Result()
    started = time.monotonic()
    sub = SubCalls(model, max_sub_calls, on_event, deadline=started + max_seconds if max_seconds else None)
    own_box = box is None
    if own_box:
        box = Box(sub, **(box_options or {}))
    else:
        box.on_llm = sub
    history = first_messages(root_prompt, context, max_turns, tools=tools, orchestrator=orchestrator,
                             sub_call_tokens=sub_call_tokens, project=project is not None)
    result.history = history

    def note(kind: str, data: dict) -> None:
        if on_event:
            on_event(kind, data)

    def call_tool(name: str, args: list, kwargs: dict) -> Any:
        note("tool", {"name": name})
        return tools[name]["tool"](*args, **kwargs)

    def run_blocks(blocks: list[str]) -> tuple[list[dict], str | None]:
        """Run a reply's blocks in the box: what each printed, and the answer if one of them submitted it."""
        outputs, final = [], None
        for code in blocks:
            try:
                r = box.execute(code)
            except BoxError as e:
                outputs.append({"stdout": "", "stderr": f"Worker error: {e}", "locals_keys": []})
                continue
            # a tool called on a line by itself: the model is told that what came back was not shown
            told = discarded_note(code, tools) if tools and not r.stderr else ""
            outputs.append({"stdout": r.stdout, "stderr": told or r.stderr, "locals_keys": r.locals_keys})
            result.blocks_run += 1
            if r.final_answer is not None and final is None:
                final = r.final_answer
        return outputs, final

    def asked_at_limit(ask: Callable[[], dict]) -> dict | None:
        """One request at a limit. If the server says it is too long, the newest output is cut and it is made again."""
        for attempt in range(FITTING_TRIES + 1):
            try:
                return ask()
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001
                if attempt < FITTING_TRIES and _is_too_large(e) and make_room(history, e):
                    note("cut", {"stop": result.stop})
                    continue
                result.error = f"the request for a best answer failed: {e}"
                return None
        return None

    def ask_at_limit() -> None:
        """The run has stopped at a limit with no answer: ask for the best one, at most twice."""
        history.append(at_limit_message(result.stop))
        note("limit", {"stop": result.stop})
        reply = asked_at_limit(lambda: (getattr(model, "final", None) or model.root)(history))
        if reply is None:
            return
        reply_text = reply.get("text") or ""
        result.calls.append({"root": True, "at_limit": True, **_stats(reply)})
        final = None
        if reply_text:
            note("reply", {"turn": result.turns + 1, "at_limit": True, "text": reply_text, **_stats(reply)})
            history.append({"role": "assistant", "content": reply_text})
            visible = strip_leaked_reasoning(reply_text)
            blocks = find_code_blocks(visible)
            outputs, final = run_blocks(blocks)
            shown = format_repl_outputs(outputs)
            history.extend(shown)
            if blocks:
                note("output", {"turn": result.turns + 1, "blocks": len(blocks), "told": False,
                                "text": shown[0]["content"] if shown else ""})
            elif "```repl" not in visible:
                final = visible.strip() or None      # no code at all: the reply is the answer, in plain words
        finish = getattr(model, "finish", None)
        if final is None and finish is not None:
            # no answer in that reply: once more, and this time the reply is begun for the model
            history.append({"role": "user", "content": AT_LIMIT_AGAIN})
            note("limit", {"stop": result.stop, "again": True})
            reply = asked_at_limit(lambda: finish(history, AT_LIMIT_BEGIN))
            if reply is None:
                return
            rest = reply.get("text") or ""
            result.calls.append({"root": True, "at_limit": True, "begun": True, **_stats(reply)})
            note("reply", {"turn": result.turns + 1, "at_limit": True, "text": AT_LIMIT_BEGIN + rest, **_stats(reply)})
            history.append({"role": "assistant", "content": AT_LIMIT_BEGIN + rest})
            final = begun_answer(rest)               # the string as it was written; nothing more is run
        if final is not None:
            result.answer, result.at_limit = final, True

    try:
        try:
            if own_box:
                box.start()
            result.box = dict(getattr(box, "info", {}) or {})
            box.load_context(context)
            if project is not None:
                loaded = box.load_files(project["files"], project.get("test_command"))
                result.box["project"] = loaded
            if tools:
                box.on_tool = call_tool
                box.set_tools(list(tools))
            elif getattr(box, "tools", None):
                box.on_tool = None              # a box the caller used before: this run was given no tools
                box.set_tools([])
        except BoxError as e:
            result.stop, result.error = "box stopped", str(e)
            return result

        previous, repeats = "", 0
        for turn in range(1, max_turns + 1):
            if max_seconds and time.monotonic() - started > max_seconds:
                result.stop = "time limit"
                break
            note("turn", {"turn": turn, "of": max_turns})
            try:
                reply = model.root(history)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001
                result.stop, result.error = "model error", str(e)
                return result
            reply_text = reply.get("text") or ""
            result.turns = turn
            result.calls.append({"root": True, **_stats(reply)})
            if not reply_text:
                result.stop, result.error = "model error", "the model returned an empty reply"
                return result
            note("reply", {"turn": turn, "text": reply_text, **_stats(reply)})

            visible = strip_leaked_reasoning(reply_text)
            blocks = find_code_blocks(visible)
            outputs, final = run_blocks(blocks)
            history.append({"role": "assistant", "content": reply_text})
            shown = format_repl_outputs(outputs)
            told = not blocks and code_block_feedback
            if told:
                shown = missing_code_block_message(visible)
            history.extend(shown)
            note("output", {"turn": turn, "blocks": len(blocks), "told": told,
                            "text": shown[0]["content"] if shown else ""})

            if final is not None:
                result.answer, result.stop = final, "answered"
                return result
            if getattr(box, "dead", False):
                result.stop, result.error = "box stopped", outputs[-1]["stderr"] if outputs else "the box stopped"
                return result
            if max_sub_calls and sub.used > max_sub_calls:
                result.stop = "sub-call limit"
                break
            repeats = repeats + 1 if nearly_the_same(previous, reply_text) else 0
            previous = reply_text
            if stop_on_repeats and repeats >= stop_on_repeats:
                result.stop = "repeating"
                break
            if turn == max_turns:
                result.stop = "turn limit"
                break
            history.append(turn_prompt(turn, max_turns))
        if answer_at_limit and result.stop in AT_LIMIT_WHY:
            ask_at_limit()
        return result
    except KeyboardInterrupt:
        result.stop = "interrupted"
        return result
    finally:
        result.sub_calls, result.sub_log = sub.used, sub.log
        result.calls.extend(sub.calls)
        if project is not None and "project" in result.box and not getattr(box, "dead", False):
            try:                             # whatever ended the run, what the copy looks like now is kept
                result.changes = box.changes()
            except (BoxError, KeyboardInterrupt):
                pass
        result.seconds = time.monotonic() - started
        if own_box:
            box.close()


# ---------------------------------------------------------------------- the local model

THINKING_OFF_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

# How past replies are written into the prompt. A trained adapter goes with the one it was trained with.
#   "template":   by the model's own chat template, on the server. It leaves the empty think block
#                 out of past replies, so each new prompt differs from the last one at the start of
#                 the newest reply, and that reply is read again.
#   "keep-think": by bonsai/prompt.py. Past replies stay exactly as they were generated, think block
#                 included, so a new prompt only adds text at the end and nothing is read twice.
HISTORY_LAYOUTS = ("template", "keep-think")


class LlamaModel:
    """Root turns and sub-calls on the llama.cpp server, with the settings the harness used.

    Root: up to 6,000 tokens at temperature 0.2. Sub-call: one user message, up to 4,096 tokens, the
    server's default sampling. Thinking off for both. With two slots on the server the root's
    conversation stays cached while sub-calls run in the other slot. The request at a limit (see
    run) is a root turn with a shorter reply, 1,024 tokens: a run that is out of time waits for it.
    The second such request is the same, with the first words of the reply given (finish).
    """

    def __init__(self, client, *, root_max_tokens: int = 6000, sub_max_tokens: int = 4096,
                 root_temperature: float = 0.2, on_text: Callable[[str], None] | None = None,
                 history: str = "template", final_max_tokens: int = 1024):
        if history not in HISTORY_LAYOUTS:
            raise ValueError(f"history must be one of {HISTORY_LAYOUTS}, not {history!r}")
        self.client = client
        self.root_max_tokens = root_max_tokens
        self.final_max_tokens = final_max_tokens
        self.sub_max_tokens = sub_max_tokens
        self.root_temperature = root_temperature
        self.on_text = on_text
        self.history = history
        try:
            props = client.props()
        except Exception:  # noqa: BLE001
            props = {}
        slots = int(props.get("total_slots") or 1)
        self.root_slot, self.sub_slot = 0, (1 if slots > 1 else 0)
        self.slot_tokens = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)

    def render(self, messages: list[dict]) -> str:
        if self.history == "keep-think":
            return chatml.conversation(messages)
        prompt = self.client.apply_template(messages, thinking=False)
        if not prompt.endswith(THINKING_OFF_TAIL):
            raise RuntimeError("the server's template did not end the prompt with thinking off: " + repr(prompt[-60:]))
        return prompt

    def root(self, messages: list[dict]) -> dict:
        return self._generate(self.render(messages), self.root_max_tokens,
                              {"temperature": self.root_temperature, "id_slot": self.root_slot}, self.on_text)

    def final(self, messages: list[dict]) -> dict:
        """The one request a run makes at a limit: a root turn, with less room for the reply."""
        return self._generate(self.render(messages), min(self.final_max_tokens, self.root_max_tokens),
                              {"temperature": self.root_temperature, "id_slot": self.root_slot}, self.on_text)

    def finish(self, messages: list[dict], begun: str) -> dict:
        """A reply that the caller has begun: the model writes the rest of it, and only that is
        returned. For the second request a run makes at a limit; as short as final()."""
        if self.on_text:
            self.on_text(begun)
        return self._generate(self.render(messages) + begun, min(self.final_max_tokens, self.root_max_tokens),
                              {"temperature": self.root_temperature, "id_slot": self.root_slot}, self.on_text)

    def sub_call_room(self) -> int | None:
        """Tokens of prompt one sub-call can take on this server: a slot, less the room kept for the
        reply. None if the server did not say how large its slots are."""
        return max(0, self.slot_tokens - self.sub_max_tokens) if self.slot_tokens else None

    def sub(self, prompt: str) -> dict:
        # far beyond anything that could fit: refuse without making the server chew through it
        if self.slot_tokens and len(prompt) > self.slot_tokens * 40:
            raise RuntimeError(f"the request exceeds the available context size ({self.slot_tokens} tokens)")
        return self._generate(self.render([{"role": "user", "content": prompt}]), self.sub_max_tokens,
                              {"id_slot": self.sub_slot}, None)

    def _generate(self, prompt: str, max_tokens: int, sampling: dict, on_text) -> dict:
        reply = self.client.generate(prompt, max_tokens, sampling, on_text=on_text)
        if reply.get("stop") == "interrupted":
            raise KeyboardInterrupt
        return reply
