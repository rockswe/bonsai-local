"""Prompt text for Qwen3.5 (ChatML), written by hand so the prompt only ever grows at the end.

Why not let the server apply the model's chat template: the template rewrites the previous reply
when it becomes history (it drops the empty think block), and this model cannot rewind to an
arbitrary point, so every turn would re-read the whole previous reply. See docs/harness.md.
"""

from __future__ import annotations

from datetime import datetime

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_OFF = "<think>\n\n</think>\n\n"  # what the template emits when thinking is disabled
THINK_ON = "<think>\n"
THINK_CLOSE = "</think>"

SYSTEM_PROMPT = (
    "You are a helpful assistant running locally on the user's own computer. "
    "Answer directly and concisely; use short paragraphs or lists when they help. "
    "Each user message begins with the day, date and time it was sent, in parentheses. "
    "Do not repeat that timestamp in your answers."
)


def stamp(when: datetime) -> str:
    # the weekday is spelled out because the model gets it wrong when left to work it out
    return when.strftime("(%a %Y-%m-%d %H:%M)")


def system_piece(text: str = SYSTEM_PROMPT) -> str:
    return f"{IM_START}system\n{text}{IM_END}\n"


def user_piece(text: str, when: datetime) -> str:
    return f"{IM_START}user\n{stamp(when)} {text}{IM_END}\n"


def assistant_piece(text: str, keep_think_block: bool = True) -> str:
    """A past reply. `text` must be exactly what the model generated, unstripped."""
    block = THINK_OFF if keep_think_block else ""
    return f"{IM_START}assistant\n{block}{text}{IM_END}\n"


def generation_prompt(think: bool = False) -> str:
    return f"{IM_START}assistant\n" + (THINK_ON if think else THINK_OFF)


def plain_user_piece(text: str) -> str:
    """A user message with nothing added (the chat's `user_piece` adds the time)."""
    return f"{IM_START}user\n{text}{IM_END}\n"


def conversation(messages: list[dict]) -> str:
    """A list of {"role", "content"} messages as prompt text, ready for the next reply, thinking off.

    This is the model's own template with one difference: every past reply keeps the empty think
    block in front of it, where the template keeps it only on replies after the last user message.
    So each new prompt is the previous prompt, the reply as it was generated, and the new messages:
    nothing earlier changes. System and user texts lose surrounding white space, as in the template.
    A past reply is not trimmed, because it has to match what the model server already holds.
    """
    parts = []
    for i, m in enumerate(messages):
        role, text = m["role"], m["content"]
        if not isinstance(text, str):
            raise ValueError(f"message {i} is not plain text")
        if role == "system":
            if i:
                raise ValueError("a system message must come first")
            parts.append(system_piece(text.strip()))
        elif role == "user":
            parts.append(plain_user_piece(text.strip()))
        elif role == "assistant":
            parts.append(assistant_piece(text, keep_think_block=True))
        else:
            raise ValueError(f"message {i} has a role this layout does not know: {role!r}")
    return "".join(parts) + generation_prompt(think=False)


def split_thinking(raw: str) -> tuple[str, str]:
    """Split a thinking-mode completion into (reasoning, answer).

    The answer keeps its exact text after the blank line that follows the closing tag, because
    that is how it will be written back into the prompt.
    """
    if THINK_CLOSE not in raw:
        return raw, ""
    reasoning, _, rest = raw.partition(THINK_CLOSE)
    return reasoning.strip("\n"), rest.lstrip("\n")


def choose_window_start(messages: list[tuple[int, str, int]], high: int, low: int) -> int | None:
    """Decide where a too-long window should start.

    `messages` is the live window in order as (id, role, tokens). Returns the id of the first
    message to keep, or None when no trim is needed. Whole exchanges are dropped from the front
    (a user message together with the reply after it) and the newest exchange always stays.
    """
    total = sum(t for _, _, t in messages)
    if total <= high:
        return None
    # indices where an exchange starts
    starts = [i for i, (_, role, _) in enumerate(messages) if role == "user"]
    if len(starts) <= 1:
        return None
    for start in starts[1:]:
        remaining = sum(t for _, _, t in messages[start:])
        if remaining <= low:
            return messages[start][0]
    return messages[starts[-1]][0]


class ThinkSplitter:
    """Routes a streamed thinking-mode completion to two callbacks.

    Text before the closing think tag goes to `on_reasoning`, text after it to `on_answer`. The
    tag can arrive split across chunks, so a short tail is held back until it is unambiguous.
    """

    def __init__(self, on_reasoning=None, on_answer=None):
        self.on_reasoning = on_reasoning
        self.on_answer = on_answer
        self.buffer = ""
        self.in_answer = False
        self.answer_started = False

    def feed(self, chunk: str) -> None:
        if self.in_answer:
            self._emit_answer(chunk)
            return
        self.buffer += chunk
        if THINK_CLOSE in self.buffer:
            before, _, after = self.buffer.partition(THINK_CLOSE)
            if before and self.on_reasoning:
                self.on_reasoning(before)
            self.buffer = ""
            self.in_answer = True
            self._emit_answer(after)
            return
        keep = len(THINK_CLOSE) - 1
        if len(self.buffer) > keep:
            out, self.buffer = self.buffer[:-keep], self.buffer[-keep:]
            if self.on_reasoning:
                self.on_reasoning(out)

    def _emit_answer(self, chunk: str) -> None:
        if not self.answer_started:
            chunk = chunk.lstrip("\n")
            if not chunk:
                return
            self.answer_started = True
        if chunk and self.on_answer:
            self.on_answer(chunk)

    def close(self) -> None:
        if not self.in_answer and self.buffer and self.on_reasoning:
            self.on_reasoning(self.buffer)
        self.buffer = ""
