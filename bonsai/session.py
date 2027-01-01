"""One conversation with the model: builds the prompt, runs a turn, logs it, trims the window.

No terminal code here, so a later endpoint or a test can drive a Session directly.
"""

from __future__ import annotations

import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime

from . import prompt, readings
from .client import Client, ServerError
from .energy import EnergyMeter
from .store import Message, Store


class MessageTooLong(ValueError):
    pass


@dataclass
class TurnResult:
    text: str                 # the answer exactly as stored
    reasoning: str            # thinking text when thinking was on; shown but never stored
    stop: str                 # eos, limit, interrupted
    cut_off: bool
    trimmed: bool
    turn_id: int
    stats: dict = field(default_factory=dict)


class Session:
    def __init__(self, cfg: dict, store: Store, client: Client, meter: EnergyMeter | None = None,
                 conversation_id: int | None = None):
        self.cfg = cfg
        self.store = store
        self.client = client
        self.meter = meter
        self.keep_think_block = bool(cfg["chat"]["keep_think_block"])
        self.system = prompt.system_piece()
        self.system_tokens = client.count(self.system)
        self.generation_tokens = {think: client.count(prompt.generation_prompt(think)) for think in (False, True)}
        self.adapter: str | None = None      # file name of the trained adapter in use, logged with each reply
        self.model: str | None = None        # file name of the model in use if it is not the config's first, logged likewise
        self.throttle = None                 # set by the front end: keeps the machine cool while a reply is written
        self.resumed = conversation_id is not None
        self.conversation_id = conversation_id if conversation_id is not None else store.new_conversation()
        self._background: threading.Thread | None = None
        # What the model has read, kept on disk (bonsai/readings.py). The front end sets both: where
        # the readings are, and what says under which model and settings one is made.
        self.readings: readings.Readings | None = None
        self.made_under = None
        self.keep_after = 120.0              # seconds of quiet after a reply before its reading is written
        self.last_restore: dict | None = None   # what the last reading taken back was, for whoever measures it
        self.last_keep: dict | None = None      # ...and the last one written
        self._held: tuple[int, str] | None = None   # the conversation and the text the server's slot holds, as far as is known
        self._held_replied = False           # that text ends where a reply ended (and not where a prompt was read ahead)
        self._held_kept = False              # a reading of exactly that is on disk
        self._server = threading.RLock()     # one thing at a time changes what the slot holds
        self._timer: threading.Timer | None = None
        self._recount_window()

    # ------------------------------------------------------------------ prompt pieces

    def _piece(self, m: Message) -> str:
        if m.role == "user":
            return prompt.user_piece(m.content, m.created_at)
        return prompt.assistant_piece(m.content, self.keep_think_block)

    def _recount_window(self) -> None:
        """Make stored sizes match how messages are written today (the format is configurable)."""
        for m in self.store.window(self.conversation_id):
            tokens = self.client.count(self._piece(m))
            if tokens != m.tokens:
                self.store.set_tokens(m.id, tokens)

    def window_tokens(self) -> int:
        return sum(m.tokens for m in self.store.window(self.conversation_id))

    def prefix(self) -> str:
        """Everything the next prompt will start with: system prompt plus the live window."""
        return self.system + "".join(self._piece(m) for m in self.store.window(self.conversation_id))

    # ------------------------------------------------------------------ background re-read

    def warm_in_background(self, turn_id: int | None = None) -> None:
        """Get the server ready for the next turn, so that it only reads what is new: a kept reading of
        this conversation is taken back if there is one, and otherwise the current prefix is read."""
        self.wait()
        self._quiet()
        text = self.prefix()
        conversation = self.conversation_id

        def work() -> None:
            with self._server:
                # after a trim (turn_id) the slot holds this conversation already, and no reading fits the shorter prompt
                if turn_id is None and self.restore() is not None:
                    return
                try:
                    stats = self.client.warm(text)
                except Exception:  # noqa: BLE001 - a failed warm-up only costs time on the next turn
                    self._held = None
                    return
                self._held, self._held_replied, self._held_kept = (conversation, text), False, False
            if turn_id is not None:
                self.store.log_rewarm(turn_id, stats.get("read_tokens"), stats.get("read_ms"))

        self._background = threading.Thread(target=work, daemon=True)
        self._background.start()

    def wait(self) -> None:
        if self._background and self._background.is_alive():
            self._background.join()
        self._background = None

    def new_conversation(self) -> None:
        self.wait()
        self.keep(leaving=True)      # the one that is left may be come back to
        self.conversation_id = self.store.new_conversation()
        self.resumed = False

    def open(self, conversation_id: int) -> None:
        """Go on with a stored conversation. What is still in its window is what the next prompt starts with."""
        self.wait()
        self.keep(leaving=True)
        self.conversation_id = conversation_id
        self.resumed = True
        try:
            self._recount_window()
        except ServerError:
            pass                    # the model is unloaded just now: the sizes stay as they were stored

    # ------------------------------------------------------------------ what the model has read, kept on disk
    #
    # See bonsai/readings.py. Three rules keep it safe and worth its disk. A reading is written only of
    # a slot that the next prompt starts with, word for word: the server cannot step back inside one,
    # so anything else would be read again anyway. It is written when the conversation has been quiet
    # for a while or is about to lose the model, not after every reply: a file was 256 MB for 2,660
    # tokens on 2026-12-13. And it is used only if it was made under the same model and its text is the
    # start of the next prompt; the server compares the tokens once more itself and reads again what
    # does not fit.

    def keeping(self) -> bool:
        return self.readings is not None and self.made_under is not None and readings.keeping(self.cfg)

    def lost(self) -> None:
        """The server no longer holds anything: it was started again, or it let the model go while idle."""
        self._quiet()
        with self._server:
            self._held = None

    def kept(self) -> bool:
        """True if there is a reading on disk that the next prompt of this conversation can start from."""
        if not self.keeping():
            return False
        try:
            return self.readings.find(self.conversation_id, self.prefix(), self.made_under()) is not None
        except OSError:
            return False

    def keep(self, leaving: bool = False) -> dict | None:
        """Write what the slot holds to disk, if readings are kept and this one is worth keeping.
        Returns its note, or None. Nothing is said if it fails: the conversation is then read again.

        `leaving` says the conversation is being left for another one. Then only a slot that a reply
        ended is written, not one that was merely read ahead: a conversation that was opened and looked
        at would otherwise cost a file of a few hundred MB each time."""
        self._quiet()
        if not self.keeping():
            return None
        with self._server:
            if self._held is None or self._held_kept or (leaving and not self._held_replied):
                return None
            conversation, text = self._held
            if conversation != self.conversation_id or len(text) <= len(self.system) or not self.prefix().startswith(text):
                return None
            if self.client.sleeping():           # the model is gone already, and asking would only load it again
                self._held = None
                return None
            name = self.readings.begin(conversation)
            if name is None:
                return None
            try:
                wrote = self.client.save_slot(name)
                # The slot is shared with whatever else talks to this server (the terminal's chat beside the
                # window's), so what was written is checked against what was expected, by its size in tokens.
                expected, tokens = self.client.count(text), wrote.get("tokens") or 0
                if abs(tokens - expected) > max(16, expected // 50):
                    raise ServerError(f"the slot held {tokens:,} tokens where {expected:,} were expected")
                note = self.readings.written(conversation, text, self.made_under(), tokens, wrote.get("ms"))
            except (ServerError, OSError):
                self.readings.abandon(conversation)      # an older reading of it, if there is one, stays
                self._held = None
                return None
            self._held_kept = True
            self.last_keep = note
            return note

    def restore(self) -> dict | None:
        """Take this conversation's reading back from disk, if there is one the next prompt can start
        from and the slot does not hold as much already. Returns what was taken back, or None."""
        if not self.keeping():
            return None
        with self._server:
            try:
                text = self.prefix()
                note = self.readings.find(self.conversation_id, text, self.made_under())
            except OSError:
                return None
            if note is None:
                return None
            if (self._held is not None and self._held[0] == self.conversation_id and text.startswith(self._held[1])
                    and len(self._held[1]) >= note["chars"]):
                return None
            try:
                back = self.client.restore_slot(self.readings.name(self.conversation_id))
            except ServerError:
                self.readings.forget(self.conversation_id)      # not one this server can use: it is read again, and written anew
                self._held = None
                return None
            self.readings.used_now(self.conversation_id)
            self._held, self._held_replied, self._held_kept = (self.conversation_id, text[:note["chars"]]), True, True
            self.last_restore = {**back, "chars": note["chars"]}
            return self.last_restore

    def lost_readings(self) -> None:
        """The readings on disk were removed: none of what the slot holds is kept any more."""
        self._held_kept = False

    def _quiet(self) -> None:
        """Something is happening: a reading that waited for quiet is not written now."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def keep_when_quiet(self) -> None:
        """Write the reading once nothing has been asked for `keep_after` seconds, and in any case before
        the server lets the model go by itself (sleep_idle_seconds), since nothing tells bonsai of that."""
        self._quiet()
        if not self.keeping():
            return
        delay = self.keep_after
        idle = self.cfg["server"].get("sleep_idle_seconds", -1)
        if idle and idle > 0:
            delay = min(delay, max(0.0, idle - 30.0))

        def work() -> None:
            if self._server.acquire(blocking=False):            # a reply is being written: its own end sets this again
                try:
                    self.keep()
                finally:
                    self._server.release()

        self._timer = threading.Timer(delay, work)
        self._timer.daemon = True
        self._timer.start()

    # ------------------------------------------------------------------ a turn

    def send(self, text: str, think: bool = False, on_text=None, on_reasoning=None, long: bool = False,
             on_notice=None) -> TurnResult:
        """One turn. `long` allows a reply of up to `long_max` tokens (a whole program, say), written in
        short bursts with rests so the machine stays cool. Any reply is held while the machine is too hot."""
        self._quiet()
        self.wait()                      # a background re-read holds the server; it ends before a turn takes it
        try:
            with self._server:
                return self._send(text, think, on_text, on_reasoning, long, on_notice)
        finally:
            self.keep_when_quiet()      # also after a message that was refused: a reading that waited still waits

    def _send(self, text: str, think: bool, on_text, on_reasoning, long: bool, on_notice) -> TurnResult:
        budget = self.cfg["budget"]
        max_tokens = budget["think_max"] if think else budget["long_max"] if long else budget["reply_max"]
        now = datetime.now().replace(microsecond=0)
        user_piece = prompt.user_piece(text, now)
        user_tokens = self.client.count(user_piece)
        room = (self.cfg["server"]["context"] - max_tokens - self.system_tokens
                - self.generation_tokens[think] - 32)
        if user_tokens > room:
            raise MessageTooLong(f"that message is {user_tokens:,} tokens; the most that fits is {room:,}")

        self.wait()  # a background re-read must finish before the prompt changes again
        conversation = self.conversation_id
        user_id = self.store.add_message(conversation, "user", text, now, user_tokens)

        # If the window plus this message would overflow the server's context, drop old exchanges
        # now. This costs a full re-read on this turn; the normal trim below is meant to prevent it.
        trimmed = False
        window = self.store.window(conversation)
        if sum(m.tokens for m in window) > room:
            keep_from = prompt.choose_window_start(
                [(m.id, m.role, m.tokens) for m in window], room, min(budget["window_low"], room))
            if keep_from is not None:
                self.store.set_window_start(conversation, keep_from)
                trimmed = True
                window = self.store.window(conversation)

        full_prompt = self.system + "".join(self._piece(m) for m in window) + prompt.generation_prompt(think)
        splitter = prompt.ThinkSplitter(on_reasoning, on_text) if think else None
        started = EnergyMeter.mark()
        # a long reply is paced; a normal one runs freely unless the machine passes the temperature limit
        paced = (self.throttle.working(rest_ratio=None if long else 0, say=on_notice) if self.throttle
                 else nullcontext())
        with paced:
            result = self.client.generate(
                full_prompt, max_tokens,
                self.cfg["sampling_think" if think else "sampling_long" if long else "sampling"],
                on_text=splitter.feed if splitter else on_text)
        if splitter:
            splitter.close()
        ended = EnergyMeter.mark()

        raw = result["text"]
        # What the slot holds now. After a stop the server may have written more than arrived here, so it is not known.
        self._held = None if result["stop"] == "interrupted" else (conversation, full_prompt + raw)
        self._held_replied, self._held_kept = True, False
        reasoning, answer = prompt.split_thinking(raw) if think else ("", raw)
        cut_off = result["stop"] in ("limit", "interrupted")

        assistant_id = None
        if answer.strip():
            # stored unstripped: the prompt must repeat the reply exactly as it was generated
            assistant_tokens = self.client.count(prompt.assistant_piece(answer, self.keep_think_block))
            assistant_id = self.store.add_message(
                conversation, "assistant", answer, datetime.now().replace(microsecond=0), assistant_tokens, cut_off)

        # Normal trim: once the window passes the high mark, drop the oldest exchanges down to the
        # low mark in one step and re-read the shorter prompt in the background.
        needs_rewarm = False
        window = self.store.window(conversation)
        keep_from = prompt.choose_window_start(
            [(m.id, m.role, m.tokens) for m in window], budget["window_high"], budget["window_low"])
        if keep_from is not None:
            self.store.set_window_start(conversation, keep_from)
            trimmed = True
            needs_rewarm = True

        power = self.meter.window(started, ended) if self.meter else None
        reply_tokens = result["reply_tokens"]
        if reply_tokens is None and raw:
            reply_tokens = self.client.count(raw)
        turn_id = self.store.log_turn(
            conversation_id=conversation, user_message_id=user_id, assistant_message_id=assistant_id,
            created_at=now, think=int(think), prompt_tokens=result["prompt_tokens"],
            read_tokens=result["read_tokens"], reused_tokens=result["reused_tokens"],
            read_ms=result["read_ms"], first_token_ms=result["first_token_ms"],
            reply_tokens=reply_tokens, reply_ms=result["reply_ms"], wall_ms=result["wall_ms"],
            stop=result["stop"], energy_j=(power or {}).get("energy_j"),
            system_watts=(power or {}).get("system_watts"), fan_rpm_max=(power or {}).get("fan_rpm_max"),
            cpu_temp_max=(power or {}).get("cpu_temp_max"), trimmed=int(trimmed), adapter=self.adapter,
            model=self.model)
        if needs_rewarm:
            self.warm_in_background(turn_id)

        stats = dict(result)
        stats.pop("text", None)
        stats.update(power or {})
        stats["reply_tokens"] = reply_tokens
        stats["window_tokens"] = self.system_tokens + self.window_tokens()
        stats["adapter"] = self.adapter
        stats["model"] = self.model
        return TurnResult(text=answer, reasoning=reasoning, stop=result["stop"], cut_off=cut_off,
                          trimmed=trimmed, turn_id=turn_id, stats=stats)
