"""The terminal front end: a prompt, streamed replies and a few slash commands."""

from __future__ import annotations

import os
import sys

try:  # line editing and history at the prompt, where available
    import readline  # noqa: F401
except ImportError:  # pragma: no cover
    pass

from . import __version__, config, readings
from .client import ServerError
from .energy import EnergyMeter
from .server import Server, ServerStartError, adapter_at_start, adapter_file, held_elsewhere, model_servers
from .session import MessageTooLong, Session
from .store import Store
from .throttle import for_server

HELP = """\
Type a message and press Enter. Ctrl-C stops a reply; Ctrl-D or /quit leaves.

  /new            start a new conversation (older ones stay in the store)
  /think <text>   answer this one message with thinking on (slower, more tokens)
  /long <text>    allow a long reply to this one message, such as a whole program; it is written in
                  short bursts with rests so the machine stays cool, about three times slower
  /adapter on     reload the model with the trained adapter (a few seconds); /adapter off undoes it
  /stats          numbers for this session
  /quiet          show or hide the line of numbers after each reply
  /help           this text
  /quit           leave

For a message with several lines, type \"\"\" on a line of its own, then the text, then \"\"\" again.\
"""


class Terminal:
    def __init__(self, out=sys.stdout):
        self.out = out
        self.color = hasattr(out, "isatty") and out.isatty()

    def dim(self, text: str) -> str:
        return f"\033[2m{text}\033[0m" if self.color else text

    def write(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()

    def line(self, text: str = "") -> None:
        self.write(text + "\n")


def read_message(term: Terminal) -> str | None:
    """One message from the keyboard, or None at end of input."""
    try:
        first = input("\n> ")
    except EOFError:
        return None
    if first.strip() != '"""':
        return first
    lines = []
    while True:
        try:
            more = input(". ")
        except EOFError:
            break
        if more.strip() == '"""':
            break
        lines.append(more)
    return "\n".join(lines)


def stats_line(stats: dict, result) -> str:
    parts = (["trained adapter"] if stats.get("adapter") else []) + [f"window {stats.get('window_tokens', 0):,} tok"]
    if stats.get("read_tokens") is not None:
        parts.append(f"read {stats['read_tokens']:,}")
    if stats.get("first_token_ms") is not None:
        parts.append(f"first token {stats['first_token_ms'] / 1000:.2f} s")
    tokens, ms = stats.get("reply_tokens"), stats.get("reply_ms")
    if tokens and ms:
        parts.append(f"{tokens:,} tok at {tokens / (ms / 1000):.0f}/s")
    elif tokens:
        parts.append(f"{tokens:,} tok")
    if stats.get("wall_ms") is not None:
        parts.append(f"{stats['wall_ms'] / 1000:.1f} s")
    if stats.get("energy_j") is not None:
        parts.append(f"{stats['energy_j']:.0f} J")
    if result.stop == "limit":
        parts.append("cut off at the reply limit")
    elif result.stop == "interrupted":
        parts.append("stopped")
    if result.trimmed:
        parts.append("window trimmed")
    return "[" + " · ".join(parts) + "]"


def session_stats(store: Store, session: Session, since_turn_id: int) -> str:
    s = store.turn_summary(since_turn_id)
    lines = [f"turns this session: {s['turns']}"]
    if s["turns"]:
        if s["first_token_ms_avg"] is not None:
            lines.append(f"first token: {s['first_token_ms_avg'] / 1000:.2f} s on average")
        if s["reply_ms"]:
            lines.append(f"generation: {s['reply_tokens']:,} tokens at {s['reply_tokens'] / (s['reply_ms'] / 1000):.0f}/s")
        lines.append(f"prompt size: {s['prompt_tokens_avg']:,.0f} tokens on average, {s['prompt_tokens_max']:,} at most; "
                     f"{s['read_tokens_avg']:,.0f} actually read per turn")
        if s["energy_j"] is not None:
            lines.append(f"energy: {s['energy_j']:,.0f} J in total, {s['energy_j'] / s['turns']:,.0f} J per turn"
                         + (f"; fans peaked at {s['fan_rpm_max']:,.0f} rpm" if s["fan_rpm_max"] is not None else ""))
        if s["trims"]:
            lines.append(f"window trims: {s['trims']}")
    lines.append(f"live window: {session.system_tokens + session.window_tokens():,} tokens")
    conversations = store.conversation_count()
    lines.append(f"store: {store.message_count():,} messages in {conversations:,} "
                 f"conversation{'' if conversations == 1 else 's'} ({config.db_path()})")
    return "\n".join(lines)


def run(new_conversation: bool = False, adapter: bool | None = None) -> int:
    term = Terminal()
    cfg = config.load()
    adapter, missing = adapter_at_start(cfg, adapter)      # None: as the config says, which is on
    if missing:
        term.line(missing)
    kept = readings.Readings(max_mb=float(cfg["chat"].get("readings_max_mb") or 0))
    cfg["server"]["slot_save_path"] = str(kept.ready())      # where the server may write what it has read (bonsai/readings.py)
    server = Server(cfg, adapter_on=adapter)
    meter = None
    store = None
    session = None
    throttle = None

    def held() -> bool:
        """True, and says why, if another model server has the model: there is room for one copy of it, so
        the chat's is not loaded, woken or switched next to it. The chat's own server is not counted; the
        window may have started it, and the two share it."""
        others = model_servers(besides=server.pid())
        if others:
            term.line(held_elsewhere(others))
        return bool(others)

    try:
        if held():
            return 1
        if not server.client.healthy():
            term.write(term.dim("loading the model"))
            try:
                server.ensure(on_wait=lambda: term.write(term.dim(".")))
            finally:
                term.line()
        else:
            server.ensure()
        store = Store(config.db_path())
        if cfg["chat"]["measure_energy"]:
            meter = EnergyMeter()
            if not meter.start():
                meter = None
        resume = None if new_conversation else store.conversation_to_resume(cfg["chat"]["resume_within_minutes"])
        session = Session(cfg, store, server.client, meter, conversation_id=resume)
        session.adapter = os.path.basename(adapter_file(cfg)) if adapter else None
        throttle = session.throttle = for_server(cfg, server, meter)
        throttle.start()
        # What the model has read is kept on disk here too if the setting says so; the question is the window's to ask.
        session.readings = kept
        session.made_under = lambda: readings.stamp(cfg, server.model_path(), server.adapter())
        session.warm_in_background()
        since = store.last_turn_id()
        show_stats = bool(cfg["chat"]["show_stats"])

        where = "continuing the last conversation" if session.resumed else "new conversation"
        term.line(f"bonsai {__version__} · {where}{' · trained adapter on' if adapter else ''} · /help for commands")

        while True:
            try:
                text = read_message(term)
            except KeyboardInterrupt:
                term.line()
                term.line(term.dim("(Ctrl-D or /quit to leave)"))
                continue
            if text is None:
                term.line()
                break
            text = text.strip("\n")
            if not text.strip():
                continue
            think = long = False
            if text.startswith("/"):
                command, _, rest = text.partition(" ")
                if command in ("/quit", "/exit"):
                    break
                if command == "/help":
                    term.line(HELP)
                    continue
                if command == "/new":
                    session.new_conversation()
                    if not model_servers(besides=server.pid()):     # reading it ahead would wake a chat model let go while idle
                        session.warm_in_background()
                    term.line(term.dim("new conversation"))
                    continue
                if command == "/stats":
                    term.line(session_stats(store, session, since))
                    continue
                if command == "/quiet":
                    show_stats = not show_stats
                    term.line(term.dim("numbers " + ("shown" if show_stats else "hidden")))
                    continue
                if command == "/adapter":
                    want = rest.strip().lower()
                    if want not in ("on", "off"):
                        term.line(f"the trained adapter is {'on' if server.adapter_on else 'off'}; "
                                  "/adapter on or /adapter off switches it")
                        continue
                    if want == "on" and not adapter_file(cfg):
                        term.line(f"no adapter file at {cfg['model'].get('adapter') or '(not set in the config)'}")
                        continue
                    if held():                                   # the switch starts the chat's server again
                        continue
                    session.wait()
                    term.write(term.dim("reloading the model " + ("with" if want == "on" else "without")
                                        + " the trained adapter"))
                    try:
                        server.set_adapter(want == "on", on_wait=lambda: term.write(term.dim(".")))
                    except ServerStartError as e:
                        term.line()
                        term.line(str(e))
                        continue
                    term.line()
                    session.adapter = os.path.basename(adapter_file(cfg)) if want == "on" else None
                    session.lost()                               # the server was started again
                    session.warm_in_background()
                    continue
                if command == "/think":
                    if not rest.strip():
                        term.line("usage: /think <message>")
                        continue
                    text, think = rest.strip(), True
                elif command == "/long":
                    if not rest.strip():
                        term.line("usage: /long <message>")
                        continue
                    text, long = rest.strip(), True
                else:
                    term.line(f"unknown command {command}; /help lists them")
                    continue

            if held():                                           # a reply starts a chat server that is down, or wakes one
                continue
            term.line()
            state = {"reasoning": False}

            def on_reasoning(piece: str) -> None:
                state["reasoning"] = True
                term.write(term.dim(piece))

            def on_text(piece: str) -> None:
                if state["reasoning"]:
                    term.write("\n\n")
                    state["reasoning"] = False
                term.write(piece)

            try:
                gone = "down" if not server.client.healthy() else "asleep" if server.client.sleeping() else None
                if gone == "down":
                    term.line(term.dim("(the model server is not answering; restarting it)"))
                    server.ensure()
                elif gone == "asleep":
                    term.line(term.dim("(the model was unloaded while idle; reloading it with what it had read of the conversation)"
                                       if session.kept() else
                                       "(the model was unloaded while idle; reloading and re-reading the conversation)"))
                if gone:
                    session.lost()
                    session.restore()
                result = session.send(text, think=think, on_text=on_text, on_reasoning=on_reasoning, long=long,
                                      on_notice=lambda note: term.write(term.dim(f"\n({note})\n")))
            except MessageTooLong as e:
                term.line(str(e))
                continue
            except ServerError as e:
                term.line()
                term.line(f"model server problem: {e}")
                continue
            term.line()
            if think and not result.text.strip():
                term.line(term.dim("(thinking used the whole reply budget before an answer; try again without /think)"))
            if show_stats:
                term.line(term.dim(stats_line(result.stats, result)))
        return 0
    except ServerStartError as e:
        term.line(str(e))
        return 1
    finally:
        if session:
            session.wait()
            try:
                session.keep()               # for the next start, if readings are kept
            except Exception:  # noqa: BLE001 - leaving must not fail over it
                pass
        if throttle:
            throttle.close()
        if meter:
            meter.stop()
        if store:
            store.close()
        server.stop()
