"""Settings: built-in defaults, the user's config file, and where things live on disk."""

from __future__ import annotations

import copy
import json
import os
import re
import tomllib
from pathlib import Path

DEFAULT_CONFIG_TEXT = '''\
# bonsai settings. Delete a line to fall back to the built-in default.

[model]
path = "~/.cache/pocket-rlm/models/qwen3.5-9b-q4_k_m/Qwen_Qwen3.5-9B-Q4_K_M.gguf"
# the trained adapter: the chat's switch and `bonsai ask` use it if the file exists
adapter = "~/.cache/pocket-rlm/adapters/sft-loogle-a-epoch-3-lora-f16.gguf"
# a second model file, used if the file exists: the same model with its refusals taken out ("abliterated").
# The window has a switch for it, and a question or a change can be run with it too (--abliterated). Every
# number in docs/results.md was measured with the model above, and the adapter was trained for that one.
abliterated = "~/.cache/pocket-rlm/models/qwen3.5-9b-heretic-q4_k_m/Qwen3.5-9B-Heretic-Q4_K_M.gguf"
# a small embedding model, used if the file exists: with it `bonsai ask --search` finds passages by
# meaning as well as by their words
embedding = "~/.cache/pocket-rlm/models/qwen3-embedding-0.6b-q8_0/Qwen3-Embedding-0.6B-Q8_0.gguf"

[server]
host = "127.0.0.1"
port = 8719
context = 8192            # tokens the server keeps room for
drafting = "draft-mtp"    # multi-token drafting; "none" turns it off
sleep_idle_seconds = 900  # unload the model after this long without a request (-1 = never)
checkpoints = 8           # saved rewind points, about 50 MB each
cache_ram_mb = 1024       # host memory for parked prompts
extra_args = []           # anything else to pass to llama-server

[budget]
window_high = 3000        # trim the live window when it passes this many tokens
window_low = 1500         # ...down to this many
reply_max = 600           # tokens per reply
think_max = 2500          # tokens per reply when thinking is on (reasoning included)
long_max = 4000           # tokens for a reply asked for as a long one (a whole program, say)

[cooling]                 # keeping the machine cool; needs `macmon` for the temperature limit
max_temp = 75             # the model is held still while the CPU or GPU is hotter than this, in Celsius (0 = no limit)
max_fan_rpm = 3000        # ...or while the fans spin faster than this (0 = no limit)
max_hold_seconds = 180    # the longest one such hold lasts before the model gets a short turn again
burst_seconds = 1.0       # long replies and `bonsai ask` work in bursts this long...
rest = 2.0                # ...and rest this many seconds for each second worked (0 = no rests)

[sampling]                # the model card's settings for thinking off
temperature = 0.7
top_p = 0.8
top_k = 20
presence_penalty = 1.5

[sampling_think]          # ...and for thinking on
temperature = 1.0
top_p = 0.95
top_k = 20
presence_penalty = 1.5

[sampling_long]           # long replies are mostly programs: the model card's settings for precise coding.
temperature = 0.6         # The penalty that keeps chat from repeating itself is off here, because code
top_p = 0.95              # has to repeat the same names and symbols over and over.
top_k = 20
presence_penalty = 0.0

[web]
port = 8720                  # the browser page is served on http://127.0.0.1:<port>/
open_browser = true          # open the page when bonsai starts

[chat]
resume_within_minutes = 60   # reopen the last conversation if it is this recent
show_stats = true            # one dim line of numbers after each reply
measure_energy = true        # needs `macmon` on PATH
keep_think_block = true      # write past replies exactly as generated (see docs/harness.md)
adapter = true               # start the chat with the trained adapter when its file is there.
                             # The window's switch and /adapter change it for a session;
                             # `bonsai --plain` starts without it
keep_reading = "ask"         # keep what the model has read of a conversation on disk, so that it is not read again
                             # after the model was unloaded: "on", "off", or "ask" (not kept, and the window asks
                             # once, the first time a reply had to wait for the reading). See bonsai/readings.py
readings_max_mb = 2048       # the most those files may take; past it, the ones used longest ago are removed. One was
                             # 256 MB for 2,660 tokens and 369 MB for 2,866 on 2026-12-13, so this is five to eight

[ask]                        # `bonsai ask`: the model writes code that runs in the box
port = 8721                  # its own model server, with one slot for the conversation and one for sub-calls
context = 49152              # tokens across the two slots
max_turns = 12
max_minutes = 20
code_block_feedback = true   # after a reply that ran no code, tell the model so (the paper's later setting)
answer_at_limit = true       # out of turns or out of time with no answer: ask once more, for the best answer so far
sub_call_size = "auto"       # what the prompt says one sub-call can take: "real" is a slot of this server less
                             # the room for the reply; "paper" is the paper's text (about 100k tokens); "auto"
                             # is the real size for the plain model and, for an adapter, what it was trained with
history = "auto"             # how past replies are written into the prompt: "auto" follows the note file
                             # beside the adapter; "template" is the model's own way; "keep-think" writes
                             # them exactly as generated, so nothing is read twice (see docs/harness.md)
orchestrator = false         # add the paper's second set of instructions (same as --orchestrate) ...
orchestrator_sub_chars = 40000   # ... with these sizes in it: characters of text per sub-call (about 10,000 tokens)
orchestrator_batch = 8           # ... and sub-calls per batch (here they run one after another)
search = false               # give the model's code a search() over the text (same as --search). No adapter was
                             # trained with it, and the loop without it is the one every earlier number is from
search_port = 8722           # the embedding model's own server, while a run searches

[code]                       # `bonsai code`: the model changes a copy of a project in the box and runs its tests there
max_turns = 20
max_minutes = 30
test_command = ""            # how the tests are run in the box, for instance "python3 -m unittest discover";
                             # empty: pytest, which runs unittest-style tests as well

[app]                        # the app's window (the page bin/bonsai opens)
uses = []                    # what the window offers: "chat", "ask" (the assistant), "code". Empty: not chosen
                             # yet, so the window asks once and offers all three meanwhile
theme = "system"             # "system" follows the Mac; or "light", "dark"
ask_adapter = true           # start a question with the trained adapter. (On your own files the plain model has been right more often
                             # so far, see docs/results.md; a question can be started with the plain model)
ask_search = true            # give a question asked in the window a search() over what it reads, as --search gives
                             # `bonsai ask` (which stays without it unless asked): 12 of 14 questions about an
                             # invented library were right with it on 2026-11-30, 6 without
margin_line = true           # the line beside the transcript that marks which messages the model still sees
'''


def app_dir() -> Path:
    """Where the database, config and server log live. BONSAI_HOME relocates it (used by tests)."""
    override = os.environ.get("BONSAI_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / "Library" / "Application Support" / "pocket-rlm"


def config_path() -> Path:
    return app_dir() / "config.toml"


def db_path() -> Path:
    return app_dir() / "pocket.db"


def server_log_path(name: str = "server") -> Path:
    return app_dir() / f"{name}.log"


def server_pid_path(name: str = "server") -> Path:
    return app_dir() / f"{name}.pid"


def _merge(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def defaults() -> dict:
    return tomllib.loads(DEFAULT_CONFIG_TEXT)


# ---------------------------------------------------------------------- changing one setting in the file
#
# The app's window changes settings one at a time. The file is the owner's, with the owner's own
# comments and order, so a change rewrites the one line it is about and leaves the rest as it was.

class NotChanged(ValueError):
    """A setting that was not changed, and why."""


def _whole(lowest: int, highest: int):
    return ("whole number", lowest, highest)


def _number(lowest: float, highest: float):
    return ("number", lowest, highest)


def changeable(cfg: dict) -> dict:
    """The settings the window may change, as {(section, key): (kind, lowest, highest)}.

    The model server's own settings are not among them except how long it stays loaded when idle:
    the rest decides what was measured, and belongs in the file."""
    room = int(cfg["server"]["context"])
    return {
        ("budget", "window_high"): _whole(int(cfg["budget"]["window_low"]) + 100, room - 600),
        ("budget", "window_low"): _whole(200, int(cfg["budget"]["window_high"]) - 100),
        ("budget", "reply_max"): _whole(50, room - 1000),
        ("budget", "think_max"): _whole(200, room - 1000),
        ("budget", "long_max"): _whole(200, room - 1000),
        ("cooling", "max_temp"): _number(0, 110),
        ("cooling", "max_fan_rpm"): _number(0, 10000),
        ("cooling", "max_hold_seconds"): _number(0, 3600),
        ("cooling", "burst_seconds"): _number(0.2, 30),
        ("cooling", "rest"): _number(0, 10),
        ("server", "sleep_idle_seconds"): _whole(-1, 24 * 3600),
        ("ask", "max_turns"): _whole(1, 60),
        ("ask", "max_minutes"): _number(1, 600),
        ("code", "max_turns"): _whole(1, 60),
        ("code", "max_minutes"): _number(1, 600),
        ("code", "test_command"): ("text", 0, 300),
        ("chat", "show_stats"): ("switch", 0, 1),
        ("chat", "keep_reading"): ("one of", ("ask", "on", "off"), None),
        ("app", "theme"): ("one of", ("system", "light", "dark"), None),
        ("app", "uses"): ("some of", ("chat", "ask", "code"), None),
        ("app", "ask_adapter"): ("switch", 0, 1),
        ("app", "ask_search"): ("switch", 0, 1),
        ("app", "margin_line"): ("switch", 0, 1),
    }


def checked(cfg: dict, section: str, key: str, value):
    """The value as it will be written, or NotChanged with the reason it cannot be."""
    rule = changeable(cfg).get((section, key))
    if rule is None:
        raise NotChanged(f"the window does not change {section}.{key}; it is set in {config_path()}")
    kind, a, b = rule
    if kind == "switch":
        if not isinstance(value, bool):
            raise NotChanged("this is either on or off")
        return value
    if kind in ("whole number", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
            raise NotChanged("this takes a number")
        if kind == "whole number":
            if int(value) != value:
                raise NotChanged("this takes a whole number")
            value = int(value)
        elif isinstance(cfg[section].get(key), int) and int(value) == value:
            value = int(value)                       # 75 stays 75 and does not become 75.0
        else:
            value = float(value)
        if not a <= value <= b:
            raise NotChanged(f"this takes a number from {a:g} to {b:g}")
        return value
    if kind == "text":
        if not isinstance(value, str) or len(value) > b or any(ord(ch) < 32 for ch in value):
            raise NotChanged(f"this takes one line of text, {b} characters at most")
        return value
    if kind == "one of":
        if value not in a:
            raise NotChanged(f"this is one of: {', '.join(a)}")
        return value
    # "some of": a list without repeats, in the order the choices are named in, and not empty
    if not isinstance(value, list) or not value or any(v not in a for v in value):
        raise NotChanged(f"this takes one or more of: {', '.join(a)}")
    return [v for v in a if v in value]


def _written(value) -> str:
    """A value as TOML writes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(json.dumps(v) for v in value) + "]"
    return json.dumps(value)          # a basic string: TOML takes the escapes JSON writes


def _value_end(text: str) -> int | None:
    """Where the value at the start of `text` ends: before the comment after it, or at the end.
    None if the value does not end on this line (a list or a text written over several lines)."""
    quote, depth, i = "", 0, 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\" and quote == '"':
                i += 1
            elif ch == quote:
                quote = ""
        elif ch in "\"'":
            if text.startswith(ch * 3, i):
                return None
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "#":
            break
        i += 1
    return None if quote or depth else i


def with_value(text: str, section: str, key: str, value) -> str:
    """The text of a config file with one setting changed and everything else as it was."""
    lines = text.split("\n")
    heading = re.compile(r"^\s*\[\s*([A-Za-z0-9_.-]+)\s*\]\s*(#.*)?$")
    setting = re.compile(r"^(\s*" + re.escape(key) + r"\s*=\s*)(.*)$")
    here, found, last = None, None, None          # the section a line is in; the section's heading; its last line that says something
    for n, line in enumerate(lines):
        m = heading.match(line)
        if m:
            here = m.group(1)
            if here == section:
                found = last = n
            continue
        if here != section or found is None:
            continue
        if line.strip():
            last = n
        m = setting.match(line)
        if m:
            end = _value_end(m.group(2))
            if end is None:
                raise NotChanged(f"{key} is written over several lines in {config_path()}; change it there")
            old, comment = m.group(2)[:end], m.group(2)[end:]
            new = _written(value)
            if comment:           # the comment stays in its column where the new value leaves room for it
                new = new.ljust(len(old)) if len(new) < len(old) else new + "  "
            lines[n] = m.group(1) + new + comment
            return "\n".join(lines)
    if found is None:
        return text.rstrip("\n") + f"\n\n[{section}]\n{key} = {_written(value)}\n"
    lines.insert(last + 1, f"{key} = {_written(value)}")
    return "\n".join(lines)


def change(section: str, key: str, value) -> dict:
    """Change one setting in the config file and return the settings as they now are.

    The value is checked first (see `changeable`), the changed file is read back before it takes
    the old one's place, and it is put there in one step, so a crash leaves a whole file."""
    value = checked(load(), section, key, value)
    path = config_path()
    text = path.read_text() if path.exists() else DEFAULT_CONFIG_TEXT
    new = with_value(text, section, key, value)
    try:
        if tomllib.loads(new).get(section, {}).get(key) != value:
            raise ValueError("the changed file does not hold the new value")
    except (tomllib.TOMLDecodeError, ValueError) as e:
        raise NotChanged(f"could not change {key} in {path} ({e}); change it there by hand") from e
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".new")
    temp.write_text(new)
    os.replace(temp, path)
    return load()


def load(overrides: dict | None = None, write_default: bool = True) -> dict:
    """Defaults, then the config file if present, then `overrides`.

    On first run the default file is written so there is something to edit.
    """
    cfg = defaults()
    path = config_path()
    if path.exists():
        with open(path, "rb") as f:
            _merge(cfg, tomllib.load(f))
    elif write_default:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_CONFIG_TEXT)
    if overrides:
        _merge(cfg, copy.deepcopy(overrides))
    cfg["model"]["path"] = str(Path(cfg["model"]["path"]).expanduser())
    for other in ("adapter", "abliterated", "embedding"):
        if cfg["model"].get(other):
            cfg["model"][other] = str(Path(cfg["model"][other]).expanduser())
    return cfg
