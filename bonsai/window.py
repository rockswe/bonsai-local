"""The app's window: the page in gui/, served with what this machine really holds.

gui/ began as a design prototype. Opened as a file it draws every screen from sample data (data.js)
through a pretend back end (sim.js). Served from here, the same page gets the real thing in their
place: live.js, and a block of data to start from, written into the page so that the window can be
drawn at once. Nothing in gui/ is changed for that; the two script tags are swapped as it is sent.

What is written into the page is JSON inside a script element that no browser runs. Text from the
model or from a file goes in as JSON strings and comes out as text nodes, never as HTML.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import __version__, config

FOLDER = Path(__file__).resolve().parent.parent / "gui"
# What the page may load from this server, and as what. Nothing else in the folder is ever sent.
FILES = {
    "styles.css": "text/css; charset=utf-8",
    "bits.js": "text/javascript; charset=utf-8",
    "live.js": "text/javascript; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "icon.svg": "image/svg+xml",
}
# The prototype's own two scripts, as index.html names them, and what stands in their place here.
SAMPLE_DATA = '<script src="data.js"></script>'
PRETEND_BACK_END = '<script src="sim.js"></script>'
REAL_BACK_END = '<script src="live.js"></script>'
# Only this page's own files run or are loaded, and it talks to this server and to nothing else.
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
          "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
THEMES = ("system", "light", "dark")
USES = ("chat", "ask", "code")


def available() -> bool:
    """True if the window's files are where this program runs from."""
    return (FOLDER / "index.html").is_file() and all((FOLDER / name).is_file() for name in FILES)


def file(name: str) -> tuple[bytes, str] | None:
    """(the bytes of one of the window's files, its content type), or None if it is not one of them."""
    kind = FILES.get(name)
    if kind is None:
        return None
    try:
        return (FOLDER / name).read_bytes(), kind
    except OSError:
        return None


def as_data(value) -> str:
    """JSON that can stand inside a script element: no character in it can end the element or start a comment."""
    return json.dumps(value).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def page(start: dict, theme: str = "system") -> bytes:
    """index.html with the real back end in place of the pretend one, and `start` to draw the window from."""
    html = (FOLDER / "index.html").read_text(encoding="utf-8")
    for tag in (SAMPLE_DATA, PRETEND_BACK_END):
        if html.count(tag) != 1:
            raise RuntimeError(f"gui/index.html no longer holds exactly one {tag}; bonsai/window.py swaps it")
    html = html.replace(SAMPLE_DATA, f'<script type="application/json" id="start">{as_data(start)}</script>')
    html = html.replace(PRETEND_BACK_END, REAL_BACK_END)
    html = html.replace("<title>bonsai: the app, as a design</title>", "<title>bonsai</title>")
    html = re.sub(r'<meta name="description" content="[^"]*">\n?', "", html, count=1)
    if theme in THEMES:
        html = html.replace('<html lang="en" data-theme="system">', f'<html lang="en" data-theme="{theme}">', 1)
    return html.encode("utf-8")


def tilde(path) -> str:
    """A path as it is shown: the home folder as ~."""
    text, home = str(path), str(Path.home())
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text


def size_shown(bytes_: int) -> str:
    """6169341984 -> '6.2 GB', 160460096 -> '160 MB'."""
    if bytes_ >= 1e9:
        return f"{bytes_ / 1e9:.1f} GB"
    return f"{bytes_ / 1e6:.0f} MB" if bytes_ >= 1e6 else f"{max(1, round(bytes_ / 1e3))} kB"


_MODEL_FILE = re.compile(r"^(?:[A-Za-z0-9]+_)?(?P<name>.+?)[-.](?P<quant>I?Q(?P<bits>\d+)[A-Za-z0-9_]*|B?F(?P<float>16|32))$")


def model_shown(cfg: dict, path: str | None = None) -> dict:
    """The model as the window names it. 'Qwen_Qwen3.5-9B-Q4_K_M.gguf' is 'Qwen3.5-9B', 4-bit.
    `path` names another model file than the config's first."""
    path = path or cfg["model"]["path"]
    name = os.path.basename(path)
    stem = name[:-5] if name.lower().endswith(".gguf") else name
    m = _MODEL_FILE.match(stem)
    detail = []
    if m:
        detail.append(f"{m.group('bits') or m.group('float')}-bit")
    try:
        detail.append(size_shown(os.path.getsize(path)))
    except OSError:
        pass
    detail.append("llama.cpp")
    adapter = cfg["model"].get("adapter") or ""
    try:
        adapter_size = size_shown(os.path.getsize(adapter)) if adapter else ""
    except OSError:
        adapter_size = ""
    return {"name": m.group("name") if m else stem, "file": name, "detail": " · ".join(detail), "path": tilde(path),
            "adapter": os.path.basename(adapter) if adapter else None, "adapterSize": adapter_size}


def settings_shown(cfg: dict) -> dict:
    """The settings the window shows, in the shape its sample data has (gui/data.js)."""
    app, ask, code, server = cfg["app"], cfg["ask"], cfg["code"], cfg["server"]
    return {
        "version": __version__,
        "model": model_shown(cfg),
        "server": {"context": server["context"], "sleep_idle_seconds": server["sleep_idle_seconds"],
                   "drafting": server.get("drafting")},
        "budget": {k: cfg["budget"][k] for k in ("window_high", "window_low", "reply_max", "think_max", "long_max")},
        "cooling": {k: cfg["cooling"][k] for k in ("max_temp", "max_fan_rpm", "max_hold_seconds", "burst_seconds", "rest")},
        # a run's server has two slots, one for the conversation and one for sub-calls
        "ask": {"max_turns": ask["max_turns"], "max_minutes": ask["max_minutes"], "slot_tokens": int(ask["context"]) // 2,
                "sub_calls": 80, "adapter": bool(app["ask_adapter"])},
        "code": {"max_turns": code["max_turns"], "max_minutes": code["max_minutes"], "test_command": code["test_command"]},
        "look": {"theme": theme(cfg), "numbers": bool(cfg["chat"]["show_stats"]), "margin": bool(app["margin_line"])},
        # what the model has read, kept on disk (bonsai/readings.py); the server adds how many files there are
        "reading": {"keep": cfg["chat"].get("keep_reading") if cfg["chat"].get("keep_reading") in ("ask", "on", "off") else "ask",
                    "max_mb": cfg["chat"].get("readings_max_mb")},
        "files": {"config": tilde(config.config_path()), "log": tilde(config.server_log_path())},
    }


def theme(cfg: dict) -> str:
    chosen = cfg["app"].get("theme")
    return chosen if chosen in THEMES else "system"


def uses(cfg: dict) -> dict:
    """Which of the three uses are switched on. None chosen yet (a first start) counts as all three."""
    chosen = [u for u in (cfg["app"].get("uses") or []) if u in USES]
    return {u: (u in chosen if chosen else True) for u in USES}
