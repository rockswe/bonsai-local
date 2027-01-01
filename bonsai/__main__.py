"""Command line entry: `python3 -m bonsai`."""

from __future__ import annotations

import argparse
import sys

from . import __version__, config, server


def code_blocks(text: str) -> list[tuple[str, bool]]:
    """The fenced code blocks of a reply as (code, closed). A block the reply was cut off in is not closed."""
    blocks, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        if lines[i].lstrip().startswith("```"):
            body, i = [], i + 1
            while i < len(lines) and not lines[i].lstrip().startswith("```"):
                body.append(lines[i])
                i += 1
            blocks.append(("\n".join(body) + "\n", i < len(lines)))
        i += 1
    return blocks


def bare_page(text: str) -> list[tuple[str, bool]]:
    """A web page written straight into the reply without code-block markers, as (code, complete)."""
    import re

    start = re.search(r"<!DOCTYPE html|<html[\s>]", text, re.IGNORECASE)
    if not start:
        return []
    end = text.lower().rfind("</html>")
    if end < start.start():
        return [(text[start.start():].rstrip() + "\n", False)]
    return [(text[start.start():end + len("</html>")] + "\n", True)]


def save_code(target: str) -> int:
    """Write the longest code block of the newest chat reply to a file. An existing file is never replaced."""
    import os

    from .store import Store

    path = os.path.abspath(os.path.expanduser(target))
    if os.path.exists(path):
        print(f"{path} already exists; choose another name")
        return 1
    if not config.db_path().exists():
        print("there is no chat history yet")
        return 1
    store = Store(config.db_path())
    try:
        reply = store.newest_reply()
    finally:
        store.close()
    blocks = code_blocks(reply or "") or bare_page(reply or "")
    if not blocks:
        print("the newest reply has no code block in it")
        return 1
    code, closed = max(blocks, key=lambda b: len(b[0]))
    with open(path, "x") as f:
        f.write(code)
    print(f"saved {len(code.splitlines())} lines to {path}")
    if not closed:
        print("note: the reply stopped before the code ended, so the file is incomplete. Ask the model to continue, "
              "or to write a shorter version.")
    if path.endswith((".html", ".htm")):
        print(f"open it in your browser with: open {path!r}" if " " in path else f"open it in your browser with: open {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "ask":
        from . import ask
        return ask.main(argv[1:])
    if argv and argv[0] == "code":
        from . import coding
        return coding.main(argv[1:])
    if argv and argv[0] == "box":
        from .box import shell
        return shell.main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="bonsai", description="Local chat that keeps history outside the model's window. "
                                   "Opens a page in your browser, served from this machine only.",
        epilog="Three more modes: `bonsai ask PATH \"question\"` answers a question about a file or folder by "
               "having the model write code that runs in a locked-down box; `bonsai code PATH \"task\"` has the "
               "model change a copy of a project in that box and shows you the diff before anything is written; "
               "and `bonsai box` is a Python prompt inside the box for trying it by hand. Each has its own --help.")
    parser.add_argument("--terminal", action="store_true", help="chat in the terminal instead of the browser")
    parser.add_argument("--new", action="store_true",
                        help="start a new conversation instead of continuing a recent one")
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--adapter", action="store_true",
                     help="start with the trained adapter loaded. That is how the chat starts anyway, unless the "
                          "config says otherwise ([chat] adapter); it can be switched in the chat too")
    how.add_argument("--plain", action="store_true",
                     help="start with the model as it was downloaded, without the trained adapter")
    parser.add_argument("--abliterated", action="store_true",
                        help="start the page with the abliterated model named in the config (the window has a switch for it too)")
    parser.add_argument("--no-open", action="store_true", help="do not open the browser; just print the address")
    parser.add_argument("--port", type=int, default=None, help="port for the browser page (default: from the config)")
    parser.add_argument("--stop-server", action="store_true",
                        help="stop a model server left running by an earlier session, then exit")
    parser.add_argument("--where", action="store_true",
                        help="print where the database, config and server log live, then exit")
    parser.add_argument("--save-code", metavar="FILE",
                        help="save the code from the newest chat reply to FILE (the longest code block in it), then exit")
    parser.add_argument("--box-check", action="store_true",
                        help="test the box that runs model-written code by trying to break out of it, then exit")
    parser.add_argument("--box-setup", action="store_true",
                        help="build the box's Docker image (once; needs the internet), test it, then exit")
    parser.add_argument("--version", action="version", version=f"bonsai {__version__}")
    args = parser.parse_args(argv)

    if args.save_code:
        return save_code(args.save_code)
    if args.box_check or args.box_setup:
        from .box import report
        return report.main(setup=args.box_setup)

    if args.where:
        print(f"database:   {config.db_path()}")
        print(f"config:     {config.config_path()}")
        print(f"server log: {config.server_log_path()}")
        return 0
    if args.stop_server:
        print(server.stop_recorded_server())
        left = server.stop_recorded_server("ask-server")
        if left != "no recorded server":
            print("ask:", left)
        return 0
    adapter = True if args.adapter else False if args.plain else None      # None: as the config says
    if args.terminal:
        from . import terminal
        return terminal.run(new_conversation=args.new, adapter=adapter)
    from . import web
    return web.run(new_conversation=args.new, open_browser=False if args.no_open else None, port=args.port,
                   adapter=adapter, abliterated=args.abliterated)


if __name__ == "__main__":
    sys.exit(main())
