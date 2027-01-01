"""`bonsai box`: a Python prompt inside the box, for trying it by hand.

Whatever is typed here runs in a locked-down box, exactly like model-written code does, and never
on this machine. It is the easy way to see for yourself what the box can and cannot reach.
"""

from __future__ import annotations

import argparse
import codeop
import sys

try:  # line editing and history at the prompt, where available
    import readline  # noqa: F401
except ImportError:  # pragma: no cover
    pass

from . import lockdown, selftest
from .box import Box, BoxError

HELP = """\
Type Python and press Enter; it runs in the box. A block (after a line ending in ":") runs when you
enter an empty line. Values stay between entries; only print(...) output is shown.

  :load PATH   put a text file from this machine into the box as `context`
  :reset       throw the box away and start a fresh one
  :check       run the box's guardrail test
  :help        this text
  :quit        leave (Ctrl-D works too); the box is removed

Things to try:
  import os; print(os.getuid(), os.listdir('/'))
  print(os.path.exists('/Users'))
  import socket; socket.create_connection(('1.1.1.1', 443))
  open('/etc/hostname', 'w')
  open('/work/note.txt', 'w').write('hi'); print(os.listdir('/work'))
"""


def no_model(prompts: list[str], batched: bool) -> dict:
    return {"error": "no model is attached in the box shell"}


def new_box(seconds: float) -> Box:
    box = Box(no_model, exec_timeout_s=seconds, watchdog_s=seconds * 2)
    box.start()
    box.load_context("")
    return box


def show(box: Box, code: str, out=sys.stdout) -> None:
    from ..ask import clean
    try:
        r = box.execute(code)
    except BoxError as e:
        out.write(f"box error: {e}\n")
        return
    if r.stdout:
        out.write(clean(r.stdout) + ("" if r.stdout.endswith("\n") else "\n"))
    if r.stderr:
        # the two lines naming the worker's own file say nothing about the code that was typed
        lines = [ln for ln in clean(r.stderr).strip("\n").splitlines() if "/tmp/rlm_worker_" not in ln]
        out.write("\n".join(lines) + "\n")
    out.flush()


def read_entry(first_prompt: str = "box> ", more_prompt: str = "...  ") -> str | None:
    """One complete piece of Python from the keyboard (several lines for a block), or None at end of input."""
    lines: list[str] = []
    while True:
        try:
            line = input(more_prompt if lines else first_prompt)
        except EOFError:
            return None
        if not lines and (line.startswith(":") or not line.strip()):
            return line.strip()
        lines.append(line)
        source = "\n".join(lines)
        try:
            # only decides whether the text is complete; nothing is run on this machine
            complete = codeop.compile_command(source + "\n", "<box>", "exec") is not None
        except (SyntaxError, ValueError, OverflowError):
            return source                    # let the box report the error
        if complete and (len(lines) == 1 or not line.strip()):
            return source


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="bonsai box", description=__doc__.split("\n\n")[1])
    ap.add_argument("--seconds", type=float, default=30.0, help="how long one entry may run before it is interrupted")
    args = ap.parse_args(argv)
    ok, why = lockdown.ready()
    if not ok:
        print(why)
        return 1
    print("Testing the box ...", flush=True)
    try:
        box = new_box(args.seconds)
    except (selftest.GuardrailError, lockdown.DockerError, BoxError) as e:
        print(e)
        return 1
    print(f"You are in a box (Python {box.info.get('python')}; no network, none of this machine's files, "
          f"{box.limits.memory_mb} MB, {box.limits.cpus:g} cores). :help for help, :quit to leave.\n")
    try:
        while True:
            entry = read_entry()
            if entry is None or entry in (":quit", ":q", ":exit"):
                break
            if not entry:
                continue
            if entry in (":help", ":h"):
                print(HELP)
            elif entry == ":reset":
                box.close()
                box = new_box(args.seconds)
                print("a fresh box")
            elif entry == ":check":
                for c in selftest.run(thorough=False):
                    print(f"  {'held  ' if c.ok else 'FAILED'}  {c.name}")
            elif entry.startswith(":load"):
                path = entry[5:].strip()
                try:
                    from ..ask import Unreadable, gather
                    text, described, _ = gather(path)
                except Unreadable as e:
                    print(e)
                    continue
                box.close()
                box = Box(no_model, exec_timeout_s=args.seconds, watchdog_s=args.seconds * 2)
                box.start()
                box.load_context(text)
                print(f"a fresh box with `context` = {described}")
            elif entry.startswith(":"):
                print("unknown command; :help lists them")
            else:
                show(box, entry)
                if box.dead:
                    print("the box stopped; starting a fresh one")
                    box.close()
                    box = new_box(args.seconds)
    except KeyboardInterrupt:
        print()
    finally:
        box.close()
    print("box removed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
