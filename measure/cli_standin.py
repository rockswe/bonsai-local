#!/usr/bin/env python3
"""The engine of the command-line program (bonsai/engine.py) with a stand-in for the model and the box.

    BONSAI_ENGINE="python3 measure/cli_standin.py" cli/target/release/bonsai     # the prompt, to try by hand
    cli/check.sh                                                                  # ...and checked, start to finish

No model is loaded and, unless --real-box is given, Docker is not asked anything. The stand-ins are the ones of the app's window
(measure/standin.py): a small server that speaks llama-server's interface and writes canned replies,
and a "box" that runs those canned blocks in this process and refuses every other. A task gets the
same three turns whatever it says: the files are listed, a file NOTES.md is added and the tests
"pass", and a summary is given. A task that holds "slow" takes four times as long, to try Stop.

Everything else is real: the loop, what is saved, the checks before a file is written, undo.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="bonsai's command-line engine with a stand-in for the model and the box.")
    ap.add_argument("--home", default=None, help="the data folder to use (default: a new one that is removed afterwards)")
    ap.add_argument("--speed", type=float, default=60.0, help="tokens a second the stand-in writes (default: 60)")
    ap.add_argument("--box", default="ready", choices=("ready", "no-docker", "not-running", "not-built"),
                    help="what the box is said to be (default: ready)")
    ap.add_argument("--idle", type=float, default=None, help="seconds after which the stand-in model is unloaded")
    ap.add_argument("--reading", type=float, default=4000.0,
                    help="tokens a second the stand-in reads of a prompt before it writes (default: 4000). A low number is a "
                         "model that reads for a long time and says nothing meanwhile: to try Stop on that")
    ap.add_argument("--real-box", action="store_true",
                    help="run the blocks in the real box (needs Docker): only the model is a stand-in then")
    ap.add_argument("--script", metavar="FILE", default=None,
                    help="with --real-box: a JSON list of [what the model says, the code it writes], one pair a turn, "
                         "in place of the canned turns. For cli/check_box.py, whose pairs try to get out of the box")
    args = ap.parse_args(argv)

    kept = tempfile.TemporaryDirectory(prefix="bonsai-cli-standin-") if args.home is None else None
    home = args.home or kept.name
    os.environ["BONSAI_HOME"] = home
    Path(home).mkdir(parents=True, exist_ok=True)

    import standin
    from bonsai import config, engine, runs

    model_file, adapter_file = Path(home) / "Standin_Model-9B-Q4_K_M.gguf", Path(home) / "standin-adapter.gguf"
    other_file = Path(home) / "Model-9B-Abliterated-Q4_K_M.gguf"
    for path in (model_file, adapter_file, other_file):
        if not path.exists():
            path.write_bytes(b"\0" * 1000)
    if not config.config_path().exists():
        idle = f"sleep_idle_seconds = {args.idle:g}\n" if args.idle is not None else ""
        config.config_path().write_text(
            f'[model]\npath = "{model_file}"\nadapter = "{adapter_file}"\nabliterated = "{other_file}"\n\n'
            f'[server]\nport = 1\n{idle}\n'
            # a question's run does not start the embedding model here: that would be a real model server
            '[app]\nask_search = false\n')
    cfg = config.load()
    model = standin.Model(cfg["model"]["path"], slots=2, context=cfg["ask"]["context"], speed=args.speed * 4, reading=args.reading)
    model.up = False                                      # as when a session starts: nothing is loaded yet

    why = {"ready": "", "no-docker": "Docker is not installed. Get Docker Desktop from docker.com.",
           "not-running": "Docker is not running. Start it with: docker desktop start",
           "not-built": "The box's image is not built yet. Build it once (about a minute, needs the internet) with: "
                        "bin/bonsai --box-setup"}[args.box]
    ready = args.box == "ready"

    def box_state() -> dict:
        return {**runs.box_state(ask_docker=False), "installed": args.box != "no-docker",
                "running": args.box in ("ready", "not-built"), "built": ready, "ready": ready, "why": why,
                "docker": "the stand-in for Docker"}

    spoken = standin.reply_for

    def sorting_too(prompt: str) -> str:
        if engine.SORT_SYSTEM[:40] not in prompt:
            return spoken(prompt)
        said = prompt.rsplit("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0].strip().lower()
        if said.split()[:1] and said.split()[0].strip(",.!") in ("hey", "hi", "hello", "thanks", "lol"):
            return "CHAT"
        return "QUESTION" if said.endswith("?") else "CHANGE"

    standin.reply_for = sorting_too
    if args.script and not args.real_box:
        ap.error("--script goes with --real-box: the stand-in box runs the canned blocks and no others")
    if args.script:
        import json
        import re
        turns = json.loads(Path(args.script).read_text())
        canned = standin.reply_for

        def scripted(prompt: str) -> str:
            if "You are a Recursive Language Model" not in prompt:
                return canned(prompt)
            said = re.findall(r"Turn (\d+)/(\d+):", prompt)
            says, code = turns[min(int(said[-1][0]) if said else 1, len(turns)) - 1]
            return standin.block(says, code)

        standin.reply_for = scripted
    class Box(standin.StandinBox):
        """The stand-in box, which also takes the owner's command (`/run`). It runs nothing: it says what it
        was given, so the program at the prompt has something true to show."""

        exec_timeout_s = watchdog_s = 0.0

        def execute(self, code: str):
            if not code.startswith("# bonsai: the owner's command, run in the box"):
                return super().execute(code)
            import json as _json
            import re as _re
            from bonsai.box.box import BoxError, ExecResult
            command = _re.search(r'\["sh", "-c", (.+?)\], stdout=', code).group(1)
            command = eval(command, {"__builtins__": {}})          # noqa: S307 - a quoted string the engine wrote
            if "sleep" in command:
                for _ in range(200):                               # a command that takes its time, to try Stop
                    if self.dead:
                        raise BoxError("the box was closed")
                    time.sleep(0.1)
            failing = "fail" in command
            said = {"exit": 1 if failing else 0, "timed_out": False, "cut": 0, "seconds": 0.1,
                    "output": f"the stand-in ran nothing; it was asked for: {command}\nfiles in the copy: {sorted(self.files or {})}\n"}
            return ExecResult(stdout=engine.TRY_MARK + _json.dumps(said) + "\n")

    # the machine, as one reading of macmon says it: always the same one, so a check can say what the screen shows
    reading = {"memory": {"ram_total": 18 * 2 ** 30, "ram_usage": int(12.45 * 2 ** 30), "swap_usage": 2 ** 30},
               "battery_percent": 100, "battery_plugged": True, "battery_charging": False, "cpu_usage_pct": 0.04,
               "gpu_usage": [338, 0.01], "sys_power": 12.7, "temp": {"cpu_temp_avg": 44.3, "gpu_temp_avg": 38.0},
               "fans": [{"rpm": 0}, {"rpm": 0}],
               "soc": {"chip_name": "Standin M3 Pro", "gpu_cores": 14, "gpu_freqs": [0, 338, 1380],
                       "cpu_tiers": [{"cores": 6, "freqs": [744, 2748]}, {"cores": 5, "freqs": [696, 4056]}]}}

    server = lambda run_cfg, adapter_on: standin.StandinServer(run_cfg, model, name="ask-server",   # noqa: E731
                                                              adapter_on=adapter_on, load_seconds=0.4)
    try:
        if args.real_box:
            # the box, what says whether it can be used and what it is like are bonsai's own: Docker is asked
            return engine.serve(make_server=server, model_in_use=lambda run_cfg: False, read_machine=lambda: reading)
        return engine.serve(
            make_server=server, make_box=Box, box_ready=lambda: (ready, why), box_state=box_state,
            model_in_use=lambda run_cfg: False,       # no real model server is asked whether it is there
            read_machine=lambda: reading)
    finally:
        model.close()
        if kept:
            kept.cleanup()


if __name__ == "__main__":
    sys.exit(main())
