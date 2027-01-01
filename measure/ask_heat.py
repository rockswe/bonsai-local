#!/usr/bin/env python3
"""How hot does one `bonsai ask` run get?

Runs `bonsai ask` with the arguments given after `--`, reads power, temperature and fan speed once
a second (needs `macmon`), and stops the run by itself if the machine passes a limit. Prints and
saves the average power, the hottest reading and the fastest fan speed.

Usage:
  python3 measure/ask_heat.py -- notes.txt "What is this about?"
  python3 measure/ask_heat.py --stop-above 80 -- notes.txt "What is this about?" --fast
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bonsai.energy import EnergyMeter  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stop-above", type=float, default=85.0, help="stop the run if the CPU or GPU passes this, in Celsius")
    ap.add_argument("--stop-fans", type=float, default=3500.0, help="...or if the fans pass this many rpm")
    ap.add_argument("--stop-after", type=float, default=0.0, help="...or after this many seconds (0 = no time limit)")
    ap.add_argument("--label", default="", help="a word for the saved file, such as 'paced' or 'fast'")
    ap.add_argument("ask", nargs=argparse.REMAINDER, help="after --, the arguments for `bonsai ask`")
    args = ap.parse_args()
    ask_args = args.ask[1:] if args.ask[:1] == ["--"] else args.ask
    if len(ask_args) < 2:
        ap.error("give the path and the question after --")

    meter = EnergyMeter(interval_ms=1000)
    if not meter.start():
        print("macmon is not installed, so there is nothing to measure with (brew install macmon)")
        return 1
    time.sleep(2.5)
    before = meter.latest() or {}
    env = {**os.environ, "PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.Popen([sys.executable, "-m", "bonsai", "ask", *ask_args], env=env)
    started = time.monotonic()
    samples, stopped_for = [], None
    try:
        while proc.poll() is None:
            time.sleep(1.0)
            r = meter.latest()
            if not r:
                continue
            hot = max(r.get("cpu_temp") or 0, r.get("gpu_temp") or 0)
            samples.append({"t": round(time.monotonic() - started, 1), "watts": r.get("system_watts"),
                            "cpu": r.get("cpu_temp"), "gpu": r.get("gpu_temp"), "fans": r.get("fan_rpm")})
            if stopped_for is None:
                if hot > args.stop_above or (r.get("fan_rpm") or 0) > args.stop_fans:
                    stopped_for = f"{hot:.0f} °C, fans {r.get('fan_rpm') or 0:.0f} rpm"
                elif args.stop_after and time.monotonic() - started > args.stop_after:
                    stopped_for = f"the time limit of {args.stop_after:g} s"
                if stopped_for:
                    print(f"\n[monitor] stopping the run: {stopped_for}", flush=True)
                    proc.send_signal(signal.SIGINT)
        code = proc.wait()
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        code = proc.wait()
    finally:
        meter.stop()

    seconds = time.monotonic() - started
    watts = [s["watts"] for s in samples if s["watts"] is not None]
    temps = [max(s["cpu"] or 0, s["gpu"] or 0) for s in samples]
    fans = [s["fans"] or 0 for s in samples]
    summary = {"seconds": round(seconds, 1), "exit_code": code, "stopped_by_monitor": stopped_for,
               "watts_average": round(sum(watts) / len(watts), 1) if watts else None,
               "watts_max": round(max(watts), 1) if watts else None,
               "hottest_c": round(max(temps), 1) if temps else None,
               "seconds_above_75c": sum(1 for t in temps if t > 75),
               "fans_max_rpm": round(max(fans)) if fans else None,
               "before": {"cpu": before.get("cpu_temp"), "gpu": before.get("gpu_temp"), "fans": before.get("fan_rpm"),
                          "watts": before.get("system_watts")}}
    print(f"\n[monitor] {seconds:.0f} s; average {summary['watts_average']} W (peak {summary['watts_max']} W); hottest "
          f"{summary['hottest_c']} °C, above 75 °C for {summary['seconds_above_75c']} s; fans up to "
          f"{summary['fans_max_rpm']} rpm" + (f"; STOPPED BY THE MONITOR at {stopped_for}" if stopped_for else ""))
    out_dir = os.path.join(ROOT, "measure", "results")
    os.makedirs(out_dir, exist_ok=True)
    name = f"ask_heat-{datetime.datetime.now():%Y%m%d-%H%M%S}{'-' + args.label if args.label else ''}.json"
    with open(os.path.join(out_dir, name), "w") as f:
        json.dump({"ask": ask_args[:1] + ["(question)"] + ask_args[2:], **summary, "samples": samples}, f, indent=1)
    print("[monitor] saved", os.path.join(out_dir, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
