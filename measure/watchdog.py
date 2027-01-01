#!/usr/bin/env python3
"""Runs a long measurement under watch, and ends it if the machine stays too hot.

The model's own pacing (bonsai/throttle.py) keeps a run cool from the inside: it pauses the model
server between bursts and holds it still above a temperature limit. This is the second line, from
the outside, for runs nobody sits beside. It starts the command, reads the machine's temperature,
fan speed, power and memory every few seconds, writes them to a log, and ends the command if a
limit stays exceeded. Afterwards it makes sure that no model server and no box which the command
started is left behind, whichever way the command ended.

Usage:
  python3 measure/watchdog.py -- python3 measure/ask_set.py --cases adapter
  python3 measure/watchdog.py --out run.log --max-temp 85 -- python3 measure/box_check.py 965

The command is ended when, for --for seconds without a break (default 60),
  the CPU or the GPU is hotter than --max-temp (default 88 °C), or
  the fans turn faster than --max-fan (default 4,500 rpm), or
  macOS itself rates the shortage of memory as critical;
or when the machine has moved more than --max-swap-gb (default 4) of memory to disk since the start.
The limits are far above where the pacing keeps a run (about 65 °C with the fans near their lowest
speed), so they only come into play if the pacing fails or something else heats the machine.

Needs `macmon`. While the command runs the Mac is kept from going to sleep for lack of typing
(closing the lid still puts it to sleep, and the run goes on when it wakes).
"""

import argparse
import csv
import datetime
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


MEMORY_LEVELS = {1: "normal", 2: "warning", 4: "critical"}       # how macOS itself rates the shortage of memory


def memory_level() -> int:
    """macOS's own rating of how short memory is: 1 normal, 2 warning, 4 critical (0 if it cannot be read)."""
    try:
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        return int(out)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


def reading(sample: dict, level: int = 0) -> dict:
    """The numbers this program acts on, out of one line from macmon, with macOS's memory rating beside them."""
    temp = sample.get("temp") or {}
    memory = sample.get("memory") or {}
    fans = [f.get("rpm") or 0 for f in (sample.get("fans") or [])]
    return {"cpu_c": temp.get("cpu_temp_avg") or 0.0, "gpu_c": temp.get("gpu_temp_avg") or 0.0,
            "fan_rpm": max(fans) if fans else 0.0, "watts": sample.get("sys_power") or 0.0,
            "pressure": memory.get("pressure_percent") or 0, "swap_gb": (memory.get("swap_usage") or 0) / 1e9,
            "memory_level": level}


class Limits:
    """Decides, reading by reading, whether the command has to be ended, and why."""

    def __init__(self, max_temp: float, max_fan: float, for_s: float, max_swap_gb: float):
        self.max_temp, self.max_fan, self.for_s, self.max_swap_gb = max_temp, max_fan, for_s, max_swap_gb
        self.hot_since: float | None = None
        self.loud_since: float | None = None
        self.short_since: float | None = None
        self.swap_at_start: float | None = None

    def check(self, r: dict, now: float) -> str | None:
        """None while all is well, otherwise the reason to stop. `now` is in seconds, from any fixed start."""
        if self.swap_at_start is None:
            self.swap_at_start = r["swap_gb"]
        hottest = max(r["cpu_c"], r["gpu_c"])
        self.hot_since = (self.hot_since if self.hot_since is not None else now) if hottest > self.max_temp else None
        self.loud_since = (self.loud_since if self.loud_since is not None else now) if r["fan_rpm"] > self.max_fan else None
        self.short_since = (self.short_since if self.short_since is not None else now) if r.get("memory_level", 0) >= 4 else None
        if self.hot_since is not None and now - self.hot_since >= self.for_s:
            return f"hotter than {self.max_temp:g} °C for {self.for_s:g} s (now {hottest:.0f} °C)"
        if self.loud_since is not None and now - self.loud_since >= self.for_s:
            return f"fans faster than {self.max_fan:g} rpm for {self.for_s:g} s (now {r['fan_rpm']:.0f} rpm)"
        if self.short_since is not None and now - self.short_since >= self.for_s:
            return f"macOS rated the shortage of memory as critical for {self.for_s:g} s"
        if r["swap_gb"] - self.swap_at_start > self.max_swap_gb:
            return (f"{r['swap_gb'] - self.swap_at_start:.1f} GB of memory moved to disk since the start "
                    f"(the limit is {self.max_swap_gb:g} GB)")
        return None


def summary(rows: list[dict], interval_s: float) -> dict:
    """What the machine went through, from the logged readings."""
    if not rows:
        return {}
    n = len(rows)
    mean_watts = sum(r["watts"] for r in rows) / n
    return {"minutes": round(n * interval_s / 60, 1),
            "cpu_c_max": round(max(r["cpu_c"] for r in rows), 1), "gpu_c_max": round(max(r["gpu_c"] for r in rows), 1),
            "cpu_c_mean": round(sum(r["cpu_c"] for r in rows) / n, 1),
            "fan_rpm_max": round(max(r["fan_rpm"] for r in rows)),
            "minutes_fans_on": round(sum(1 for r in rows if r["fan_rpm"] > 0) * interval_s / 60, 1),
            "minutes_above_75c": round(sum(1 for r in rows if max(r["cpu_c"], r["gpu_c"]) > 75) * interval_s / 60, 1),
            "watts_mean": round(mean_watts, 1), "watt_hours": round(mean_watts * n * interval_s / 3600, 1),
            "memory_pressure_max": max(r["pressure"] for r in rows),
            "memory_level_worst": MEMORY_LEVELS.get(max(r.get("memory_level", 0) for r in rows), "not read"),
            "swap_growth_gb": round(max(r["swap_gb"] for r in rows) - rows[0]["swap_gb"], 2)}


WATCHED = ("llama-server", "macmon")     # what a measurement starts in a session of its own: the model, the meter


def started_by(pid: int) -> dict[int, str]:
    """The model servers and meters running now that the process `pid` started, directly or through
    its children, as {process id: name}.

    Only these are ever ended at the end: a model server that someone else starts meanwhile (the
    chat, say) is none of this program's business.
    """
    listed = subprocess.run(["ps", "-axo", "pid=,ppid=,comm="], capture_output=True, text=True).stdout
    parent, name = {}, {}
    for line in listed.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            parent[int(parts[0])] = int(parts[1])
            name[int(parts[0])] = os.path.basename(parts[2].strip())
    found = {}
    for candidate, what in name.items():
        if what not in WATCHED:
            continue
        at, hops = parent.get(candidate), 0         # from its parent upwards: a process did not start itself
        while at in parent and at != pid and hops < 64:
            at, hops = parent[at], hops + 1
        if at == pid:
            found[candidate] = what
    return found


def still_running_as(pid: int, name: str) -> bool:
    out = subprocess.run(["ps", "-p", str(pid), "-o", "comm="], capture_output=True, text=True).stdout.strip()
    return os.path.basename(out) == name


def end_process(pid: int, grace_s: float = 8.0) -> None:
    """Ask a process to stop, wait, then make it. A process the throttle paused is woken first."""
    for sig, wait in ((signal.SIGCONT, 0.0), (signal.SIGTERM, grace_s), (signal.SIGKILL, 2.0)):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.2)


GRACE_SECONDS = (90, 15, 5)          # how long the command gets after Ctrl-C, after "end", and after being killed


def stop_command(child: subprocess.Popen, say) -> None:
    """Ctrl-C first, so the command saves what it has and closes its server and box itself."""
    for sig, wait, words in ((signal.SIGINT, GRACE_SECONDS[0], "asked the command to stop (as Ctrl-C would)"),
                             (signal.SIGTERM, GRACE_SECONDS[1], "the command did not stop; told it to end"),
                             (signal.SIGKILL, GRACE_SECONDS[2], "the command did not end; ended it")):
        if child.poll() is not None:
            return
        say(words)
        try:
            if sig == signal.SIGKILL:
                os.killpg(child.pid, sig)        # the whole group: whatever it started in its own session group
            else:
                child.send_signal(sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            child.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            pass


def clean_up(seen: dict[int, str], say) -> dict:
    """End what the command started and left running, and remove boxes left without an owner."""
    left = sorted((pid, name) for pid, name in seen.items() if still_running_as(pid, name))
    for pid, name in left:
        what = "a model server" if name == "llama-server" else "a meter"
        say(f"{what} the command started is still running (process {pid}); ending it")
        end_process(pid)
    boxes = 0
    try:
        from bonsai.box import lockdown
        boxes = lockdown.remove_strays()
    except Exception as e:  # noqa: BLE001 - Docker stopped, or not installed: nothing of ours can be running in it
        say(f"could not look for leftover boxes: {str(e)[:120]}")
    if boxes:
        say(f"removed {boxes} box(es) the command left behind")
    return {"servers_ended": sum(1 for _, name in left if name == "llama-server"),
            "meters_ended": sum(1 for _, name in left if name == "macmon"), "boxes_removed": boxes}


def main(argv: list[str]) -> int:
    if "--" not in argv:
        print(__doc__)
        return 2
    cut = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-temp", type=float, default=88.0, metavar="CELSIUS")
    ap.add_argument("--max-fan", type=float, default=4500.0, metavar="RPM")
    ap.add_argument("--for", dest="for_s", type=float, default=60.0, metavar="SECONDS")
    ap.add_argument("--max-swap-gb", type=float, default=4.0)
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between readings")
    ap.add_argument("--log", help="where the readings go (default: measure/results/heat-<time>.csv)")
    ap.add_argument("--out", help="write what the command prints to this file instead of the terminal")
    args = ap.parse_args(argv[:cut])
    command = argv[cut + 1:]
    if not command:
        print("no command given after --")
        return 2
    if not shutil.which("macmon"):
        print("macmon is not installed, so the temperature cannot be read: brew install macmon")
        return 1

    stamp = f"{datetime.datetime.now():%Y%m%d-%H%M%S}"
    log_path = args.log or os.path.join(ROOT, "measure", "results", f"heat-{stamp}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    def say(text: str) -> None:
        print(f"[watchdog {datetime.datetime.now():%H:%M:%S}] {text}", flush=True)

    out = open(args.out, "a") if args.out else None
    # Its own session, so a signal meant for the command does not also hit this program; and Ctrl-C
    # switched back on in it, because a program started in the background inherits it switched off.
    child = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT if out else None, stdin=subprocess.DEVNULL,
                             start_new_session=True, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())]) if shutil.which("caffeinate") else None
    say(f"started: {' '.join(command)[:160]}")
    say(f"limits: {args.max_temp:g} °C or {args.max_fan:g} rpm for {args.for_s:g} s, {args.max_swap_gb:g} GB to disk; "
        f"readings every {args.interval:g} s in {log_path}")

    limits = Limits(args.max_temp, args.max_fan, args.for_s, args.max_swap_gb)
    rows: list[dict] = []
    seen: dict[int, str] = {}
    reason = None
    meter = None
    meter_starts = 0
    started = time.monotonic()
    stopping = {"signal": None}

    def on_signal(number, frame):  # noqa: ARG001 - ending the watchdog must end what it watches
        stopping["signal"] = number
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, on_signal)

    try:
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "minutes", "cpu_c", "gpu_c", "fan_rpm", "watts", "memory_pressure", "swap_gb",
                             "memory_level"])
            pending = b""
            while child.poll() is None and reason is None:
                if stopping["signal"] is not None:
                    reason = "the watchdog itself was told to stop"
                    break
                if meter is None or meter.poll() is not None:
                    if meter_starts >= 3:
                        reason = "the temperature could no longer be read (macmon stopped three times)"
                        break
                    meter_starts += 1
                    pending = b""
                    meter = subprocess.Popen(["macmon", "pipe", "-i", str(int(args.interval * 1000))], stdout=subprocess.PIPE,
                                             stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, bufsize=0)
                # one line arrives per interval, which paces the loop; a meter that goes silent is replaced
                ready, _, _ = select.select([meter.stdout], [], [], args.interval * 4 + 5)
                if not ready:
                    meter.kill()
                    meter.wait()
                    continue
                chunk = os.read(meter.stdout.fileno(), 1 << 16)
                if not chunk:
                    meter.wait()
                    continue
                pending += chunk
                *lines, pending = pending.split(b"\n")
                for line in lines[-1:]:                  # if several piled up, the newest is the one that counts
                    try:
                        r = reading(json.loads(line), memory_level())
                    except (json.JSONDecodeError, AttributeError):
                        continue
                    now = time.monotonic() - started
                    rows.append(r)
                    writer.writerow([f"{datetime.datetime.now():%H:%M:%S}", f"{now / 60:.2f}", f"{r['cpu_c']:.1f}",
                                     f"{r['gpu_c']:.1f}", f"{r['fan_rpm']:.0f}", f"{r['watts']:.1f}", r["pressure"],
                                     f"{r['swap_gb']:.2f}", MEMORY_LEVELS.get(r["memory_level"], r["memory_level"])])
                    f.flush()
                    reason = limits.check(r, now)
                seen.update(started_by(child.pid))
    except Exception as e:  # noqa: BLE001 - a watchdog that fails must not leave the command running unwatched
        reason = f"the watchdog failed ({type(e).__name__}: {e})"
    finally:
        if reason:
            say(f"ENDING THE COMMAND: {reason}")
            stop_command(child, say)
        code = child.wait() if child.poll() is None else child.returncode
        if meter and meter.poll() is None:
            meter.terminate()
        if awake and awake.poll() is None:
            awake.terminate()
        cleaned = clean_up(seen, say)
        if out:
            out.close()

    s = summary(rows, args.interval)
    if s:
        say(f"{s['minutes']:g} minutes watched: CPU at most {s['cpu_c_max']:g} °C (mean {s['cpu_c_mean']:g}), GPU at most "
            f"{s['gpu_c_max']:g} °C, fans at most {s['fan_rpm_max']} rpm and turning for {s['minutes_fans_on']:g} minutes, "
            f"{s['minutes_above_75c']:g} minutes above 75 °C, {s['watts_mean']:g} W on average ({s['watt_hours']:g} Wh), "
            f"memory at worst rated {s['memory_level_worst']} by macOS (pressure at most {s['memory_pressure_max']}%), "
            f"{s['swap_growth_gb']:g} GB moved to disk")
    with open(log_path[:-4] + ".json" if log_path.endswith(".csv") else log_path + ".json", "w") as f:
        json.dump({"command": command, "ended_by_watchdog": reason, "exit_code": code, "limits": vars(args), **s, **cleaned},
                  f, indent=1, default=str)
    say(f"the command ended with code {code}" + (" after the watchdog stopped it" if reason else ""))
    return 3 if reason else (code if code is not None and code >= 0 else 1)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
