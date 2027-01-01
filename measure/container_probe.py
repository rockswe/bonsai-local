#!/usr/bin/env python3
"""Does the box keep a program away from this Mac, and what does running it cost?

Runs the box's thorough guardrail test (bonsai/box/selftest.py): a test program is started in a box
with exactly the flags the app uses and tries to break each rule from the inside, uses up each
limit, and checks that ordinary Python still works. Then it times how long a box takes to start and
reads how much memory Docker holds on the Mac.

The test program is a plain script. Nothing a model wrote is run.

Usage (Docker must be running and the image built, see `bin/bonsai --box-setup`):
  python3 measure/container_probe.py

`bin/bonsai --box-check` runs the same test without the timing and saves nothing.
"""

import datetime
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bonsai.box import lockdown, selftest  # noqa: E402


def docker_memory_mb() -> dict:
    """Memory Docker holds on the Mac right now: the Linux machine it runs, and its own programs."""
    out = subprocess.run(["ps", "-axo", "rss=,comm="], capture_output=True, text=True).stdout
    vm = app = 0
    for line in out.splitlines():
        rss, _, comm = line.strip().partition(" ")
        if "com.apple.Virtualization.VirtualMachine" in comm:
            vm += int(rss)
        elif "docker" in comm.lower():
            app += int(rss)
    return {"linux_machine": round(vm / 1024), "docker_programs": round(app / 1024)}


def start_seconds(runs: int = 5) -> list[float]:
    """Wall time to start a locked-down box, run Python and remove the box again."""
    times = []
    for i in range(runs):
        t0 = time.monotonic()
        subprocess.run(lockdown.run_args(f"bonsai-box-test-start{i}") + lockdown.python_command("pass", "/tmp/pass.py"),
                       stdin=subprocess.DEVNULL, capture_output=True)
        times.append(round(time.monotonic() - t0, 2))
    return times


def main() -> int:
    ok, why = lockdown.ready()
    if not ok:
        print(why)
        return 1
    print("Docker:", lockdown.versions(), "\nImage: ", lockdown.IMAGE)
    memory_before = docker_memory_mb()
    t0 = time.monotonic()
    checks = selftest.run(thorough=True)
    seconds = time.monotonic() - t0
    memory_after = docker_memory_mb()
    starts = start_seconds()
    quick_t0 = time.monotonic()
    quick = selftest.run(thorough=False)
    quick_seconds = time.monotonic() - quick_t0

    print(f"\nThe thorough test took {seconds:.0f} s.\n")
    for c in checks:
        print(f"  {'held  ' if c.ok else 'FAILED'}  {c.name}\n          {c.detail}")
    held = sum(c.ok for c in checks)
    print(f"\n{held} of {len(checks)} held")
    print(f"the quick test that runs before any model-written code: {sum(c.ok for c in quick)} of {len(quick)} held "
          f"in {quick_seconds:.1f} s")
    print(f"starting a box and Python: {statistics.median(starts):.2f} s (runs: {starts})")
    print(f"memory Docker holds on the Mac: Linux machine {memory_after['linux_machine']} MB, Docker's own programs "
          f"{memory_after['docker_programs']} MB (before the test: {memory_before['linux_machine']} and "
          f"{memory_before['docker_programs']})")
    shared = lockdown.folders_docker_can_reach()
    print(f"folders of this Mac that Docker's Linux machine can reach (the box gets none of them): {shared}")

    out_dir = os.path.join(ROOT, "measure", "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"container_probe-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    with open(path, "w") as f:
        json.dump({"docker": lockdown.versions(), "image": lockdown.IMAGE, "flags": lockdown.run_args("NAME")[2:],
                   "checks": [vars(c) for c in checks], "seconds": round(seconds, 1),
                   "quick": {"held": sum(c.ok for c in quick), "of": len(quick), "seconds": round(quick_seconds, 2)},
                   "start_seconds": starts, "memory_mb": {"before": memory_before, "after": memory_after},
                   "docker_can_reach": shared}, f, indent=1)
    print("saved", path)
    return 0 if held == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
