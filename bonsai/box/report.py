"""`bonsai --box-check` and `--box-setup`: say in plain words whether the box is locked down."""

from __future__ import annotations

from . import lockdown, selftest


def main(setup: bool = False) -> int:
    try:
        if setup:
            print(f"Building the box's image ({lockdown.IMAGE}) ...", flush=True)
            lockdown.build_image(quiet=False)
        ok, why = lockdown.ready()
        if not ok:
            print(why)
            return 1
        print(f"Docker: {lockdown.versions()}\nImage:  {lockdown.IMAGE}\n")
        left = lockdown.remove_strays()
        if left:
            print(f"Removed {left} box(es) left behind by an earlier run.\n")
        print("Starting a box and trying to break out of it ...\n", flush=True)
        checks = selftest.run(thorough=True)
    except lockdown.DockerError as e:
        print(e)
        return 1

    for c in checks:
        print(f"  {'held  ' if c.ok else 'FAILED'}  {c.name}\n          {c.detail}")
    failed = [c for c in checks if not c.ok]
    print(f"\n{len(checks) - len(failed)} of {len(checks)} held."
          + ("" if not failed else " Model-written code will not be run until all of them hold."))

    shared = lockdown.folders_docker_can_reach()
    if lockdown.home_is_reachable():
        print("\nOne thing outside the box: Docker Desktop makes these folders of this Mac available to its own Linux\n"
              f"machine: {', '.join(shared)}. The box is given none of them. They matter only if a program ever broke\n"
              "out of the box: it would land in that Linux machine and find them there. To close that, remove them\n"
              "under Docker Desktop > Settings > Resources > File sharing (projects that mount folders from this Mac\n"
              "need theirs added back).")
    elif shared is not None:
        print("\nDocker Desktop does not make the home folder available to its Linux machine: a program that broke out\n"
              "of the box would still not find this Mac's files there.")
    return 1 if failed else 0
