"""Builds seccomp.json, the system-call filter for the box, from Docker's default filter.

Docker's default already refuses the calls a container has no business making. This one starts
from it and takes away what a Python program working on text does not need:

- every kind of socket except the local one (AF_UNIX), so the kernel's network code cannot be
  reached at all, not even through the container's own loopback
- looking into or steering other processes (ptrace and friends)
- the older ways for processes to share memory and messages (System V IPC, POSIX message queues)
- a few calls with a history of kernel bugs and no use here (splice, legacy async I/O, ...)
- everything Docker allows only to privileged containers, since the box never is one

Run it when Docker's default changes:
  python3 bonsai/box/seccomp_build.py <docker's default.json>   # writes bonsai/box/seccomp.json

Docker's file is moby/profiles seccomp/default.json; the engine's exact copy is in its source tree
under vendor/github.com/moby/profiles/seccomp/ at the tag of the engine version.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

AF_UNIX = 1

REMOVED = {
    "old socket entry point that would skip the socket rule": ["socketcall"],
    "looking into other processes": ["ptrace", "process_vm_readv", "process_vm_writev", "kcmp", "pidfd_getfd",
                                     "process_madvise", "process_mrelease", "get_robust_list"],
    "System V shared memory, messages and semaphores": [
        "ipc", "msgctl", "msgget", "msgrcv", "msgsnd", "semctl", "semget", "semop", "semtimedop",
        "semtimedop_time64", "shmat", "shmctl", "shmdt", "shmget"],
    "POSIX message queues": ["mq_getsetattr", "mq_notify", "mq_open", "mq_timedreceive", "mq_timedreceive_time64",
                             "mq_timedsend", "mq_timedsend_time64", "mq_unlink"],
    "moving data between pipes inside the kernel": ["splice", "tee", "vmsplice"],
    "running a program from memory or by handle": ["execveat", "memfd_create", "memfd_secret", "name_to_handle_at",
                                                   "open_by_handle_at"],
    "watching files": ["inotify_add_watch", "inotify_init", "inotify_init1", "inotify_rm_watch", "fanotify_init",
                       "fanotify_mark"],
    "legacy asynchronous I/O": ["io_setup", "io_submit", "io_cancel", "io_destroy", "io_getevents", "io_pgetevents",
                                "io_pgetevents_time64"],
    "listing mounts, old memory tricks, clock tuning, self-sandboxing": [
        "listmount", "statmount", "remap_file_pages", "adjtimex", "clock_adjtime", "clock_adjtime64",
        "landlock_add_rule", "landlock_create_ruleset", "landlock_restrict_self", "modify_ldt"],
}
ALL_REMOVED = sorted({n for names in REMOVED.values() for n in names})


def build(default: dict) -> dict:
    rules = []
    for rule in default["syscalls"]:
        if (rule.get("includes") or {}).get("caps"):
            continue                                    # only for privileged containers
        names = [n for n in rule["names"] if n not in ALL_REMOVED and n not in ("socket", "socketpair")]
        if names:
            rules.append({**rule, "names": names})
    only_local = [{"index": 0, "value": AF_UNIX, "op": "SCMP_CMP_EQ"}]
    rules.append({"names": ["socket", "socketpair"], "action": "SCMP_ACT_ALLOW", "args": only_local,
                  "comment": "local sockets only: no network family can be opened"})
    return {"defaultAction": default["defaultAction"], "defaultErrnoRet": default.get("defaultErrnoRet", 1),
            "archMap": default["archMap"], "syscalls": rules}


def allowed_names(profile: dict) -> set[str]:
    return {n for r in profile["syscalls"] if r["action"] == "SCMP_ACT_ALLOW" for n in r["names"]}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 1
    default = json.loads(Path(argv[0]).read_text())
    profile = build(default)
    out = Path(__file__).with_name("seccomp.json")
    out.write_text(json.dumps(profile, indent=1) + "\n")
    before = {n for r in default["syscalls"] if not (r.get("includes") or {}).get("caps") for n in r["names"]}
    after = allowed_names(profile)
    print(f"wrote {out}: {len(after)} calls allowed, {len(before - after)} fewer than Docker's default "
          f"for an unprivileged container ({len(before)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
