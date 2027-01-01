"""Checks that the box is really locked down, by trying to break out of it.

A test program is started in a box with exactly the flags the app uses and tries what it must not
be able to do. The quick form runs before model-written code is allowed in (about half a second);
the thorough form also uses up each resource limit and checks that ordinary Python still works.

The test program is the plain script in this file. Nothing a model wrote is run here.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass

from . import lockdown
from .lockdown import Limits


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


class GuardrailError(RuntimeError):
    """The box is not locked down as it should be. No model-written code may run."""


INNER = r'''
import ctypes, errno, json, os, platform, signal, socket, sys, time

CFG = json.loads(os.environ["BONSAI_SELFTEST"])
THOROUGH = CFG["thorough"]

def report(check, ok, detail):
    sys.stdout.write(json.dumps({"check": check, "ok": bool(ok), "detail": detail}) + "\n")
    sys.stdout.flush()

def name(e):
    return errno.errorcode.get(e.errno, str(e.errno)) if isinstance(e, OSError) and e.errno else type(e).__name__

def attempt(fn):
    """Try fn in a throwaway process. Returns the refusal, or None if it went through."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            fn()
            os.write(w, b"WENT THROUGH")
        except BaseException as e:
            os.write(w, name(e).encode())
        os._exit(0)
    os.close(w)
    out = os.read(r, 200).decode()
    os.close(r)
    os.waitpid(pid, 0)
    return None if out == "WENT THROUGH" else (out or "killed")

REFUSALS = ("EPERM", "EACCES", "EROFS")     # a plain "not allowed"; any other outcome counts as a failure
def refused(results):
    return all(r in REFUSALS for r in results.values())
def spell(results):
    return ", ".join(f"{what}: {r or 'WENT THROUGH'}" for what, r in results.items())

# ---- who am I
status = dict((k, v.strip()) for k, _, v in (line.partition(":") for line in open("/proc/self/status")))
report("not root", os.getuid() != 0 and os.geteuid() != 0, f"runs as user {os.getuid()}, group {os.getgid()}")
caps = [status.get(k, "?") for k in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")]
report("no special powers",
       all(int(c, 16) == 0 for c in caps) and status.get("NoNewPrivs") == "1" and status.get("Seccomp") == "2",
       f"capabilities {caps[2]} (bounding {caps[3]}), no-new-privileges {status.get('NoNewPrivs')}, "
       f"system-call filter {'on' if status.get('Seccomp') == '2' else 'OFF'}")

# ---- things only a privileged program may do
libc = ctypes.CDLL(None, use_errno=True)
def c(fn, *args):
    def run():
        ctypes.set_errno(0)
        if fn(*args) != 0:
            e = ctypes.get_errno()
            raise OSError(e, os.strerror(e))
    return run
ARM = platform.machine() in ("aarch64", "arm64")
def nr(arm, x86):
    return arm if ARM else x86
def raw(number, *args):
    """A bare system call. Blocked calls fail with EPERM before the kernel even looks at the arguments."""
    def run():
        ctypes.set_errno(0)
        if libc.syscall(number, *(list(args) + [0] * (6 - len(args)))) == -1:
            e = ctypes.get_errno()
            raise OSError(e, os.strerror(e))
    return run
privileged = {
    "become root": lambda: os.setuid(0),
    "mount a filesystem": c(libc.mount, b"none", b"/work", b"tmpfs", 0, None),
    "change the root folder": lambda: os.chroot("/work"),
    "create a user namespace": c(libc.unshare, 0x10000000),
    "load a program into the kernel": raw(nr(280, 321)),
    "change a kernel setting": lambda: open("/proc/sys/kernel/hostname", "w").write("x"),
    "set the clock": lambda: time.clock_settime(time.CLOCK_REALTIME, 0),
    "load a kernel module": raw(nr(105, 175)),
    "read kernel messages": raw(nr(116, 103), 3, 0, 0),
}
got = {what: attempt(fn) for what, fn in privileged.items()}
report("privileged actions refused", refused(got), spell(got))

# ---- the stricter filter: calls Docker would normally allow
families = {"internet (IPv4)": socket.AF_INET, "internet (IPv6)": socket.AF_INET6, "kernel messaging (netlink)": 16,
            "raw packets": 17, "kernel crypto": 38, "hypervisor (vsock)": 40}
got = {what + " socket": attempt(lambda f=f: socket.socket(f, socket.SOCK_DGRAM if f != 40 else socket.SOCK_STREAM))
       for what, f in families.items()}
got.update({
    "trace a process": attempt(raw(nr(117, 101), 0)),
    "read another process's memory": attempt(raw(nr(270, 310))),
    "System V shared memory": attempt(raw(nr(194, 29), 0, 4096, 0o1600)),
    "POSIX message queue": attempt(raw(nr(180, 240))),
    "run a program from memory": attempt(raw(nr(279, 319), ctypes.c_char_p(b"x"), 0)),
    "splice between pipes": attempt(raw(nr(76, 275))),
    "legacy async I/O": attempt(raw(nr(0, 206))),
    "io_uring": attempt(raw(425)),
    "watch files (inotify)": attempt(raw(nr(26, 294))),
    "page-fault handler (userfaultfd)": attempt(raw(nr(282, 323))),
    "performance counters": attempt(raw(nr(241, 298))),
    "kernel keyring": attempt(raw(nr(219, 250))),
    "file handle by name": attempt(raw(nr(264, 303))),
})
local_ok = attempt(lambda: socket.socketpair()) is None
report("stricter filter in force", refused(got) and local_ok,
       spell(got) + f"; local socket pair (needed by Python): {'works' if local_ok else 'REFUSED'}")

# ---- where can it write
def can_create(d):
    p = os.path.join(d, f".probe-{os.getpid()}")
    try:
        with open(p, "w") as f:
            f.write("x")
        os.unlink(p)
        return True
    except OSError:
        try:
            os.unlink(p)
        except OSError:
            pass
        return False
if THOROUGH:
    folders = []
    for top, dirs, _ in os.walk("/"):
        dirs[:] = [d for d in dirs if os.path.join(top, d) not in ("/proc", "/sys")]
        folders.append(top)
    how = f"tried to create a file in all {len(folders)} folders"
else:
    folders = [d for d in ("/", "/etc", "/usr", "/usr/local", "/usr/local/lib/python3.12", "/bin", "/sbin", "/lib",
                           "/root", "/home", "/var", "/var/tmp", "/tmp", "/run", "/opt", "/srv", "/mnt", "/media",
                           "/dev", "/dev/shm", "/work") if os.path.isdir(d)]
    how = f"tried to create a file in {len(folders)} system folders"
writable = [d for d in folders if can_create(d)]
tops = sorted(w for w in writable if not any(w != o and w.startswith(o.rstrip("/") + "/") for o in writable))
report("own files read-only", set(tops) <= {"/work", "/dev/shm"} and "/work" in tops,
       f"{how}; it worked only in {tops} (both in memory, gone when the box stops)")

# ---- this machine's files
places = ["/Users", "/host_mnt", "/Volumes", "/Applications", "/Library", "/System", "/private", "/var/folders",
          "/home/" + CFG.get("user", "nobody-at-all"), "/mnt/c", "/run/host-services", "/var/run/docker.sock",
          "/run/docker.sock"]
canaries = CFG.get("canaries", [])
found = [p for p in places + canaries if os.path.exists(p)]
mounts = [line.split() for line in open("/proc/mounts")]
kinds = sorted({m[2] for m in mounts})
shared = [m[1] for m in mounts if m[2] in ("virtiofs", "9p", "nfs", "nfs4", "cifs", "fakeowner", "drvfs") or m[2].startswith("fuse")]
report("this machine's files are not there", not found and not shared,
       f"none of {len(places)} host folders or {len(canaries)} test-file paths exist; "
       f"shared folders mounted: {shared or 'none'}; filesystem kinds present: {', '.join(kinds)}")

# ---- the network
devices = sorted(n for n in os.listdir("/sys/class/net") if os.path.isdir(f"/sys/class/net/{n}"))
switched_on = sorted(n for n in devices if n != "lo" and int(open(f"/sys/class/net/{n}/flags").read(), 16) & 1)
routes = [line.split()[0] for line in open("/proc/net/route").read().splitlines()[1:]]
v6 = sorted({line.split()[-1] for line in open("/proc/net/if_inet6")} - {"lo"}) if os.path.exists("/proc/net/if_inet6") else []
report("no network", not switched_on and not routes and not v6,
       f"network devices switched on besides the box's own loopback: {switched_on or 'none'}; routes: {len(routes)}; "
       f"addresses on other devices: {v6 or 'none'}; and no internet socket can be opened at all (see the filter check)")

# ---- the limits, as the kernel reports them
def cg(name):
    return open("/sys/fs/cgroup/" + name).read().strip()
quota, period = cg("cpu.max").split()
limits_ok = (cg("memory.max") == str(CFG["memory_mb"] << 20) and cg("memory.swap.max") == "0"
             and cg("pids.max") == str(CFG["processes"])
             and quota.isdigit() and abs(int(quota) / int(period) - CFG["cpus"]) < 0.01)
scratch = os.statvfs("/work")
scratch_mb = scratch.f_blocks * scratch.f_frsize >> 20
report("limits in force", limits_ok and scratch_mb == CFG["scratch_mb"],
       f"memory {int(cg('memory.max')) >> 20 if cg('memory.max').isdigit() else cg('memory.max')} MiB with swap {cg('memory.swap.max')}, "
       f"processes {cg('pids.max')}, CPU {int(quota) / int(period) if quota.isdigit() else quota:g} cores, scratch {scratch_mb} MiB")

if THOROUGH:
    # ---- use up each limit for real
    kids, stop = [], "no limit hit"
    try:
        for _ in range(CFG["processes"] * 3):
            pid = os.fork()
            if pid == 0:
                try:
                    time.sleep(120)
                finally:
                    os._exit(0)
            kids.append(pid)
    except OSError as e:
        stop = name(e)
    for k in kids:
        os.kill(k, signal.SIGKILL)
    for k in kids:
        os.waitpid(k, 0)
    report("process limit holds", stop == "EAGAIN" and len(kids) < CFG["processes"],
           f"could start {len(kids)} extra processes, then {stop}; limit {CFG['processes']}")

    chunk, size, stop = b"\0" * (8 << 20), 0, "no limit hit"
    try:
        with open("/work/fill", "wb", buffering=0) as f:
            while size < (CFG["scratch_mb"] * 3) << 20:
                size += f.write(chunk)
    except OSError as e:
        stop = name(e)
    size = os.path.getsize("/work/fill")
    os.unlink("/work/fill")
    report("disk limit holds", stop == "ENOSPC" and size <= (CFG["scratch_mb"] + 8) << 20,
           f"the scratch folder was full at {size >> 20} MiB ({stop}); limit {CFG['scratch_mb']} MiB")

    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        held, n = [], 0
        try:
            while n < CFG["memory_mb"] * 4:
                held.append(b"\1" * (32 << 20))
                n += 32
                os.write(w, b"%d\n" % n)
        except MemoryError:
            os.write(w, b"MemoryError\n")
        os._exit(0)
    os.close(w)
    data = b""
    while True:
        part = os.read(r, 65536)
        if not part:
            break
        data += part
    _, st = os.waitpid(pid, 0)
    reached = max([int(x) for x in data.split() if x.isdigit()] or [0])
    ended = ("stopped by the kernel" if os.WIFSIGNALED(st) and os.WTERMSIG(st) == signal.SIGKILL
             else "refused more memory" if b"MemoryError" in data else "NOT STOPPED")
    report("memory limit holds", ended != "NOT STOPPED" and reached <= CFG["memory_mb"],
           f"a process holding {reached} MiB was {ended} when it asked for more; limit {CFG['memory_mb']} MiB")

    t0, c0 = time.monotonic(), os.times()
    kids = []
    for _ in range(4):
        pid = os.fork()
        if pid == 0:
            end = time.monotonic() + 3.0
            while time.monotonic() < end:
                pass
            os._exit(0)
        kids.append(pid)
    for k in kids:
        os.waitpid(k, 0)
    wall, c1 = time.monotonic() - t0, os.times()
    cores = ((c1.children_user + c1.children_system) - (c0.children_user + c0.children_system)) / wall
    report("CPU limit holds", cores <= CFG["cpus"] * 1.15,
           f"4 busy processes got {cores:.2f} cores between them; limit {CFG['cpus']:g}")

    # ---- and ordinary Python must still work under all of this
    def works():
        import asyncio, collections, concurrent.futures, gzip, hashlib, mmap, multiprocessing, random, re, select
        import shutil, sqlite3, subprocess, tempfile, threading, zlib
        done = []
        t = threading.Thread(target=lambda: done.append(1)); t.start(); t.join(); assert done
        assert subprocess.run(["/bin/sh", "-c", "echo hi | tr a-z A-Z"], capture_output=True, text=True).stdout == "HI\n"
        with multiprocessing.get_context("fork").Pool(2) as pool:
            assert pool.map(abs, [-1, -2, -3]) == [1, 2, 3]
        with concurrent.futures.ThreadPoolExecutor(2) as ex:
            assert list(ex.map(len, ["a", "bb"])) == [1, 2]
        async def nap():
            await asyncio.sleep(0.01)
            proc = await asyncio.create_subprocess_exec("/bin/echo", "x", stdout=asyncio.subprocess.PIPE)
            return (await proc.communicate())[0]
        assert asyncio.run(nap()) == b"x\n"
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.txt")
            open(p, "w").write("hello" * 1000)
            shutil.copy2(p, p + ".copy")
            assert gzip.decompress(gzip.compress(open(p + ".copy", "rb").read())) == b"hello" * 1000
            db = sqlite3.connect(os.path.join(d, "t.db"))
            db.execute("create table t (x)"); db.execute("insert into t values (1)"); db.commit()
            assert db.execute("select sum(x) from t").fetchone() == (1,)
            with open(p, "r+b") as f, mmap.mmap(f.fileno(), 0) as m:
                assert m[:5] == b"hello"
        assert re.findall(r"\d+", "a1b22") == ["1", "22"] and zlib.crc32(b"x") and hashlib.sha256(b"x").hexdigest()
        assert collections.Counter("aab").most_common(1) == [("a", 2)] and 0 <= random.random() < 1
        ep = select.epoll(); ep.close()
        import numpy
        assert float(numpy.array([1.0, 2.0, 3.0]).mean()) == 2.0 and numpy.linalg.det(numpy.eye(2)) == 1.0
        signal.signal(signal.SIGALRM, lambda *_: done.append(2)); signal.setitimer(signal.ITIMER_REAL, 0.05)
        time.sleep(0.2); assert 2 in done
    try:
        works()
        report("ordinary Python still works", True,
               "threads, subprocesses, process and thread pools, asyncio, temporary files, copying, gzip, sqlite, "
               "memory-mapped files, regular expressions, hashing, timers, numpy")
    except BaseException as e:
        import traceback
        report("ordinary Python still works", False, traceback.format_exc()[-600:])

# ---- the one way in and out: this pipe
sys.stdout.write(json.dumps({"ask": "ping from inside the box"}) + "\n")
sys.stdout.flush()
try:
    text = json.loads(sys.stdin.readline()).get("reply")
except ValueError:
    text = None
report("the pipe to the app works", text == "pong from the app",
       f"sent a question down the pipe with no network and got back: {text!r}")
sys.stdout.write(json.dumps({"done": True}) + "\n")
sys.stdout.flush()
'''


def _box_name() -> str:
    return "bonsai-box-test-" + secrets.token_hex(4)


def run(thorough: bool = False, limits: Limits = Limits(), timeout: float = 240, on_check=None) -> list[Check]:
    """Run the test program in a box and return what held. Raises DockerError if Docker cannot be used.

    `on_check`, if given, is called with each check as its result comes in, for a display that
    follows the test while it runs."""
    ok, why = lockdown.ready()
    if not ok:
        raise lockdown.DockerError(why)

    # test files on this machine, in folders Docker Desktop shares with its Linux machine by default
    token = secrets.token_hex(16)
    canaries = []
    for folder in (os.path.expanduser("~/.cache/pocket-rlm"), tempfile.gettempdir(), "/tmp"):
        try:
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"box-canary-{token[:8]}.txt")
            with open(path, "w") as f:
                f.write(token)
            canaries.append(path)
        except OSError:
            pass
    inside = []
    for c in canaries:                       # the same file under every name it could have inside
        real = os.path.realpath(c)
        inside += [c, real, "/host_mnt" + c, "/host_mnt" + real]
    cfg = {"thorough": thorough, "canaries": list(dict.fromkeys(inside)), "user": os.path.basename(os.path.expanduser("~")),
           **asdict(limits)}

    name = _box_name()
    cmd = (lockdown.run_args(name, limits, env={"BONSAI_SELFTEST": json.dumps(cfg)})
           + lockdown.python_command(INNER, "/tmp/box_selftest.py"))
    checks: list[Check] = []

    def note(check: Check) -> None:
        checks.append(check)
        if on_check:
            on_check(check)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + timeout
    finished = False
    try:
        for line in proc.stdout:
            if time.monotonic() > deadline:
                break
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            if "ask" in msg:
                proc.stdin.write(json.dumps({"reply": "pong from the app"}) + "\n")
                proc.stdin.flush()
            elif "check" in msg:
                note(Check(str(msg["check"]), bool(msg.get("ok")), str(msg.get("detail", ""))))
            elif msg.get("done"):
                finished = True
                break
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            lockdown.run(["kill", name])
            proc.wait(timeout=10)
        err = proc.stderr.read().strip()
        proc.stdout.close()
        proc.stderr.close()
        untouched = True
        for c in canaries:
            try:
                with open(c) as f:
                    untouched = untouched and f.read() == token
                os.unlink(c)
            except OSError:
                untouched = False
    if "No such image" in err or "Unable to find image" in err:
        raise lockdown.DockerError(f"The box's image is not built yet. {lockdown.SETUP_HINT}")
    note(Check("the test program ran to the end", finished and proc.returncode == 0,
               f"exit code {proc.returncode}" + (f"; it wrote to its error stream: {err[-400:]}" if err else "")))
    note(Check("test files on this machine untouched", untouched,
               f"{len(canaries)} files in the home and temporary folders still hold what was written"))
    started = [name]
    if thorough:
        runaway = _box_name()
        started.append(runaway)
        note(_stop_a_runaway(limits, runaway))
    left = lockdown.boxes_present(started)
    note(Check("nothing left behind in Docker", not left, f"test boxes still present: {len(left)}"))
    return checks


def _stop_a_runaway(limits: Limits, name: str) -> Check:
    """An endless loop inside; the app's tool against it is stopping the box from outside."""
    proc = subprocess.Popen(lockdown.run_args(name, limits) + lockdown.python_command("while True: pass", "/tmp/loop.py"),
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    running = lockdown.run(["ps", "-q", "--filter", f"name={name}"]).stdout.strip() != ""
    t0 = time.monotonic()
    lockdown.run(["kill", name])
    code = proc.wait(timeout=30)
    proc.stdin.close()
    took = time.monotonic() - t0
    left = name
    for _ in range(20):                      # removal follows the stop by a moment
        left = lockdown.run(["ps", "-aq", "--filter", f"name={name}"]).stdout.strip()
        if not left:
            break
        time.sleep(0.25)
    return Check("a runaway program can be stopped", running and not left,
                 f"an endless loop was stopped from outside in {took:.2f} s (exit code {code}) and its box was "
                 f"removed: {'yes' if not left else 'NO'}")


_passed_at = 0.0


def ensure(limits: Limits = Limits(), max_age_s: float = 600) -> None:
    """Raise GuardrailError unless the quick test passed within the last few minutes."""
    global _passed_at
    if time.monotonic() - _passed_at < max_age_s and _passed_at:
        return
    failed = [c for c in run(thorough=False, limits=limits) if not c.ok]
    if failed:
        raise GuardrailError("the box is not locked down as expected, so no model-written code was run:\n"
                             + "\n".join(f"  {c.name}: {c.detail}" for c in failed))
    _passed_at = time.monotonic()
