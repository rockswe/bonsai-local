"""How the box is locked down: the one place the Docker flags live.

The box is a Docker container that runs model-written code. It gets no folder of this machine, no
network, a read-only system, an account with no rights, and hard limits on memory, CPU, processes
and scratch space. The app talks to it over the container's standard input and output only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# The image is built from the Dockerfile next to this file: the official Python 3.12 image (the version
# the harness ran on), pinned to an exact build, plus numpy. Its tag is the Dockerfile's fingerprint, so a
# changed Dockerfile is never confused with an image built from the old one.
DOCKERFILE = Path(__file__).with_name("Dockerfile")
IMAGE = "bonsai-box:" + hashlib.sha256(DOCKERFILE.read_bytes()).hexdigest()[:12]
SETUP_HINT = "Build it once (about a minute, needs the internet) with: bin/bonsai --box-setup"
LABEL = "bonsai.box"
OWNER_LABEL = "bonsai.owner"
SECCOMP = Path(__file__).with_name("seccomp.json")
SCRATCH = "/work"
# What a program says before and after it has made sure of the box
CHECKING, CHECKED = "Testing the box before any model-written code runs ...", "The box is locked down."


@dataclass(frozen=True)
class Limits:
    memory_mb: int = 2048     # the container is killed above this; the worker raises MemoryError a bit earlier
    cpus: float = 2           # also the ceiling on heat from runaway code
    processes: int = 128      # processes and threads together
    scratch_mb: int = 512     # the only writable folder; held in memory, counted against memory_mb
    cpu_seconds: int = 3600   # total processor time one session may use before the kernel ends it


class DockerError(RuntimeError):
    pass


def docker() -> str:
    path = shutil.which("docker")
    if not path:
        raise DockerError("Docker is not installed (no `docker` on PATH).")
    return path


def run_args(name: str, limits: Limits = Limits(), env: dict[str, str] | None = None) -> list[str]:
    """`docker run` with every guardrail, up to but not including the image and the command.

    There is deliberately no -v, --mount, --device, --privileged, --cap-add or -p here, and no
    caller may add one: tests check the result against that list.
    """
    args = [
        docker(), "run", "--rm", "-i", "--name", name, "--label", LABEL,
        "--label", f"{OWNER_LABEL}={os.getpid()}",   # which program on this machine the box belongs to
        "--pull", "never",                        # never download anything as a side effect
        "--network", "none",                      # no network at all, not even to this machine
        "--read-only",                            # the container cannot change its own files
        "--tmpfs", f"{SCRATCH}:rw,noexec,nosuid,nodev,size={limits.scratch_mb}m,mode=1777",
        "--workdir", SCRATCH,
        "--user", "65534:65534",                  # the "nobody" account, not root
        "--cap-drop", "ALL",                      # none of root's special powers
        "--security-opt", "no-new-privileges",    # and no way to pick any up later
        "--security-opt", f"seccomp={SECCOMP}",   # a system-call filter stricter than Docker's default
        "--pids-limit", str(limits.processes),
        "--memory", f"{limits.memory_mb}m", "--memory-swap", f"{limits.memory_mb}m",
        "--cpus", f"{limits.cpus:g}",
        "--ulimit", "core=0",
        "--log-driver", "none",                   # the container's output is not kept anywhere in Docker
        "--env", f"HOME={SCRATCH}", "--env", f"TMPDIR={SCRATCH}",
    ]
    for key, value in (env or {}).items():
        args += ["--env", f"{key}={value}"]
    return args


# Flags that would open the box up. None may ever appear, in either spelling (`--flag value` or `--flag=value`).
FORBIDDEN_FLAGS = ("-v", "--volume", "--mount", "--volumes-from", "--device", "--privileged", "--cap-add",
                   "-p", "--publish", "-P", "--publish-all", "--pid", "--ipc", "--uts", "--userns", "--cgroupns",
                   "--add-host", "--net", "--gpus", "--runtime", "--group-add", "--device-cgroup-rule")
# Flag and value pairs that must all be present.
REQUIRED_FLAGS = (("--network", "none"), ("--user", "65534:65534"), ("--cap-drop", "ALL"), ("--pull", "never"),
                  ("--security-opt", "no-new-privileges"), ("--security-opt", f"seccomp={SECCOMP}"))
REQUIRED_SINGLE = ("--read-only", "--rm", "--pids-limit", "--memory", "--memory-swap", "--cpus")


def verify_flags(flags: list[str]) -> None:
    """Raise DockerError unless `flags` (everything before the image) is a locked-down command line."""
    for a in flags:
        for f in FORBIDDEN_FLAGS:
            if a == f or a.startswith(f + "="):
                raise DockerError(f"refusing to start the box: its command line contains {a!r}")
    pairs = set(zip(flags, flags[1:]))
    missing = [" ".join(p) for p in REQUIRED_FLAGS if p not in pairs] + [f for f in REQUIRED_SINGLE if f not in flags]
    if missing:
        raise DockerError(f"refusing to start the box: its command line lacks {', '.join(missing)}")
    if flags.count("--network") != 1 or flags.count("--user") != 1 or flags.count("--security-opt") != 2:
        raise DockerError("refusing to start the box: a guardrail flag is given more than once")


def python_command(source: str, filename: str) -> list[str]:
    """Run `source` in the container's Python as if it were the file `filename`, without writing it anywhere."""
    boot = ("import sys;s=sys.argv[1];del sys.argv[1:];"
            f"exec(compile(s,{filename!r},'exec'),{{'__name__':'__main__'}})")
    return [IMAGE, "python3", "-I", "-u", "-c", boot, source]


def run(args: list[str], timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run([docker(), *args], capture_output=True, text=True, timeout=timeout)


def ready() -> tuple[bool, str]:
    """(usable, what to do if not): Docker installed and running, the image present, the filter file there."""
    try:
        info = run(["info", "--format", "{{.ServerVersion}}"], timeout=15)
    except DockerError as e:
        return False, str(e)
    except subprocess.TimeoutExpired:
        return False, "Docker did not answer within 15 seconds."
    if info.returncode != 0:
        return False, "Docker is not running. Start it with: docker desktop start"
    where = endpoint()
    if not where.startswith(("unix://", "npipe://")):
        return False, (f"Docker is pointed at another machine ({where}). The box only runs on this one, "
                       "so that documents never leave it.")
    if not image_present():
        return False, f"The box's image is not built yet. {SETUP_HINT}"
    if not SECCOMP.exists():
        return False, f"The system-call filter is missing: {SECCOMP}"
    return True, ""


def endpoint() -> str:
    """Where the docker command sends its requests: a local socket, or some other machine."""
    host = os.environ.get("DOCKER_HOST")
    if host:
        return host
    r = run(["context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], timeout=15)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unix://"


def image_present() -> bool:
    if run(["image", "inspect", IMAGE]).returncode == 0:
        return True
    # Docker Desktop can answer "not found" while its Linux machine is asleep; starting a container wakes it
    woke = run(["run", "--rm", "--pull", "never", "--network", "none", IMAGE, "true"], timeout=60)
    return woke.returncode == 0


def build_image(quiet: bool = True) -> str:
    """Build the box's image from the Dockerfile. The one step that downloads anything."""
    cmd = [docker(), "build", "-t", IMAGE, "--label", LABEL + ".image", "-"]
    r = subprocess.run(cmd, input=DOCKERFILE.read_bytes(), capture_output=quiet, timeout=1800)
    if r.returncode != 0:
        tail = (r.stderr or b"").decode("utf-8", "replace")[-1500:] if quiet else ""
        raise DockerError(f"building the box's image failed.\n{tail}")
    return IMAGE


def versions() -> str:
    r = run(["info", "--format", "engine {{.ServerVersion}}, kernel {{.KernelVersion}}, {{.OperatingSystem}}"])
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def boxes_present(names: list[str], wait_s: float = 5.0) -> list[str]:
    """Which of the named boxes Docker still lists. A box that has just stopped is removed a moment
    later, so this waits a little before saying one is still there."""
    deadline = time.monotonic() + wait_s
    while True:
        listed = set(run(["ps", "-a", "--filter", f"label={LABEL}", "--format", "{{.Names}}"]).stdout.split())
        left = [n for n in names if n in listed]
        if not left or time.monotonic() >= deadline:
            return left
        time.sleep(0.25)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def remove_strays() -> int:
    """Remove boxes whose program is gone (it crashed or was killed). Returns how many.

    A box whose owner is still running belongs to a session in use, in this or another terminal, and
    is left alone.
    """
    listed = run(["ps", "-a", "--filter", f"label={LABEL}", "--format",
                  "{{.ID}} {{.Label \"" + OWNER_LABEL + "\"}}"])
    strays = []
    for line in (listed.stdout.splitlines() if listed.returncode == 0 else []):
        container, _, owner = line.strip().partition(" ")
        if container and owner.strip().isdigit() and not _alive(int(owner)):
            strays.append(container)
    if strays:
        run(["rm", "-f", *strays], timeout=60)
    return len(strays)


def folders_docker_can_reach() -> list[str] | None:
    """Folders of this Mac that Docker Desktop makes available to its Linux machine, or None if unknown.

    The box itself is given none of them. They matter only as a second line of defence: a program
    that broke out of the box would land in that Linux machine and find these folders there.
    """
    if sys.platform != "darwin":
        return None
    path = Path.home() / "Library/Group Containers/group.com.docker/settings-store.json"
    try:
        shared = json.loads(path.read_text()).get("FilesharingDirectories")
    except (OSError, ValueError):
        return None
    return [str(s) for s in shared] if isinstance(shared, list) else None


def home_is_reachable() -> bool | None:
    """True if one of those folders contains the home folder. None if it cannot be told."""
    shared = folders_docker_can_reach()
    if shared is None:
        return None
    home = os.path.realpath(Path.home())
    return any(home == os.path.realpath(s) or home.startswith(os.path.realpath(s).rstrip("/") + "/") for s in shared)
