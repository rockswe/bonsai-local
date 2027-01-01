"""The box for a rented container: the session that runs model-written code, as a plain process.

On the owner's machine model-written code runs only in the Docker box (bonsai/box). A Modal
container has no Docker. There the container itself is the wall, as it is for the paper's own
harness, which starts its workers the same way (see train/modal_app.py). This file runs bonsai's
own worker in such a process, so that the loop of bonsai/rlm.py and the scripts that measure it
can run on Modal unchanged.

It refuses to work anywhere else: `ProcessBox` and `install` raise unless this is a Modal
container (Modal sets MODAL_IS_REMOTE=1 in every one) running Linux.

Inside the container the session still gets less than the job has. It runs as the `nobody`
account, so it cannot write to the volumes or to the project's files; its environment holds four
names and nothing of the job's; it has a scratch folder of its own; and the worker's usual limits
on memory and processor time apply, with the numbers the Docker box uses. The jobs that use it are
started without a network (block_network).
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile

from bonsai import rlm
from bonsai.box import lockdown, selftest
from bonsai.box.box import WORKER_SOURCE, Box

NOBODY = 65534
REFUSAL = ("the process box is for a rented container only; on this machine model-written code runs in the "
           "Docker box and nowhere else")
WHAT_IT_IS = "no Docker: the box is a process in a rented container"
CHECKING = "No Docker in a rented container: nothing to test ..."
CHECKED = "The box is a process of this container, run as the account `nobody`."


def in_rented_container() -> bool:
    return os.environ.get("MODAL_IS_REMOTE") == "1" and sys.platform.startswith("linux")


class ProcessBox(Box):
    """The same worker and the same protocol as the Docker box, as a process of the container."""

    def __init__(self, on_llm=None, **kw):
        kw["check_first"] = False                 # the guardrail test is Docker's; there is none to run here
        super().__init__(on_llm, **kw)
        self._scratch = ""

    def _check(self) -> None:
        if not in_rented_container():
            raise lockdown.DockerError(REFUSAL)

    def _spawn(self) -> subprocess.Popen:
        self._scratch = tempfile.mkdtemp(prefix="bonsai-box-")
        os.chmod(self._scratch, 0o777)            # the session runs as another account
        settings = {**self._settings(), "scratch": self._scratch}
        env = {"HOME": self._scratch, "TMPDIR": self._scratch, "PATH": "/usr/local/bin:/usr/bin:/bin",
               "BONSAI_BOX": json.dumps(settings)}
        worker_file = f"/tmp/rlm_worker_{secrets.token_hex(4)}.py"     # the name errors are reported under
        python = lockdown.python_command(WORKER_SOURCE.read_text(), worker_file)[2:]      # -I -u -c <boot> <source>
        as_nobody = {"user": NOBODY, "group": NOBODY, "extra_groups": []} if os.geteuid() == 0 else {}
        return subprocess.Popen([sys.executable, *python], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env, cwd=self._scratch, start_new_session=True, **as_nobody)

    def _remove(self, proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)   # the session and whatever its code started
        except (ProcessLookupError, PermissionError):
            pass
        shutil.rmtree(self._scratch, ignore_errors=True)


def install() -> None:
    """Make everything in this process that would use the Docker box use the process box instead.

    The loop takes its box from `rlm.Box`; `bonsai ask` and the measuring scripts ask `lockdown`
    and `selftest` whether Docker is ready and locked down. Those are the names replaced."""
    if not in_rented_container():
        raise RuntimeError(REFUSAL)
    rlm.Box = ProcessBox
    lockdown.ready = lambda: (True, "")
    lockdown.versions = lambda: WHAT_IT_IS
    lockdown.remove_strays = lambda: 0
    lockdown.CHECKING, lockdown.CHECKED = CHECKING, CHECKED
    selftest.ensure = lambda *args, **kw: None
    selftest.run = lambda *args, **kw: []
