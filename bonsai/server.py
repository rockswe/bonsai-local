"""Starts and stops the llama.cpp server that holds the model."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from . import config
from .client import Client


class ServerStartError(RuntimeError):
    pass


def base_url(cfg: dict) -> str:
    return f"http://{cfg['server']['host']}:{cfg['server']['port']}"


def adapter_file(cfg: dict) -> str | None:
    """The trained adapter named in the config, if the file is there."""
    path = cfg["model"].get("adapter")
    return path if path and os.path.exists(path) else None


def abliterated_file(cfg: dict) -> str | None:
    """The second model file named in the config (the model with its refusals taken out), if the file is there."""
    path = cfg["model"].get("abliterated")
    return path if path and os.path.exists(path) else None


def adapter_at_start(cfg: dict, asked: bool | None = None, abliterated: bool = False) -> tuple[bool, str | None]:
    """Whether a chat starts with the trained adapter, and a line to show if what was asked for cannot be.

    `asked` is what the command line said: True (--adapter), False (--plain), or None, and then the
    config decides (`[chat] adapter`, on since 2026-12-13). The adapter was trained for the first
    model, so it is off with the other. A missing file is only spoken of when the adapter was
    asked for by name: by default the chat then starts with the model as it was downloaded."""
    there = adapter_file(cfg) is not None
    if asked and not there:
        return False, (f"no adapter file at {cfg['model'].get('adapter') or '(not set in the config)'}; "
                       "using the plain model")
    wanted = bool(cfg.get("chat", {}).get("adapter")) if asked is None else bool(asked)
    return wanted and there and not abliterated, None


def adapter_note(path: str | None) -> dict:
    """What the note file beside an adapter says about how it was trained ({} without one).

    The note has the adapter's name with `.json` in place of `.gguf`. Training writes it
    (train/modal_app.py::adapter_gguf); its "history" entry names the prompt layout the adapter needs.
    """
    if not path:
        return {}
    try:
        note = json.loads(Path(path).with_suffix(".json").read_text())
    except (OSError, ValueError):
        return {}
    return note if isinstance(note, dict) else {}


def command(cfg: dict, adapter: str | None = None, model: str | None = None) -> list[str]:
    """The line that starts the model server. `model` names another model file than the config's first."""
    s = cfg["server"]
    binary = shutil.which("llama-server")
    if not binary:
        raise ServerStartError("llama-server is not on PATH. Install it with: brew install llama.cpp")
    args = [
        binary, "-m", model or cfg["model"]["path"],
        "-c", str(s["context"]), "-ngl", "99", "-np", "1",
        "--host", s["host"], "--port", str(s["port"]),
        "--ctx-checkpoints", str(s["checkpoints"]),
        "--cache-ram", str(s["cache_ram_mb"]),
        "--sleep-idle-seconds", str(s["sleep_idle_seconds"]),
        "--no-webui",
    ]
    if s.get("drafting") and s["drafting"] != "none":
        args += ["--spec-type", s["drafting"]]
    if s.get("slot_save_path"):
        # the folder a slot can be written to and read back from (see bonsai/readings.py); the chat's server gets one
        args += ["--slot-save-path", str(s["slot_save_path"])]
    if adapter:
        args += ["--lora", adapter]
    args += [str(a) for a in s.get("extra_args", [])]
    return args


class Server:
    """Owns the server process if this program started it; otherwise just uses the running one."""

    def __init__(self, cfg: dict, name: str = "server", adapter_on: bool = False):
        self.cfg = cfg
        self.name = name                     # names the log and process-id files, one pair per server
        self.adapter_on = adapter_on         # load the trained adapter on top of the model
        self.abliterated = False             # run the second model file (see abliterated_file) in place of the first
        self.client = Client(base_url(cfg))
        self.process: subprocess.Popen | None = None
        self.started_here = False

    def adapter(self) -> str | None:
        """The adapter file this server should be running with, or None for the plain model."""
        return adapter_file(self.cfg) if self.adapter_on else None

    def model_path(self) -> str:
        """The model file this server should be running."""
        return (abliterated_file(self.cfg) if self.abliterated else None) or self.cfg["model"]["path"]

    def set_model(self, abliterated: bool, on_wait=None) -> None:
        """Reload with the other model file: the abliterated one, or the config's first again.

        The adapter was trained for the first model, so it goes off with the switch to the other.
        As with the adapter, the server is restarted, so nothing one model had cached reaches the other."""
        if abliterated and not abliterated_file(self.cfg):
            raise ServerStartError(f"no model file at {self.cfg['model'].get('abliterated') or '(not set in the config)'}")
        self.abliterated = abliterated
        if abliterated:
            self.adapter_on = False
        if self.client.healthy():
            if self._model_matches() and self._adapter_matches():
                return
            if self.started_here:
                self.stop()
            else:
                self._replace_other()
        self.ensure(on_wait=on_wait)

    def _model_matches(self) -> bool:
        """True if the running server holds the model file this session wants (or does not say which it holds)."""
        try:
            running = os.path.basename(str(self.client.props().get("model_path", "")))
        except Exception:  # noqa: BLE001
            return True
        return not running or running == os.path.basename(self.model_path())

    def set_adapter(self, on: bool, on_wait=None) -> None:
        """Reload the model with or without the trained adapter (a few seconds once the file is in memory).

        The server is restarted rather than switched in place, so nothing it had cached under the
        other setting can leak into later replies.
        """
        if on and not adapter_file(self.cfg):
            raise ServerStartError(f"no adapter file at {self.cfg['model'].get('adapter') or '(not set in the config)'}")
        self.adapter_on = on
        if self.client.healthy() and self._adapter_matches():
            return
        self.stop()
        self.ensure(on_wait=on_wait)

    def _adapter_matches(self) -> bool:
        """True if the running server has exactly the adapter this session wants: ours, or none."""
        wanted = self.adapter()
        try:
            active = [a for a in self.client.adapters() if (a.get("scale") or 0) > 0]
        except Exception:  # noqa: BLE001 - an old or odd server: assume it runs the plain model
            active = []
        if not wanted:
            return not active
        return [os.path.basename(str(a.get("path", ""))) for a in active] == [os.path.basename(wanted)]

    def _replace_other(self) -> None:
        """Stop a server this session did not start (left by an earlier run) so the right one can start."""
        stop_recorded_server(self.name)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if not self.client.healthy():
                return
            time.sleep(0.3)
        running = ("another model file" if not self._model_matches()
                   else f"{'without' if self.adapter_on else 'with'} the trained adapter")
        raise ServerStartError(
            f"a model server on port {self.cfg['server']['port']} is running {running} and could not be replaced; "
            "stop it and try again")

    def ensure(self, on_wait=None, timeout: float = 180.0) -> bool:
        """Make sure a server with the configured model is answering. Returns True if started here."""
        if self.client.healthy():
            self._check_model()
            if self._adapter_matches():
                return False
            if self.started_here:
                self.stop()
            else:
                self._replace_other()
        elif not self.started_here and recorded_pid(self.name):
            # a server from an earlier run that no longer answers (for instance left paused): clear it away
            stop_recorded_server(self.name)
            time.sleep(1.0)
        model = Path(self.model_path())
        if not model.exists():
            raise ServerStartError(f"model file not found: {model}")
        log_path = config.server_log_path(self.name)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "w")
        # its own session, so Ctrl-C in the terminal interrupts a reply without killing the server
        self.process = subprocess.Popen(command(self.cfg, self.adapter(), self.model_path()), stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
        self.started_here = True
        config.server_pid_path(self.name).write_text(str(self.process.pid))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.client.healthy():
                return True
            if self.process.poll() is not None:
                tail = "".join(open(log_path).readlines()[-12:])
                self._forget()
                raise ServerStartError(f"llama-server exited while starting. Last lines of {log_path}:\n{tail}")
            if on_wait:
                on_wait()
            time.sleep(0.5)
        self.stop()
        raise ServerStartError(f"llama-server did not become ready within {timeout:.0f} s; see {log_path}")

    def _check_model(self) -> None:
        try:
            running = os.path.basename(str(self.client.props().get("model_path", "")))
        except Exception:  # noqa: BLE001
            return
        wanted = os.path.basename(self.model_path())
        if running and running != wanted:
            raise ServerStartError(
                f"a server on port {self.cfg['server']['port']} is already running a different model "
                f"({running}); stop it or change the port in {config.config_path()}")

    def pid(self) -> int | None:
        """The model server's process id, if this session started it or an earlier one recorded it."""
        if self.process and self.process.poll() is None:
            return self.process.pid
        return recorded_pid(self.name)

    def stop(self) -> None:
        if not (self.started_here and self.process):
            return
        if self.process.poll() is None:
            _wake(self.process.pid)              # a paused process would not notice being asked to stop
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self._forget()

    def _forget(self) -> None:
        self.process = None
        self.started_here = False
        try:
            config.server_pid_path(self.name).unlink()
        except FileNotFoundError:
            pass


def _wake(pid: int) -> None:
    """Let a process that the throttle paused run again (harmless if it was not paused)."""
    try:
        os.kill(pid, signal.SIGCONT)
    except (ProcessLookupError, PermissionError):
        pass


def recorded_pid(name: str = "server") -> int | None:
    """The process id an earlier run recorded for this server, if that process is still a llama-server."""
    path = config.server_pid_path(name)
    try:
        pid = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    # the id may have been reused by some other program since
    command = subprocess.run(["ps", "-p", str(pid), "-o", "comm="], capture_output=True, text=True).stdout.strip()
    return pid if "llama-server" in command else None


def model_servers(besides: int | None = None) -> list[int]:
    """The llama-servers on this machine that hold a model to write with, held still to cool down or not, other
    than `besides`. There is room for one copy of the model in memory, and a second one stops whatever runs on
    the first with an error, so all that loads the model asks this first: the chat (the window and the
    terminal), `bonsai ask` and `bonsai code`, and the measurements that start a server of their own. They
    are found by their process, whichever port or data folder they use. A server of the small embedding model
    (`--embedding`, bonsai/finder.py) runs beside a run's model and is not counted."""
    listed = subprocess.run(["ps", "-Aww", "-o", "pid=,args="], capture_output=True, text=True).stdout
    found = []
    for line in listed.splitlines():
        pid, _, args = line.strip().partition(" ")
        words = args.split()
        if (pid.isdigit() and int(pid) != besides and words and os.path.basename(words[0]) == "llama-server"
                and "--embedding" not in words):
            found.append(int(pid))
    return found


def held_elsewhere(pids: list[int]) -> str:
    """What is said where the model would be loaded while another model server has it (see model_servers)."""
    return (f"Another model server is running (process {', '.join(map(str, pids))}): a run, the chat or a test of "
            "bonsai has the model loaded, and there is room for one copy of it in memory. Wait until that one has "
            "ended. If no other bonsai is open, one that crashed left it behind, and this stops it: "
            f"bin/bonsai --stop-server, or else kill -9 {' '.join(map(str, pids))}")


def stop_recorded_server(name: str = "server") -> str:
    """Stop a server left behind by an earlier run, using the recorded process id."""
    path = config.server_pid_path(name)
    if not path.exists():
        return "no recorded server"
    try:
        recorded = int(path.read_text().strip())
    except ValueError:
        path.unlink()
        return "the recorded process id was unreadable; removed it"
    pid = recorded_pid(name)
    path.unlink()
    if pid is None:
        return f"process {recorded} is no longer a llama-server; nothing stopped"
    try:
        _wake(pid)
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return f"process {pid} had already exited"
    return f"stopped llama-server (process {pid})"
