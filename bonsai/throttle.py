"""Keeps the machine cool while the model works.

The model server normally runs flat out for as long as a call takes, which on a laptop means a hot
case and loud fans within minutes. The throttle lets it work in short bursts with breaks between
them, and holds it still altogether while the machine is hotter than a set limit. It does this from
outside, by pausing and resuming the server process (the stop and continue signals), so nothing
about what the model reads or writes changes: only how fast.

With bursts of 1 s and a rest of 2 s per second worked, the model is busy a third of the time.
A call can also be made with no rests, and then only the temperature limit applies: the model runs
freely while the machine is cool and is held once it is not.
"""

from __future__ import annotations

import os
import signal
import threading
import time
from contextlib import contextmanager


class Throttle:
    RESUME_BELOW_C = 5.0          # after a hold, go on once the machine is this much under the limit
    RESUME_FAN_FRACTION = 0.9

    def __init__(self, pid, *, burst_s: float = 1.0, rest_ratio: float = 2.0, meter=None,
                 max_temp: float = 0.0, max_fan_rpm: float = 0.0, max_hold_s: float = 180.0, say=None,
                 kill=os.kill, sleep=time.sleep, clock=time.monotonic):
        self._pid_source = pid              # a process id, or a function giving the current one (it changes on a reload)
        self.pid = None if callable(pid) else pid
        self.burst_s = burst_s
        self.rest_ratio = rest_ratio
        self.meter = meter
        self.max_temp = max_temp
        self.max_fan_rpm = max_fan_rpm
        self.max_hold_s = max_hold_s
        self.say = say or (lambda text: None)
        self._kill, self._sleep, self._clock = kill, sleep, clock
        self._ratio = rest_ratio            # the pacing of the call in flight
        self._gone = False                  # the server process turned out not to exist any more
        self._lock = threading.Lock()
        self._busy = threading.Event()      # a model call is in flight
        self._closed = False
        self._stopped = False               # the server is being held still right now
        self._thread: threading.Thread | None = None
        self.rested_s = 0.0                 # all the time the server was held still
        self.holds = 0                      # how often it was held for heat, beyond the regular breaks
        self.hottest = 0.0

    # ------------------------------------------------------------------ for the caller

    @property
    def enabled(self) -> bool:
        """True if there is a server to pace and something to pace it by."""
        return self._can_act(self.rest_ratio, self._current_pid())

    def _current_pid(self):
        return self._pid_source() if callable(self._pid_source) else self._pid_source

    def _can_act(self, ratio: float, pid) -> bool:
        limited = bool(self.meter) and (self.max_temp > 0 or self.max_fan_rpm > 0)
        return bool(pid) and not self._gone and not self._closed and (ratio > 0 or limited)

    def start(self) -> None:
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def close(self) -> None:
        """Stop throttling and make sure the server is left running, never frozen."""
        self._closed = True
        self._busy.clear()
        self._resume()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self._resume()

    @contextmanager
    def working(self, rest_ratio: float | None = None, say=None):
        """Wrap one model call: the server is paced while the call is in flight, and running freely otherwise.

        `rest_ratio` overrides the usual pacing for this call; 0 means no rests, only the temperature limit.
        """
        ratio = self.rest_ratio if rest_ratio is None else rest_ratio
        pid = self._current_pid()
        if not self._can_act(ratio, pid):
            yield
            return
        self.pid = pid
        self._ratio = ratio
        usual_say, self.say = self.say, (say or self.say)
        self._busy.set()
        try:
            yield
        finally:
            self._busy.clear()
            self._resume()
            self.say = usual_say

    # ------------------------------------------------------------------ readings

    def temperature(self, reading: dict | None) -> float:
        """The hotter of the processor and the graphics processor, in degrees Celsius."""
        if not reading:
            return 0.0
        return max(reading.get("cpu_temp") or 0.0, reading.get("gpu_temp") or 0.0)

    def too_hot(self, reading: dict | None) -> bool:
        if not reading:
            return False
        return bool((self.max_temp and self.temperature(reading) > self.max_temp)
                    or (self.max_fan_rpm and (reading.get("fan_rpm") or 0) > self.max_fan_rpm))

    def cool_enough(self, reading: dict | None) -> bool:
        if not reading:
            return True
        return not ((self.max_temp and self.temperature(reading) > self.max_temp - self.RESUME_BELOW_C)
                    or (self.max_fan_rpm and (reading.get("fan_rpm") or 0) > self.max_fan_rpm * self.RESUME_FAN_FRACTION))

    # ------------------------------------------------------------------ the pacing itself

    def cycle(self) -> None:
        """One burst of work, then a break; and for as long as the machine is too hot, no going on."""
        self._nap(self.burst_s)                       # the server works
        ratio = self._ratio
        reading = self.meter.latest() if self.meter else None
        self.hottest = max(self.hottest, self.temperature(reading))
        if ratio <= 0 and not self.too_hot(reading):
            return                                    # no rests asked for and the machine is cool: carry on
        if not self._pause():
            return
        began = self._clock()
        try:
            if ratio > 0:
                self._nap(self.burst_s * ratio)
                reading = self.meter.latest() if self.meter else None
                self.hottest = max(self.hottest, self.temperature(reading))
            if self.too_hot(reading) and self._busy.is_set():
                self.holds += 1
                self.say(f"holding the model still to cool down ({self.temperature(reading):.0f} °C, fans "
                         f"{reading.get('fan_rpm') or 0:.0f} rpm)")
                while (self._busy.is_set() and not self._closed and self._clock() - began < self.max_hold_s
                       and not self.cool_enough(self.meter.latest())):
                    self._nap(1.0)
        finally:
            self.rested_s += self._clock() - began
            self._resume()

    def _nap(self, seconds: float) -> None:
        """Sleep in small steps, so a call that ends (or Ctrl-C) is noticed quickly."""
        end = self._clock() + seconds
        while not self._closed and self._busy.is_set():
            left = end - self._clock()
            if left <= 0:
                return
            self._sleep(min(0.2, left))

    def _pause(self) -> bool:
        with self._lock:
            if not self.pid or self._gone or self._closed or not self._busy.is_set() or self._stopped:
                return False
            try:
                self._kill(self.pid, signal.SIGSTOP)
            except (ProcessLookupError, PermissionError):
                self._gone = True
                return False
            self._stopped = True
            return True

    def _resume(self) -> None:
        with self._lock:
            if self._stopped:
                try:
                    self._kill(self.pid, signal.SIGCONT)
                except (ProcessLookupError, PermissionError):
                    pass
                self._stopped = False

    def _loop(self) -> None:
        while not self._closed:
            if not self._busy.wait(timeout=0.25):
                continue
            if self._gone:
                time.sleep(0.25)
            else:
                self.cycle()


def for_server(cfg: dict, server, meter=None, say=None) -> Throttle:
    """The throttle for a model server, set up from the [cooling] settings. `meter` gives the temperature."""
    c = cfg["cooling"]
    return Throttle(server.pid, burst_s=c["burst_seconds"], rest_ratio=c["rest"], meter=meter, max_temp=c["max_temp"],
                    max_fan_rpm=c["max_fan_rpm"], max_hold_s=c["max_hold_seconds"], say=say)
