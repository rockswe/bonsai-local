"""Power and temperature readings from `macmon` (Apple Silicon, no sudo). Optional."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time


class EnergyMeter:
    """Keeps a short history of samples so any time window can be summed up afterwards."""

    def __init__(self, interval_ms: int = 1000, keep_seconds: float = 3600.0):
        self.interval_ms = interval_ms
        self.keep_seconds = keep_seconds
        self.samples: list[tuple[float, dict]] = []
        self.process: subprocess.Popen | None = None
        self.available = shutil.which("macmon") is not None
        self._lock = threading.Lock()

    def start(self) -> bool:
        if not self.available or self.process:
            return self.available
        self.process = subprocess.Popen(
            ["macmon", "pipe", "-i", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            text=True, start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()
        return True

    def _read(self) -> None:
        assert self.process and self.process.stdout
        for line in self.process.stdout:
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            now = time.monotonic()
            with self._lock:
                self.samples.append((now, sample))
                cutoff = now - self.keep_seconds
                while self.samples and self.samples[0][0] < cutoff:
                    self.samples.pop(0)

    def stop(self) -> None:
        if self.process:
            self.process.terminate()
            self.process = None

    @staticmethod
    def mark() -> float:
        return time.monotonic()

    def latest(self) -> dict | None:
        """The newest reading, for a live display. None until the first sample arrives."""
        with self._lock:
            if not self.samples:
                return None
            at, r = self.samples[-1]
        if time.monotonic() - at > 10:  # the monitor has stopped reporting
            return None
        fans = [f.get("rpm") or 0 for f in (r.get("fans") or [])]
        memory = r.get("memory") or {}
        temp = r.get("temp") or {}
        return {
            "system_watts": r.get("sys_power"),
            "cpu_temp": temp.get("cpu_temp_avg"),
            "gpu_temp": temp.get("gpu_temp_avg"),
            "fan_rpm": max(fans) if fans else None,
            "memory_pressure": memory.get("pressure_percent"),
            "swap_gb": (memory.get("swap_usage") or 0) / 1e9,
        }

    def window(self, start: float, end: float) -> dict | None:
        """Average system watts over [start, end], the energy that implies, and peak fan and CPU heat.

        Samples arrive once per interval, so the window is widened by one interval on each side to
        make sure a short reply still gets a reading.
        """
        pad = self.interval_ms / 1000.0
        with self._lock:
            rows = [s for (t, s) in self.samples if start - pad <= t <= end + pad]
        watts = [r["sys_power"] for r in rows if isinstance(r.get("sys_power"), (int, float))]
        if not watts:
            return None
        mean_watts = sum(watts) / len(watts)
        fans = [f.get("rpm") or 0 for r in rows for f in (r.get("fans") or [])]
        temps = [r["temp"]["cpu_temp_avg"] for r in rows
                 if isinstance(r.get("temp"), dict) and isinstance(r["temp"].get("cpu_temp_avg"), (int, float))]
        return {
            "system_watts": round(mean_watts, 2),
            "energy_j": round(mean_watts * (end - start), 1),
            "fan_rpm_max": max(fans) if fans else None,
            "cpu_temp_max": round(max(temps), 1) if temps else None,
        }
