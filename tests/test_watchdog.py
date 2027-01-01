"""The watchdog that ends a long measurement if the machine stays too hot (measure/watchdog.py)."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "measure"))

import watchdog  # noqa: E402


def r(cpu=50.0, gpu=45.0, fan=0.0, swap=0.0, watts=10.0, pressure=30, level=1):
    return {"cpu_c": cpu, "gpu_c": gpu, "fan_rpm": fan, "watts": watts, "pressure": pressure, "swap_gb": swap,
            "memory_level": level}


class Deciding(unittest.TestCase):
    def test_a_reading_is_taken_from_the_meters_line(self):
        line = {"temp": {"cpu_temp_avg": 61.5, "gpu_temp_avg": 70.25}, "fans": [{"rpm": 1200}, {"rpm": 2400}],
                "sys_power": 23.4, "memory": {"pressure_percent": 44, "swap_usage": 1_500_000_000}}
        self.assertEqual(watchdog.reading(line, 2), {"cpu_c": 61.5, "gpu_c": 70.25, "fan_rpm": 2400, "watts": 23.4,
                                                     "pressure": 44, "swap_gb": 1.5, "memory_level": 2})
        self.assertEqual(watchdog.reading({}), {"cpu_c": 0.0, "gpu_c": 0.0, "fan_rpm": 0.0, "watts": 0.0,
                                                "pressure": 0, "swap_gb": 0.0, "memory_level": 0})
        self.assertIn(watchdog.memory_level(), (0, 1, 2, 4))              # read from this machine, whatever it says

    def test_heat_must_last_before_the_command_is_ended(self):
        limits = watchdog.Limits(max_temp=88, max_fan=4500, for_s=60, max_swap_gb=4)
        self.assertIsNone(limits.check(r(cpu=70), 0))
        self.assertIsNone(limits.check(r(cpu=95), 10))          # hot, but only just now
        self.assertIsNone(limits.check(r(cpu=95), 60))
        self.assertIsNone(limits.check(r(cpu=80), 65))          # a dip under the limit starts the count again
        self.assertIsNone(limits.check(r(gpu=91), 70))          # the GPU counts as much as the CPU
        self.assertIsNone(limits.check(r(gpu=91), 129))
        self.assertEqual(limits.check(r(gpu=91), 130), "hotter than 88 °C for 60 s (now 91 °C)")

    def test_loud_fans_and_memory_going_to_disk_end_it_too(self):
        limits = watchdog.Limits(max_temp=88, max_fan=4500, for_s=30, max_swap_gb=4)
        self.assertIsNone(limits.check(r(fan=5200, swap=2.0), 0))
        self.assertEqual(limits.check(r(fan=5100, swap=2.0), 30), "fans faster than 4500 rpm for 30 s (now 5100 rpm)")
        limits = watchdog.Limits(max_temp=88, max_fan=4500, for_s=30, max_swap_gb=4)
        self.assertIsNone(limits.check(r(swap=2.0), 0))                    # what was on disk before does not count
        self.assertIsNone(limits.check(r(swap=5.9), 5))
        self.assertEqual(limits.check(r(swap=6.5), 10),
                         "4.5 GB of memory moved to disk since the start (the limit is 4 GB)")

    def test_memory_that_macos_calls_critical_ends_it_and_a_warning_does_not(self):
        limits = watchdog.Limits(max_temp=88, max_fan=4500, for_s=60, max_swap_gb=4)
        self.assertIsNone(limits.check(r(level=2), 0))                      # a warning is common under load
        self.assertIsNone(limits.check(r(level=2), 600))
        self.assertIsNone(limits.check(r(level=4), 610))
        self.assertIsNone(limits.check(r(level=1), 640))                    # it eased: the count starts again
        self.assertIsNone(limits.check(r(level=4), 650))
        self.assertEqual(limits.check(r(level=4), 710), "macOS rated the shortage of memory as critical for 60 s")

    def test_the_summary_of_a_run(self):
        rows = [r(cpu=60, gpu=50, fan=0, watts=20, swap=1.0), r(cpu=80, gpu=85, fan=2500, watts=40, swap=1.5, pressure=55,
                                                                 level=2)]
        self.assertEqual(watchdog.summary(rows, 30.0), {
            "minutes": 1.0, "cpu_c_max": 80, "gpu_c_max": 85, "cpu_c_mean": 70.0, "fan_rpm_max": 2500,
            "minutes_fans_on": 0.5, "minutes_above_75c": 0.5, "watts_mean": 30.0, "watt_hours": 0.5,
            "memory_pressure_max": 55, "memory_level_worst": "warning", "swap_growth_gb": 0.5})
        self.assertEqual(watchdog.summary([], 5.0), {})


FAKE_METER = '''\
#!/usr/bin/env python3
import json, os, sys, time
interval = int(sys.argv[sys.argv.index("-i") + 1]) / 1000
while True:
    print(json.dumps({"temp": {"cpu_temp_avg": float(os.environ["FAKE_TEMP"]), "gpu_temp_avg": 40.0},
                      "fans": [{"rpm": 0}], "sys_power": 12.0, "memory": {"pressure_percent": 30, "swap_usage": 0}}),
          flush=True)
    time.sleep(interval)
'''


class WholeRun(unittest.TestCase):
    """The real program as a separate process, with a stand-in for macmon that reports a chosen temperature."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        meter = os.path.join(self.tmp.name, "macmon")
        with open(meter, "w") as f:
            f.write(FAKE_METER)
        os.chmod(meter, os.stat(meter).st_mode | stat.S_IEXEC)

    def watch(self, temp: float, code: str, *options: str) -> tuple[subprocess.CompletedProcess, dict]:
        log = os.path.join(self.tmp.name, "heat.csv")
        env = dict(os.environ, PATH=self.tmp.name + os.pathsep + os.environ["PATH"], FAKE_TEMP=str(temp))
        done = subprocess.run([sys.executable, os.path.join(ROOT, "measure", "watchdog.py"), "--interval", "0.2",
                               "--log", log, *options, "--", sys.executable, "-c", textwrap.dedent(code)],
                              capture_output=True, text=True, env=env, timeout=120)
        with open(log[:-4] + ".json") as f:
            return done, json.load(f)

    def test_a_cool_run_is_left_alone_and_its_exit_code_passed_on(self):
        done, record = self.watch(55, "import sys, time; time.sleep(1.2); print('finished'); sys.exit(7)")
        self.assertEqual(done.returncode, 7, done.stdout + done.stderr)
        self.assertIn("finished", done.stdout)
        self.assertEqual((record["ended_by_watchdog"], record["exit_code"], record["cpu_c_max"]), (None, 7, 55.0))
        with open(os.path.join(self.tmp.name, "heat.csv")) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0], "time,minutes,cpu_c,gpu_c,fan_rpm,watts,memory_pressure,swap_gb,memory_level")
        # the heading and at least one reading. How many more there are in 1.2 s depends on how busy the
        # machine is: with a load of 5 this test saw one reading, on a quiet machine it sees five or six
        self.assertGreaterEqual(len(lines), 2)

    def test_a_hot_run_is_stopped_the_way_ctrl_c_would_stop_it(self):
        marker = os.path.join(self.tmp.name, "saved")
        started = time.monotonic()
        done, record = self.watch(95, f"""
            import sys, time
            try:
                time.sleep(60)
            except KeyboardInterrupt:
                open({marker!r}, "w").write("saved what there was")
                sys.exit(130)
            """, "--max-temp", "88", "--for", "0.5")
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertLess(time.monotonic() - started, 30)
        self.assertTrue(os.path.exists(marker))                           # the command got to save its work
        self.assertEqual(record["exit_code"], 130)
        self.assertIn("hotter than 88 °C for 0.5 s", record["ended_by_watchdog"])
        self.assertIn("ENDING THE COMMAND", done.stdout)

    def test_a_model_server_the_command_leaves_behind_is_ended_even_when_paused(self):
        server = os.path.join(self.tmp.name, "llama-server")              # a stand-in with the real one's name
        os.symlink("/bin/sleep", server)
        pid_file = os.path.join(self.tmp.name, "pid")
        done, record = self.watch(50, f"""
            import os, signal, subprocess, time
            p = subprocess.Popen([{server!r}, "300"], start_new_session=True)
            os.kill(p.pid, signal.SIGSTOP)                                # as the throttle leaves it between bursts
            open({pid_file!r}, "w").write(str(p.pid))
            time.sleep(1.5)                                               # then the command ends without stopping it
            """)
        with open(pid_file) as f:
            pid = int(f.read())
        self.addCleanup(lambda: subprocess.run(["kill", "-9", str(pid)], capture_output=True))
        self.assertEqual((done.returncode, record["servers_ended"]), (0, 1), done.stdout + done.stderr)
        self.assertFalse(watchdog.still_running_as(pid, "llama-server"))

    def test_only_the_commands_own_servers_are_looked_for(self):
        other = os.path.join(self.tmp.name, "llama-server")
        os.symlink("/bin/sleep", other)
        mine = subprocess.Popen([other, "300"])                           # someone else's: started by this test
        self.addCleanup(lambda: (mine.kill(), mine.wait()))
        self.assertEqual(watchdog.started_by(os.getpid()), {mine.pid: "llama-server"})
        self.assertEqual(watchdog.started_by(mine.pid), {})
        done, record = self.watch(50, "import time; time.sleep(1.0)")
        self.assertEqual((done.returncode, record["servers_ended"]), (0, 0))
        self.assertIsNone(mine.poll())                                    # still running: it was not the command's


class Usage(unittest.TestCase):
    def test_it_needs_a_command(self):
        done = subprocess.run([sys.executable, os.path.join(ROOT, "measure", "watchdog.py"), "--max-temp", "80"],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 2)
        self.assertIn("Usage:", done.stdout)


if __name__ == "__main__":
    unittest.main()
