"""Headroom check for tests that compile a small C++ fixture."""

import os
from pathlib import Path
import time


def missing_headroom(wait=180.0):
    """Return why a fixture should not be compiled now, or None.

    The load average looks back over a minute, so it still counts the tests that ran just before. Wait for it to
    fall, up to `wait` seconds. Too little memory is reported at once.
    """
    limit = 2 * (os.cpu_count() or 1)
    deadline = time.monotonic() + wait
    while True:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            memory = dict(line.split(":", 1) for line in meminfo.read_text().splitlines())
            available = int(memory["MemAvailable"].split()[0]) * 1024
            if available < 3 * 1024**3:
                return f"{available / 1024**3:.1f} GiB of memory available, 3 needed"
        load = os.getloadavg()[0]
        if load <= limit:
            return None
        if time.monotonic() >= deadline:
            return f"load average {load:.1f} after {wait:.0f} s, at most {limit} allowed"
        time.sleep(2)
