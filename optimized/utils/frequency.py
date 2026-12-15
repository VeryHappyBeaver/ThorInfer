"""Thor frequency sampling and the shared 200 ms warmup gate; never sets clocks."""

import csv
from pathlib import Path
import threading
import time

import torch


SAMPLE_SECONDS = 0.005
MAX_GAP_NS = 20_000_000
STABLE_NS = 200_000_000
TIMEOUT_SECONDS = 20
FREQUENCY_DEVICES = {
    "gpc_hz": (
        Path("/sys/class/devfreq/gpu-gpc-0/cur_freq"),
        Path("/sys/class/devfreq/gpu-gpc-0/max_freq"),
    ),
    "emc_hz": (
        Path("/sys/class/devfreq/bwmgr/cur_freq"),
        Path("/sys/class/devfreq/bwmgr/max_freq"),
    ),
}


def resolve_target_frequencies():
    """Read steady-state GPC/EMC clock targets from active devfreq max_freq sysfs nodes."""
    return {
        key: (cur_path, int(max_path.read_text()))
        for key, (cur_path, max_path) in FREQUENCY_DEVICES.items()
    }


class FrequencyMonitor:
    """Sample clocks, gate warmup, and save the trace even when capture fails."""

    def __init__(self, output=None):
        self.output = output
        self.targets = resolve_target_frequencies()
        self.rows = []
        self.stable_since_ns = None
        self.error = None
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        if self.output is None:
            return
        writer = csv.DictWriter(self.output, fieldnames=["mono_ns", "gpc_hz", "emc_hz", "read_ns"])
        writer.writeheader()
        writer.writerows(self.rows)

    def _run(self):
        try:
            while not self.stop_event.is_set():
                started = time.monotonic_ns()
                row = {key: int(path.read_text()) for key, (path, _) in self.targets.items()}
                now = time.monotonic_ns()
                row.update(mono_ns=now, read_ns=now - started)
                with self.condition:
                    previous = self.rows[-1] if self.rows else None
                    if (any(row[key] != target for key, (_, target) in self.targets.items())
                            or row["read_ns"] >= MAX_GAP_NS):
                        self.stable_since_ns = None
                    elif (self.stable_since_ns is None or previous is None
                          or now - previous["mono_ns"] >= MAX_GAP_NS):
                        self.stable_since_ns = now
                    self.rows.append(row)
                    self.condition.notify_all()
                self.stop_event.wait(max(0, SAMPLE_SECONDS - (time.monotonic_ns() - started) / 1e9))
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def stable(self, started_ns):
        with self.condition:
            if self.error is not None:
                raise self.error
            if not self.rows or self.stable_since_ns is None:
                return False
            latest = self.rows[-1]["mono_ns"]
            return (time.monotonic_ns() - latest < MAX_GAP_NS
                    and latest - max(started_ns, self.stable_since_ns) >= STABLE_NS)

    def wait_after(self, timestamp):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error is not None or (self.rows and self.rows[-1]["mono_ns"] > timestamp),
                timeout=1,
            )
            if self.error is not None:
                raise self.error
            if not ready:
                raise RuntimeError("Missing frequency sample after measurement end")


def warmup_until_stable(fn, monitor, *, min_iterations):
    """Run the workload until this warmup observes 200 ms at both target clocks."""
    started = time.monotonic_ns()
    iterations = 0
    while True:
        fn()
        torch.cuda.synchronize()
        iterations += 1
        if time.monotonic_ns() - started >= TIMEOUT_SECONDS * 1e9:
            raise TimeoutError("Clocks did not stabilize within 20 seconds of warmup")
        if iterations >= min_iterations and monitor.stable(started):
            return iterations
