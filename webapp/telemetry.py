"""What the server measures about itself: speed, memory, queue and errors.

Not upstream. Every prediction leaves one record here. The same record goes to
three places: the log file (logs/cropscope.log), the JSON at /api/telemetry, and
the small live page at /telemetry.

Nothing here is estimated. Times come from time.perf_counter, graphics memory
from PyTorch's own counters, and process memory from /proc.
"""

import logging
import os
import threading
import time
from collections import deque
from logging.handlers import RotatingFileHandler

import torch

LOG = logging.getLogger("cropscope")

# Only the last few hundred requests are kept in memory. The log file has the rest.
KEEP = 500


def setup_logging(folder):
    """Log to the terminal and to a file that never grows past ~3 MB."""
    if LOG.handlers:
        return
    LOG.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    LOG.addHandler(console)
    try:
        os.makedirs(folder, exist_ok=True)
        handler = RotatingFileHandler(
            os.path.join(folder, "cropscope.log"),
            maxBytes=1_000_000,
            backupCount=2,
            encoding="utf-8",
        )
        handler.setFormatter(fmt)
        LOG.addHandler(handler)
    except OSError as exc:
        # A read-only disk must not stop the viewer from starting.
        LOG.warning("no log file: %s", exc)


def process_memory_mb():
    """Memory this process holds right now, in MB (Linux only, else None)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def gpu_peak_mb():
    """Most graphics memory our tensors used since the last reset, in MB."""
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1e6, 1)


def reset_gpu_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def percentile(values, q):
    """Nearest-rank percentile: the value that q% of the list does not exceed."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))  # ceiling division
    return ordered[int(rank) - 1]


class Telemetry:
    def __init__(self):
        self._lock = threading.Lock()
        self.records = deque(maxlen=KEEP)
        self.started = time.time()
        self.total = 0
        self.errors = 0
        self.waiting = 0
        self.max_waiting = 0

    def enter_queue(self):
        with self._lock:
            self.waiting += 1
            self.max_waiting = max(self.max_waiting, self.waiting)

    def leave_queue(self):
        with self._lock:
            self.waiting -= 1

    def add(self, sample, status, wait_s, run_s, gpu_mb=None, n_dates=None):
        record = {
            "time": time.strftime("%H:%M:%S"),
            "sample": sample,
            "status": status,
            "wait_ms": round(wait_s * 1000),
            "run_ms": round(run_s * 1000),
            "gpu_mb": gpu_mb,
            "ram_mb": process_memory_mb(),
            "n_dates": n_dates,
        }
        with self._lock:
            self.records.append(record)
            self.total += 1
            if status >= 400:
                self.errors += 1
        level = logging.INFO if status < 400 else logging.WARNING
        LOG.log(
            level,
            "predict sample=%s status=%d wait_ms=%d run_ms=%d gpu_mb=%s ram_mb=%s",
            sample, status, record["wait_ms"], record["run_ms"], gpu_mb, record["ram_mb"],
        )
        return record

    def summary(self):
        with self._lock:
            records = list(self.records)
            total, errors = self.total, self.errors
            waiting, max_waiting = self.waiting, self.max_waiting
        ok = [r for r in records if r["status"] < 400]
        runs = [r["run_ms"] for r in ok]
        waits = [r["wait_ms"] for r in ok]
        gpu = [r["gpu_mb"] for r in ok if r["gpu_mb"] is not None]
        return {
            "uptime_s": round(time.time() - self.started),
            "requests": total,
            "errors": errors,
            "waiting_now": waiting,
            "waiting_most": max_waiting,
            "run_ms": {
                "median": percentile(runs, 50),
                "p95": percentile(runs, 95),
                "max": max(runs) if runs else None,
            },
            "wait_ms": {
                "median": percentile(waits, 50),
                "p95": percentile(waits, 95),
                "max": max(waits) if waits else None,
            },
            "gpu_peak_mb": max(gpu) if gpu else None,
            "ram_mb": process_memory_mb(),
            "recent": records[-40:],
        }
