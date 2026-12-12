"""Small helpers: GPU-memory tracking that sees every allocator (torch, Warp, JAX, cuDSS), and a synchronized timer."""
import threading
import time

import torch


def device_used_mib():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


class PeakMemory:
    """Context manager: peak device memory in use (MiB, all allocators) while the block runs, sampled by a background thread; ``baseline`` is the usage when entered."""

    def __init__(self, interval=0.005):
        self.interval = interval

    def __enter__(self):
        torch.cuda.synchronize()
        self.baseline = self.peak = device_used_mib()
        self._stop = False
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def _poll(self):
        while not self._stop:
            self.peak = max(self.peak, device_used_mib())
            time.sleep(self.interval)

    def __exit__(self, *a):
        torch.cuda.synchronize()
        self._stop = True
        self._thread.join()
        self.peak = max(self.peak, device_used_mib())

    @property
    def peak_above_baseline(self):
        return self.peak - self.baseline


class Timer:
    """``with Timer() as t: ...``: wall time in seconds with the GPU synchronized immediately before and after."""

    def __enter__(self):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t0
