"""
nvml_joule_meter.py — Zero-dependency cross-platform NVML GPU whole-board Joule & VRAM meter.

Samples instantaneous GPU board power (`nvmlDeviceGetPowerUsage`, milliwatts) and device memory
(`nvmlDeviceGetMemoryInfo`) on a background daemon thread (default 15 ms interval) and integrates
whole-board energy consumption in Joules via the trapezoidal rule.

Works on both Windows (`nvml.dll`) and Linux (`libnvidia-ml.so.1`) via stdlib `ctypes` only.
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import Optional


class _NVMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class NVMLJouleMeter:
    """High-frequency GPU whole-board power (Joules) and peak VRAM (MiB) context manager."""

    def __init__(self, device_index: int = 0, poll_interval_s: float = 0.015):
        self.device_index = int(device_index)
        self.poll_interval_s = float(poll_interval_s)
        self._nvml = None
        self._handle = None
        self._load_library()

    def _load_library(self) -> None:
        if os.name == "nt":
            candidates = ("nvml.dll", r"C:\Windows\System32\nvml.dll")
            loader = ctypes.WinDLL
        else:
            candidates = ("libnvidia-ml.so.1", "libnvidia-ml.so")
            loader = ctypes.CDLL

        for lib_name in candidates:
            try:
                lib = loader(lib_name)
                if lib.nvmlInit_v2() == 0:
                    handle = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(self.device_index, ctypes.byref(handle)) == 0:
                        self._nvml = lib
                        self._handle = handle
                        return
            except OSError:
                continue

    @property
    def available(self) -> bool:
        return self._nvml is not None and self._handle is not None

    def read_power_w_and_vram_mib(self) -> tuple[float, int]:
        """Return `(instantaneous_board_power_watts, used_vram_mib)`."""
        if not self.available:
            return 0.0, 0
        mw = ctypes.c_uint(0)
        self._nvml.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(mw))
        mem = _NVMLMemory()
        self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem))
        return float(mw.value) / 1000.0, int(mem.used // (1024 * 1024))

    def measure(self) -> "NVMLSpan":
        """Enter a measurement span that integrates GPU board Joules and tracks peak VRAM."""
        return NVMLSpan(self)


class NVMLSpan:
    """Context manager returned by `NVMLJouleMeter.measure()`."""

    def __init__(self, meter: NVMLJouleMeter):
        self.meter = meter
        self.wall_s: float = 0.0
        self.board_J: float = 0.0
        self.peak_vram_MiB: int = 0
        self.samples: int = 0
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        self._t0: float = 0.0

    @property
    def mean_power_W(self) -> float:
        return self.board_J / self.wall_s if self.wall_s > 1e-9 else 0.0

    def _loop(self) -> None:
        t_prev = time.perf_counter()
        p_prev, vram0 = self.meter.read_power_w_and_vram_mib()
        self.peak_vram_MiB = max(self.peak_vram_MiB, vram0)
        self.samples = 1
        while not self._stop:
            time.sleep(self.meter.poll_interval_s)
            t_now = time.perf_counter()
            p_now, vram_now = self.meter.read_power_w_and_vram_mib()
            self.board_J += 0.5 * (p_prev + p_now) * (t_now - t_prev)
            self.peak_vram_MiB = max(self.peak_vram_MiB, vram_now)
            self.samples += 1
            t_prev, p_prev = t_now, p_now

    def __enter__(self) -> "NVMLSpan":
        p0, v0 = self.meter.read_power_w_and_vram_mib()
        self.peak_vram_MiB = v0
        self.board_J = 0.0
        self.samples = 0
        self._stop = False
        self._t0 = time.perf_counter()
        self._p0 = p0
        if self.meter.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.wall_s = time.perf_counter() - self._t0
        if self.meter.available and self.samples <= 1 and self.wall_s > 0.0:
            p1, v1 = self.meter.read_power_w_and_vram_mib()
            self.board_J = 0.5 * (self._p0 + p1) * self.wall_s
            self.peak_vram_MiB = max(self.peak_vram_MiB, v1)
