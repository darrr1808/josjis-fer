"""ResourceGovernor: background thread (poll every 2 s) reading CPU %, RAM, and this process's
dedicated GPU memory (Windows PDH counter `\\GPU Process Memory(pid_<PID>_*)\\Dedicated Usage`),
then deciding sleep_s / chunk_size / process priority / throttle mode.

Modes: TURBO (below soft) | BALANCED (pressure < 0.5) | THROTTLED (pressure >= 0.5)
       | COOLDOWN (above hard, or caught OOM) | PAUSED (set by RunController)
pressure = max over metrics of (value - soft) / (hard - soft), clipped to [0, 1].
"""
from __future__ import annotations

import ctypes
import gc
import os
import sys
import threading
import time
from ctypes import wintypes

import psutil

PDH_FMT_DOUBLE = 0x00000200
PDH_MORE_DATA = 0x800007D2


class _FmtValue(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _FmtItem(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _FmtValue)]


class GpuMemProbe:
    """Per-process dedicated GPU memory via PDH. `read()` returns GB or None (never raises)."""

    def __init__(self, pid: int | None = None):
        self.pid = pid or os.getpid()
        self.ok = False
        self.source = "unavailable"
        if sys.platform != "win32":
            return
        try:
            self.pdh = ctypes.WinDLL("pdh.dll")
            self.q, self.c = wintypes.HANDLE(), wintypes.HANDLE()
            if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.q)) != 0:
                return
            path = r"\GPU Process Memory(*)\Dedicated Usage"
            if self.pdh.PdhAddEnglishCounterW(self.q, path, 0, ctypes.byref(self.c)) != 0:
                return
            self.pdh.PdhCollectQueryData(self.q)
            self.ok = True
            self.source = "PDH GPU Process Memory"
        except Exception:  # noqa: BLE001
            self.ok = False

    def read(self) -> float | None:
        if not self.ok:
            return None
        try:
            if self.pdh.PdhCollectQueryData(self.q) != 0:
                return None
            size, count = wintypes.DWORD(0), wintypes.DWORD(0)
            r = self.pdh.PdhGetFormattedCounterArrayW(self.c, PDH_FMT_DOUBLE, ctypes.byref(size),
                                                      ctypes.byref(count), None)
            if (r & 0xFFFFFFFF) != PDH_MORE_DATA or size.value == 0:
                return None
            buf = ctypes.create_string_buffer(size.value)
            r = self.pdh.PdhGetFormattedCounterArrayW(self.c, PDH_FMT_DOUBLE, ctypes.byref(size),
                                                      ctypes.byref(count), buf)
            if r != 0:
                return None
            items = ctypes.cast(buf, ctypes.POINTER(_FmtItem))
            tag = f"pid_{self.pid}_"
            total = 0.0
            for i in range(count.value):
                if items[i].szName and items[i].szName.startswith(tag):
                    total += items[i].FmtValue.doubleValue
            return total / 1e9
        except Exception:  # noqa: BLE001
            return None


class ResourceGovernor:
    def __init__(self, rc: dict, batch_size: int):
        self.rc = dict(rc)
        self.batch_size = batch_size
        self.proc = psutil.Process()
        self.gpu = GpuMemProbe()
        self.lock = threading.Lock()
        self.mode = "TURBO"
        self.sleep_s = 0.0
        self.chunk_size = batch_size
        self.cpu = self.ram_pct = self.ram_gb = self.rss_gb = 0.0
        self.vram_gb: float | None = None
        self.ram_total_gb = psutil.virtual_memory().total / 1e9
        self.pressure = 0.0
        self.cooldown_request = False
        self.calm_since = time.time()
        self.paused = False
        self.polls = 0
        self.step_time_s = 0.0
        self._stop = threading.Event()
        self._prio_low = False
        psutil.cpu_percent(None)
        self.thread = threading.Thread(target=self._loop, daemon=True, name="ResourceGovernor")

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self._poll()
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._set_priority(low=False)

    def _loop(self):
        while not self._stop.wait(self.rc["poll_s"]):
            try:
                self._poll()
            except Exception as e:  # noqa: BLE001 - monitor must never crash training
                print(f"[governor] poll error: {e}")

    # ------------------------------------------------------------------ policy
    def _set_priority(self, low: bool):
        if low == self._prio_low or sys.platform != "win32":
            return
        try:
            self.proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if low else psutil.NORMAL_PRIORITY_CLASS)
            self._prio_low = low
        except Exception:  # noqa: BLE001
            pass

    def _poll(self):
        cpu = psutil.cpu_percent(None)
        vm = psutil.virtual_memory()
        rss = self.proc.memory_info().rss / 1e9
        vram = self.gpu.read()
        rc = self.rc
        terms = [(cpu - rc["cpu_soft"]) / max(1e-6, rc["cpu_hard"] - rc["cpu_soft"]),
                 (vm.percent - rc["ram_soft"]) / max(1e-6, rc["ram_hard"] - rc["ram_soft"])]
        vram_p = None
        if vram is not None:
            vram_p = (vram - rc["vram_soft_gb"]) / max(1e-6, rc["vram_hard_gb"] - rc["vram_soft_gb"])
            terms.append(vram_p)
        raw = max(terms)
        hard = cpu >= rc["cpu_hard"] or vm.percent >= rc["ram_hard"] or \
            (vram is not None and vram >= rc["vram_hard_gb"])
        now = time.time()
        with self.lock:
            self.cpu, self.ram_pct, self.ram_gb, self.rss_gb, self.vram_gb = cpu, vm.percent, vm.used / 1e9, rss, vram
            self.polls += 1
            p = min(1.0, max(0.0, raw))
            self.pressure = p
            if self.paused:
                self.mode = "PAUSED"
                return
            if hard:
                self.cooldown_request = True
                self.calm_since = now
                self.mode = "COOLDOWN"
                self._set_priority(low=True)
            elif raw > 0:
                self.calm_since = now
                target = rc["sleep_min_s"] + p * (rc["sleep_max_s"] - rc["sleep_min_s"])
                self.sleep_s = max(self.sleep_s, target) if self.mode == "COOLDOWN" else target
                self.mode = "THROTTLED" if p >= 0.5 else "BALANCED"
                if p >= 0.5 and rc.get("halve_chunk_on_throttle") and (vram_p is None or vram_p >= 0.5 or p == vram_p):
                    self.chunk_size = max(rc["min_chunk"], min(self.chunk_size, self.batch_size // 2))
                self._set_priority(low=True)
            else:  # below soft limits
                if now - self.calm_since >= rc["recovery_s"]:
                    self.calm_since = now  # step up once per recovery window
                    self.sleep_s = 0.0 if self.sleep_s < 0.02 else self.sleep_s * 0.5
                    self.chunk_size = min(self.batch_size, self.chunk_size * 2)
                if self.sleep_s == 0.0 and self.chunk_size == self.batch_size:
                    self.mode = "TURBO"
                    self._set_priority(low=False)
                elif self.mode == "COOLDOWN":
                    self.mode = "BALANCED"

    # ------------------------------------------------------------------ trainer hooks
    def take_cooldown(self) -> bool:
        with self.lock:
            req, self.cooldown_request = self.cooldown_request, False
        return req

    def do_cooldown(self, reason: str = "hard-limit"):
        """Pause, collect garbage, halve chunk (>= min_chunk). Called from the training thread."""
        with self.lock:
            self.mode = "COOLDOWN"
            self.chunk_size = max(self.rc["min_chunk"], self.chunk_size // 2)
            self.sleep_s = max(self.sleep_s, self.rc["sleep_min_s"])
            self.calm_since = time.time()
        gc.collect()
        time.sleep(self.rc["cooldown_s"])
        gc.collect()

    def on_oom(self):
        self.do_cooldown("oom")

    def set_paused(self, paused: bool):
        with self.lock:
            self.paused = paused
            if paused:
                self.mode = "PAUSED"
            else:
                self.mode = "BALANCED" if (self.sleep_s or self.chunk_size < self.batch_size) else "TURBO"

    def adjust_limits(self, direction: int):
        """[+] raises limits (more aggressive), [-] lowers them (gentler)."""
        sc, sv = self.rc["key_step_cpu"] * direction, self.rc["key_step_vram_gb"] * direction
        with self.lock:
            for k in ("cpu_soft", "cpu_hard", "ram_soft", "ram_hard"):
                self.rc[k] = float(min(99, max(10, self.rc[k] + sc)))
            for k in ("vram_soft_gb", "vram_hard_gb"):
                self.rc[k] = float(min(7.8, max(1.0, self.rc[k] + sv)))

    def update_limits(self, **kw):
        with self.lock:
            for k, v in kw.items():
                if k in self.rc and v is not None:
                    self.rc[k] = float(v)

    def snapshot(self) -> dict:
        with self.lock:
            return {"mode": self.mode, "cpu": self.cpu, "ram_pct": self.ram_pct, "ram_gb": self.ram_gb,
                    "ram_total_gb": self.ram_total_gb, "rss_gb": self.rss_gb, "vram_gb": self.vram_gb,
                    "vram_source": self.gpu.source if self.vram_gb is not None else "proxy:rss+step_time",
                    "step_time_s": self.step_time_s, "pressure": self.pressure, "sleep_s": self.sleep_s,
                    "chunk_size": self.chunk_size, "polls": self.polls,
                    "limits": {k: self.rc[k] for k in ("cpu_soft", "cpu_hard", "ram_soft", "ram_hard",
                                                       "vram_soft_gb", "vram_hard_gb")}}
