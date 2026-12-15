"""RunController: play / pause / stop from TWO sources, checked once per batch.

1. Keyboard (Windows msvcrt, only when stdin is a real console):
     P = toggle pause/resume   S = save checkpoint + exit   + / - = raise / lower limits
2. File: runtime/control.json  {"command": "run"|"pause"|"stop", "cpu_hard": 85, "ram_hard": 85, ...}
   written by `python control.py pause|resume|stop|status|limits`.
The trainer writes runtime/status.json every batch so `control.py status` can read it.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

LIMIT_KEYS = ("cpu_soft", "cpu_hard", "ram_soft", "ram_hard", "vram_soft_gb", "vram_hard_gb")


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class RunController:
    def __init__(self, runtime_dir: Path, governor=None, keyboard: bool = True):
        self.dir = Path(runtime_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.control = self.dir / "control.json"
        self.status = self.dir / "status.json"
        self.gov = governor
        self.paused = False
        self.stop_requested = False
        self.save_requested = False      # pause edge -> trainer saves a checkpoint
        self._mtime = 0.0
        self._last_limits: dict = {}
        self.kb = None
        if keyboard and sys.platform == "win32":
            try:
                import msvcrt
                if sys.stdin is not None and sys.stdin.isatty():
                    self.kb = msvcrt
            except Exception:  # noqa: BLE001
                self.kb = None
        # a fresh run starts in "run" state; a stale "stop" must not kill it instantly
        write_json_atomic(self.control, {"command": "run"})
        self._mtime = self.control.stat().st_mtime

    # ------------------------------------------------------------------ inputs
    def _keys(self):
        if not self.kb:
            return
        while self.kb.kbhit():
            ch = self.kb.getwch().lower()
            if ch == "p":
                self._set_paused(not self.paused, "key")
            elif ch == "s":
                self.stop_requested = True
            elif ch in "+=" and self.gov:
                self.gov.adjust_limits(+1)
            elif ch in "-_" and self.gov:
                self.gov.adjust_limits(-1)

    def _file(self):
        try:
            mt = self.control.stat().st_mtime
        except FileNotFoundError:
            return
        if mt == self._mtime:
            return
        self._mtime = mt
        try:
            cmd = json.loads(self.control.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - half-written file; retry next batch
            self._mtime = 0.0
            return
        c = str(cmd.get("command", "run")).lower()
        if c == "pause":
            self._set_paused(True, "file")
        elif c in ("run", "resume"):
            self._set_paused(False, "file")
        elif c == "stop":
            self.stop_requested = True
        lim = {k: cmd[k] for k in LIMIT_KEYS if k in cmd}
        if lim and lim != self._last_limits and self.gov:
            self.gov.update_limits(**lim)
            self._last_limits = lim

    def _set_paused(self, p: bool, src: str):
        if p and not self.paused:
            self.save_requested = True
        self.paused = p
        if self.gov:
            self.gov.set_paused(p)

    def poll(self):
        self._keys()
        self._file()

    # ------------------------------------------------------------------ trainer API
    def take_save_request(self) -> bool:
        r, self.save_requested = self.save_requested, False
        return r

    def wait_while_paused(self, on_tick=None, tick_s: float = 0.5):
        """Block while paused (still honours stop). on_tick() refreshes the dashboard."""
        while self.paused and not self.stop_requested:
            time.sleep(tick_s)
            self.poll()
            if on_tick:
                on_tick()

    def write_status(self, info: dict):
        try:
            write_json_atomic(self.status, {**info, "paused": self.paused, "time": time.time()})
        except Exception:  # noqa: BLE001
            pass
