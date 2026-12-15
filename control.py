"""Control a running train.py from any terminal (works in IDEs that do not forward keys).

  python control.py pause | resume | stop | status
  python control.py limits --cpu_hard 80 --ram_hard 80 --vram_hard_gb 6.0
"""
from __future__ import annotations

import argparse
import json
import time

from src.config import repo_path
from src.controller import LIMIT_KEYS, write_json_atomic

RUNTIME = repo_path("runtime")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["pause", "resume", "stop", "status", "limits"])
    for k in LIMIT_KEYS:
        ap.add_argument(f"--{k}", type=float, default=None)
    a = ap.parse_args()
    ctl = RUNTIME / "control.json"
    if a.command == "status":
        p = RUNTIME / "status.json"
        if not p.exists():
            print("no status yet (is train.py running?)")
            return
        s = json.loads(p.read_text(encoding="utf-8"))
        age = time.time() - s.get("time", 0)
        g = s.get("governor", {})
        print(json.dumps({"exp": s.get("exp"), "seed": s.get("seed"),
                          "epoch": s.get("epoch"), "epochs": s.get("epochs"),
                          "batch": s.get("batch"), "total_batches": s.get("total_batches"),
                          "loss": s.get("loss"), "lr": s.get("lr"), "grad_norm": s.get("grad_norm"),
                          "sps_inst": s.get("sps_inst"), "sps_roll20": s.get("sps_roll20"),
                          "step_ms": s.get("step_ms"), "data_wait_ms": s.get("data_wait_ms"),
                          "ep_eta": s.get("ep_eta"), "run_eta": s.get("run_eta"),
                          "best_val_f1": s.get("best_val_f1"), "w_geo": s.get("w_geo"),
                          "paused": s.get("paused"), "mode": g.get("mode"),
                          "cpu": g.get("cpu"), "ram_pct": g.get("ram_pct"), "ram_gb": g.get("ram_gb"),
                          "vram_gb": g.get("vram_gb"),
                          "chunk": g.get("chunk_size"), "sleep_s": g.get("sleep_s"),
                          "updated_s_ago": round(age, 1)}, indent=1))
        return
    cur = {}
    if ctl.exists():
        try:
            cur = json.loads(ctl.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cur = {}
    if a.command in ("pause", "resume", "stop"):
        cur["command"] = "run" if a.command == "resume" else a.command
    for k in LIMIT_KEYS:
        v = getattr(a, k)
        if v is not None:
            cur[k] = v
    cur.setdefault("command", "run")
    write_json_atomic(ctl, cur)
    print(f"wrote {ctl}: {cur}")


if __name__ == "__main__":
    main()
