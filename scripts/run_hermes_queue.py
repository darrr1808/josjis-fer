"""Crash-proof sequential training & evaluation queue for UG-DSF experiments.

Usage:
  .venv\\Scripts\\python.exe scripts\\run_hermes_queue.py --resume auto
  .venv\\Scripts\\python.exe scripts\\run_hermes_queue.py --resume auto --include-tier2
  .venv\\Scripts\\python.exe scripts\\run_hermes_queue.py --resume auto --stage-a-only

Exit code rules:
  - train.py exit code 3 (`control.py stop` / Ctrl+C / SIGTERM) -> clean halt of queue, NO retry.
  - Unexpected crash exit code (!= 0 and != 3) -> up to 2 retries with 15 s cooldown.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WIB = dt.timezone(dt.timedelta(hours=7))
PY = sys.executable
STATE_PATH = ROOT / "runs" / "queue_state.json"
LOG_DIR = ROOT / "runs" / "logs"

STAGE_A = [
    ("e5_ug_dsf_v2", 42, "A", 3000),
]

STAGE_B = [
    ("e4_concat_balanced", 42, "B", 2700),
    ("e4_concat_balanced", 43, "B", 2700),
    ("e4_concat_balanced", 44, "B", 2700),
    ("e1_resnet18_darkaug", 42, "B", 2400),
    ("e1_resnet18_darkaug", 43, "B", 2400),
    ("e1_resnet18_darkaug", 44, "B", 2400),
    ("e6_resnet18_noise20", 43, "B", 2400),
    ("e6_resnet18_noise20", 44, "B", 2400),
    ("e6_ug_dsf_noise20", 43, "B", 3000),
    ("e6_ug_dsf_noise20", 44, "B", 3000),
]

STAGE_C = [
    ("e5_ug_dsf_v2", 43, "C", 3000),
    ("e5_ug_dsf_v2", 44, "C", 3000),
    ("e6_ug_dsf_v2_noise20", 42, "C", 3000),
    ("e6_ug_dsf_v2_noise20", 43, "C", 3000),
    ("e6_ug_dsf_v2_noise20", 44, "C", 3000),
]

STAGE_D = [
    ("e6_resnet18_noise10", 43, "D", 2400),
    ("e6_resnet18_noise10", 44, "D", 2400),
    ("e6_ug_dsf_noise10", 43, "D", 3000),
    ("e6_ug_dsf_noise10", 44, "D", 3000),
    ("e1_mobilenetv3_rgb", 43, "D", 3200),
    ("e1_mobilenetv3_rgb", 44, "D", 3200),
]


def now_wib() -> str:
    return dt.datetime.now(WIB).isoformat(timespec="seconds")


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def set_wake_lock(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED = 0x80000001; release = 0x80000000
        flags = 0x80000001 if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:  # noqa: BLE001
        pass


def stream_subprocess(cmd: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== {now_wib()} CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
            except UnicodeEncodeError:
                sys.stdout.write(line.encode("ascii", "replace").decode("ascii"))
                sys.stdout.flush()
            lf.write(line)
            lf.flush()
        proc.wait()
        lf.write(f"=== {now_wib()} EXIT: {proc.returncode} ===\n")
        lf.flush()
        return int(proc.returncode)


def run_e4_stream_diagnostic(run_dir: Path) -> dict | None:
    """Verify RGB stream is actively used by e4_concat_balanced on val."""
    code = f"""
import json
from pathlib import Path
import numpy as np
import torch
from src import checkpoint as ck
from src.config import repo_path
from src.data import GeoScaler, RafDataset, attach_features, load_features, make_loader, make_splits
from src.device import get_device
from src.metrics import classification_metrics
from src.models import build_model

rd = Path(r"{run_dir}")
s = ck.load(rd / "best.pt")
cfg = s["cfg"]
dev = get_device("auto", cfg.get("dml_device_name"))
model = build_model(cfg)
model.load_state_dict(s["model"])
model.to(dev.device).eval()
scaler = GeoScaler.from_state(s["scaler"])
splits = make_splits(cfg)
feats = load_features(repo_path(cfg["paths"]["features"]))
fv = attach_features(splits["val"], feats)
dl = make_loader(RafDataset(splits["val"], fv, scaler, cfg, train=False), 64)
k = cfg["model"]["num_classes"]

def eval_mode(zero_img=False, zero_geo=False):
    L, Y = [], []
    with torch.no_grad():
        for b in dl:
            img = torch.zeros_like(b["img"]) if zero_img else b["img"]
            geo = torch.zeros_like(b["geo"]) if zero_geo else b["geo"]
            m = torch.zeros_like(b["m"]) if zero_geo else b["m"]
            c = torch.zeros_like(b["c"]) if zero_geo else b["c"]
            out = model(img.to(dev.device), geo.to(dev.device), m.to(dev.device), c.to(dev.device))
            L.append(out["logits"].float().cpu().numpy())
            Y.append(b["y"].numpy())
    mt = classification_metrics(np.concatenate(L), np.concatenate(Y), k)
    return {{"val_acc": mt["acc"], "val_macro_f1": mt["macro_f1"]}}

res = {{
    "normal": eval_mode(False, False),
    "geo_zeroed": eval_mode(False, True),
    "img_zeroed": eval_mode(True, False),
}}
(rd / "stream_diagnostic.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("[e4_diag]", json.dumps(res))
"""
    r = subprocess.run([PY, "-c", code], cwd=ROOT, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout.strip(), flush=True)
    if r.returncode != 0 and r.stderr:
        print(f"[e4_diag] error: {r.stderr.strip()}", flush=True)
        return None
    p = run_dir / "stream_diagnostic.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def evaluate_stage_a_gate() -> dict:
    v2_eval_p = ROOT / "runs" / "e5_ug_dsf_v2_s42" / "eval.json"
    v1_eval_p = ROOT / "runs" / "e5_ug_dsf_s42" / "eval.json"
    e1_eval_p = ROOT / "runs" / "e1_resnet18_rgb_s42" / "eval.json"

    if not v2_eval_p.exists():
        return {"promote_v2": False, "reason": "missing runs/e5_ug_dsf_v2_s42/eval.json"}

    v2 = json.loads(v2_eval_p.read_text(encoding="utf-8"))
    v2_clean = v2["test"]["clean"]
    v2_acc = float(v2_clean["cal"]["acc"])
    v2_f1 = float(v2_clean["cal"]["macro_f1"])
    v2_ece_pre = float(v2_clean["uncal"]["ece"])
    v2_ece_post = float(v2_clean["cal"]["ece"])
    v2_ece_tb = float(v2_clean.get("cal_tb", {}).get("ece", float("nan")))
    v2_g35_f1 = float(v2["test"].get("gamma3.5", {}).get("cal", {}).get("macro_f1", float("nan")))
    v2_wgeo_clean = v2_clean.get("mean_w_geo")
    v2_wgeo_g35 = v2["test"].get("gamma3.5", {}).get("mean_w_geo")

    # Reference baselines
    v1_acc, v1_f1, v1_ece_post = 0.8481, 0.7646, 0.0480
    if v1_eval_p.exists():
        v1 = json.loads(v1_eval_p.read_text(encoding="utf-8"))
        v1_acc = float(v1["test"]["clean"]["cal"]["acc"])
        v1_f1 = float(v1["test"]["clean"]["cal"]["macro_f1"])
        v1_ece_post = float(v1["test"]["clean"]["cal"]["ece"])

    e1_acc, e1_f1 = 0.8618, 0.7871
    if e1_eval_p.exists():
        e1 = json.loads(e1_eval_p.read_text(encoding="utf-8"))
        e1_acc = float(e1["test"]["clean"]["cal"]["acc"])
        e1_f1 = float(e1["test"]["clean"]["cal"]["macro_f1"])

    cond_abs = v2_f1 >= 0.7820
    cond_rel = ((v2_f1 - v1_f1) >= 0.0100) and (v2_ece_post < v1_ece_post)
    promote = bool(cond_abs or cond_rel)

    reasons = []
    if cond_abs:
        reasons.append(f"clean Macro-F1 {v2_f1*100:.2f}% >= 78.20%")
    if cond_rel:
        reasons.append(
            f"beats v1 by +{(v2_f1 - v1_f1)*100:.2f} F1 (>= +1.00) AND improves post-TS ECE "
            f"({v2_ece_post*100:.2f}% < {v1_ece_post*100:.2f}%)"
        )
    if not reasons:
        reasons.append(
            f"clean Macro-F1 {v2_f1*100:.2f}% < 78.20% and delta vs v1 is {(v2_f1 - v1_f1)*100:+.2f} F1, "
            f"post-TS ECE {v2_ece_post*100:.2f}% vs v1 {v1_ece_post*100:.2f}%"
        )

    decision = {
        "promote_v2": promote,
        "evaluated_at": now_wib(),
        "reason": "; ".join(reasons),
        "v2_s42": {
            "acc": v2_acc, "macro_f1": v2_f1,
            "ece_pre": v2_ece_pre, "ece_post_ts": v2_ece_post, "ece_post_tb": v2_ece_tb,
            "gamma35_macro_f1": v2_g35_f1,
            "mean_w_geo_clean": v2_wgeo_clean, "mean_w_geo_gamma35": v2_wgeo_g35,
        },
        "ref_v1_s42": {"acc": v1_acc, "macro_f1": v1_f1, "ece_post_ts": v1_ece_post},
        "ref_e1_s42": {"acc": e1_acc, "macro_f1": e1_f1},
    }

    banner = [
        "",
        "=" * 78,
        f"  STAGE A PROTOTYPE GATE DECISION: PROMOTE_V2 = {promote}",
        "=" * 78,
        f"  e5_ug_dsf_v2_s42 : Acc {v2_acc*100:.2f}% | Macro-F1 {v2_f1*100:.2f}% | "
        f"ECE(TS) {v2_ece_post*100:.2f}% | ECE(T+b) {v2_ece_tb*100:.2f}% | gamma3.5 F1 {v2_g35_f1*100:.2f}%",
        f"  e5_ug_dsf_s42    : Acc {v1_acc*100:.2f}% | Macro-F1 {v1_f1*100:.2f}% | ECE(TS) {v1_ece_post*100:.2f}%",
        f"  e1_resnet18_s42  : Acc {e1_acc*100:.2f}% | Macro-F1 {e1_f1*100:.2f}%",
        f"  Rule Result      : {decision['reason']}",
        "=" * 78,
        "",
    ]
    print("\n".join(banner), flush=True)
    return decision


def run_job(job: dict, q_idx: int, q_tot: int, q_start_ts: float, rem_est_sec: float,
            resume_mode: str, state: dict) -> str:
    exp = job["exp"]
    seed = job["seed"]
    run_name = f"{exp}_s{seed}"
    rd = ROOT / "runs" / run_name
    cfg_path = ROOT / "configs" / f"{exp}.yaml"
    train_log = LOG_DIR / f"{run_name}.log"
    eval_log = LOG_DIR / f"{run_name}_eval.log"

    if (rd / "DONE").exists() and (rd / "eval.json").exists():
        job["status"] = "done"
        job["note"] = "already completed (DONE + eval.json)"
        save_state(state)
        print(f"[queue {q_idx}/{q_tot}] {run_name} already DONE + eval.json; skipping.", flush=True)
        return "done"

    t0 = time.time()
    job["status"] = "running"
    job["started_at"] = now_wib()
    job["error"] = None
    save_state(state)

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HERMES_QUEUE_INDEX"] = str(q_idx)
    env["HERMES_QUEUE_TOTAL"] = str(q_tot)
    env["HERMES_QUEUE_START_TS"] = str(q_start_ts)
    env["HERMES_QUEUE_REMAINING_EST_SEC"] = str(rem_est_sec)

    # 1. Train (unless DONE already exists)
    if not (rd / "DONE").exists():
        max_attempts = 3  # 1 initial + 2 retries on unexpected crash
        rc = -1
        for attempt in range(1, max_attempts + 1):
            job["attempt"] = attempt
            save_state(state)
            cmd = [PY, "train.py", "--config", str(cfg_path), "--seed", str(seed), "--plain", "--no-keys"]
            if resume_mode:
                cmd.extend(["--resume", resume_mode])
            print(f"[queue {q_idx}/{q_tot}] START {run_name} (stage {job['stage']}, attempt {attempt}/{max_attempts})",
                  flush=True)
            rc = stream_subprocess(cmd, train_log, env)
            if rc == 0:
                break
            if rc == 3:
                job["status"] = "stopped"
                job["ended_at"] = now_wib()
                job["duration_sec"] = round(time.time() - t0, 1)
                job["note"] = "clean stop (exit code 3)"
                save_state(state)
                print(f"[queue {q_idx}/{q_tot}] {run_name} exited with code 3 (clean stop). Halting queue cleanly.",
                      flush=True)
                return "stopped"
            print(f"[queue {q_idx}/{q_tot}] {run_name} crashed with exit code {rc} (attempt {attempt}/{max_attempts})",
                  flush=True)
            if attempt < max_attempts:
                print("[queue] waiting 15s cooldown before retry...", flush=True)
                time.sleep(15)
        if rc != 0:
            job["status"] = "failed"
            job["ended_at"] = now_wib()
            job["duration_sec"] = round(time.time() - t0, 1)
            job["error"] = f"train.py failed after {max_attempts} attempts (last exit code {rc}); see {train_log}"
            save_state(state)
            return "failed"

    # 2. Eval (unless eval.json already exists)
    if not (rd / "eval.json").exists():
        print(f"[queue {q_idx}/{q_tot}] EVAL {run_name}", flush=True)
        ec = stream_subprocess([PY, "eval.py", "--run", str(rd)], eval_log, env)
        if ec != 0:
            job["status"] = "failed"
            job["ended_at"] = now_wib()
            job["duration_sec"] = round(time.time() - t0, 1)
            job["error"] = f"eval.py failed (exit code {ec}); see {eval_log}"
            save_state(state)
            return "failed"

    # 3. Special diagnostic for e4_concat_balanced_s42
    if run_name == "e4_concat_balanced_s42" and not (rd / "stream_diagnostic.json").exists():
        diag = run_e4_stream_diagnostic(rd)
        if diag:
            job["stream_diagnostic"] = diag

    # 4. Regenerate reports/ tables & figures
    print(f"[queue {q_idx}/{q_tot}] FIGURES/TABLES update after {run_name}", flush=True)
    stream_subprocess([PY, "scripts/make_figures.py"], LOG_DIR / "make_figures.log", env)

    job["status"] = "done"
    job["ended_at"] = now_wib()
    job["duration_sec"] = round(time.time() - t0, 1)
    save_state(state)
    return "done"


def build_job_dicts(spec_list: list[tuple[str, int, str, int]]) -> list[dict]:
    return [
        {
            "run_name": f"{exp}_s{seed}",
            "exp": exp,
            "seed": seed,
            "stage": stage,
            "est_sec": est_sec,
            "status": "pending",
            "started_at": None,
            "ended_at": None,
            "duration_sec": None,
            "error": None,
        }
        for exp, seed, stage, est_sec in spec_list
    ]


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--include-tier2", action="store_true", help="Include Stage D (3-seed completeness)")
    ap.add_argument("--stage-a-only", action="store_true", help="Stop after Stage A prototype gate")
    args = ap.parse_args()

    set_wake_lock(True)
    q_start_ts = time.time()

    jobs = build_job_dicts(STAGE_A)
    if not args.stage_a_only:
        jobs.extend(build_job_dicts(STAGE_B))
        jobs.extend(build_job_dicts(STAGE_C))
        if args.include_tier2:
            jobs.extend(build_job_dicts(STAGE_D))

    state = {
        "queue_started_at": now_wib(),
        "queue_status": "running",
        "include_tier2": bool(args.include_tier2),
        "stage_a_only": bool(args.stage_a_only),
        "promote_v2": None,
        "stage_a_decision": None,
        "jobs": jobs,
    }
    save_state(state)

    try:
        # ---- Stage A ----
        total_active = len(jobs)
        for idx, job in enumerate(jobs):
            if job["stage"] != "A":
                continue
            rem_est = sum(j["est_sec"] for j in jobs[idx + 1:] if j["status"] == "pending")
            res = run_job(job, idx + 1, total_active, q_start_ts, rem_est, args.resume, state)
            if res == "stopped":
                state["queue_status"] = "stopped"
                state["queue_ended_at"] = now_wib()
                save_state(state)
                sys.exit(3)

        decision = evaluate_stage_a_gate()
        state["stage_a_decision"] = decision
        state["promote_v2"] = decision["promote_v2"]
        if not decision["promote_v2"]:
            for j in jobs:
                if j["stage"] == "C":
                    j["status"] = "skipped"
                    j["note"] = "PROMOTE_V2=False"
        save_state(state)

        if args.stage_a_only:
            state["queue_status"] = "done"
            state["queue_ended_at"] = now_wib()
            save_state(state)
            sys.exit(0)

        # ---- Stages B, C (if promoted), D (if --include-tier2) ----
        active_jobs = [j for j in jobs if j["status"] != "skipped"]
        total_active = len(active_jobs)
        for a_idx, job in enumerate(active_jobs):
            if job["stage"] == "A":
                continue
            rem_est = sum(j["est_sec"] for j in active_jobs[a_idx + 1:] if j["status"] == "pending")
            res = run_job(job, a_idx + 1, total_active, q_start_ts, rem_est, args.resume, state)
            if res == "stopped":
                state["queue_status"] = "stopped"
                state["queue_ended_at"] = now_wib()
                save_state(state)
                sys.exit(3)

        failed = [j["run_name"] for j in jobs if j["status"] == "failed"]
        state["queue_status"] = "done_with_failures" if failed else "done"
        state["queue_ended_at"] = now_wib()
        save_state(state)
        print(f"\n[queue] Finished: status={state['queue_status']} failed={failed}", flush=True)
        sys.exit(1 if failed else 0)
    except KeyboardInterrupt:
        state["queue_status"] = "stopped"
        state["queue_ended_at"] = now_wib()
        save_state(state)
        print("\n[queue] Interrupted by user; halted cleanly.", flush=True)
        sys.exit(3)
    except Exception:  # noqa: BLE001
        state["queue_status"] = "failed"
        state["queue_ended_at"] = now_wib()
        state["queue_traceback"] = traceback.format_exc()
        save_state(state)
        traceback.print_exc()
        sys.exit(1)
    finally:
        set_wake_lock(False)


if __name__ == "__main__":
    main()
