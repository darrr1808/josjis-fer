"""Phase 3 verification: 2-batch gradient flow, EMA, no_decay_1d, micro-chunk equivalence,
and atomic pause/resume round-trip for all new models & configs on DirectML.

Uses isolated `runs/smoke_p3_*` directories and cleans up after itself.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import checkpoint as ck  # noqa: E402
from src.config import load_config, load_yaml  # noqa: E402
from src.governor import ResourceGovernor  # noqa: E402
from src.trainer import Trainer  # noqa: E402

PY = sys.executable
FAILS = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def verify_model_2batch(cfg_name: str, check_dual: bool, check_ema: bool, check_no_decay: bool):
    cfg = load_config(f"configs/{cfg_name}.yaml", [
        f"exp_name=smoke_p3_{cfg_name}",
        "paths.features=cache/rafdb_mediapipe_smoke.parquet",
        "data.num_workers=0",
        "data.subset_from_cache=true",
        "train.epochs=1",
        "train.max_train_batches=2",
        "train.max_val_batches=1",
    ])
    rcfg = load_yaml("configs/resources.yaml")
    out_dir = ROOT / "runs" / f"smoke_p3_{cfg_name}_s{cfg['seed']}"
    shutil.rmtree(out_dir, ignore_errors=True)

    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        tr = Trainer(cfg, rcfg, device="dml", plain=True, keyboard=False)
        tr.gov = ResourceGovernor(rcfg, tr.bs)

        if check_no_decay:
            wds = [g["weight_decay"] for g in tr.opt.param_groups]
            has_zero = any(w == 0.0 for w in wds)
            has_pos = any(w > 0.0 for w in wds)
            check(f"{cfg_name}_no_decay_1d", has_zero and has_pos, f"param group wds={wds}")

        if check_ema:
            check(f"{cfg_name}_ema_init", tr.ema is not None and tr.ema.decay == 0.995,
                  f"ema_decay={tr.ema.decay if tr.ema else None}")

        it = iter(tr.dl_train)
        losses = []
        gn = {}
        for i in range(2):
            b = next(it)
            r = tr._train_batch(b)
            losses.append(r["loss"])
            if check_dual:
                gn = {
                    "rgb": sum(float(p.grad.norm().cpu()) for p in tr.model.rgb.parameters() if p.grad is not None),
                    "geo": sum(float(p.grad.norm().cpu()) for p in tr.model.geo.parameters() if p.grad is not None),
                }
                if hasattr(tr.model, "refine_out"):
                    gn["refine_out"] = float(tr.model.refine_out.weight.grad.norm().cpu())
                    gn["gate_bias"] = float(tr.model.gate_bias.grad.norm().cpu()) if tr.model.gate_bias.grad is not None else 0.0
                    gn["msdf3_gamma"] = float(tr.model.rgb.msdf3.gamma.grad.norm().cpu()) if tr.model.rgb.msdf3.gamma.grad is not None else 0.0
            else:
                gn = {"total": sum(float(p.grad.norm().cpu()) for p in tr.model.parameters() if p.grad is not None)}
            print(f"    [{cfg_name}] batch {i+1}: loss={r['loss']:.4f} gn={r['grad_norm']:.3f} w_geo={r['w_geo']} {gn}",
                  flush=True)

        check(f"{cfg_name}_finite_loss", all(np.isfinite(losses)), f"losses={[round(x, 4) for x in losses]}")
        if check_dual:
            check(f"{cfg_name}_grad_both_streams", gn["rgb"] > 0 and gn["geo"] > 0, f"{gn}")
        else:
            check(f"{cfg_name}_grad_flow", gn["total"] > 0, f"total={gn['total']:.3f}")

        # Micro-batch equivalence (32 vs 2x16 in eval mode)
        b = next(it)
        tr.model.eval()
        y = b["y"].to(tr.device)
        den = tr.loss_fn.denominators(y)

        def grads(chunk):
            tr.model.zero_grad(set_to_none=True)
            tot = 0.0
            for s in range(0, len(y), chunk):
                x = {k: v[s:s + chunk].to(tr.device) for k, v in b.items() if torch.is_tensor(v)}
                out = tr.model(x["img"], x["geo"], x["m"], x["c"])
                loss, _ = tr.loss_fn(out, x["y"], x["m"], den)
                loss.backward()
                tot += float(loss.detach().cpu())
            return tot, torch.cat([p.grad.detach().cpu().flatten() for p in tr.model.parameters() if p.grad is not None])

        l32, g32 = grads(32)
        l16, g16 = grads(16)
        tr.model.train()
        rel = float((g32 - g16).norm() / (g32.norm() + 1e-12))
        check(f"{cfg_name}_microchunk_equiv", abs(l32 - l16) < 1e-4 and rel < 1e-3,
              f"l32={l32:.6f} l16={l16:.6f} rel={rel:.2e}")

        # Verify zero-init property for UGDSFV2 (step-0 MSDFusionV2 & refine_out)
        if cfg_name == "e5_ug_dsf_v2":
            from src.models import MSDFusionV2
            blk = MSDFusionV2(64)
            blk.eval()
            xin = torch.randn(2, 64, 8, 8)
            xout = blk(xin)
            check("msdf_v2_true_zero_init", torch.allclose(xin, xout, atol=1e-6),
                  f"max_abs_diff={float((xin - xout).abs().max()):.2e}")

    fb = [str(w.message) for w in W if "fall back" in str(w.message).lower() or "cpu" in str(w.message).lower()]
    check(f"{cfg_name}_no_dml_fallback", not fb, f"{len(fb)} warnings")
    del tr
    shutil.rmtree(out_dir, ignore_errors=True)


def verify_ugdsf_v2_pause_resume():
    cfg = load_config("configs/e5_ug_dsf_v2.yaml", [
        "exp_name=smoke_p3_resume_v2",
        "paths.features=cache/rafdb_mediapipe_smoke.parquet",
        "data.num_workers=0",
        "data.subset_from_cache=true",
        "train.epochs=1",
        "train.max_train_batches=2",
        "train.max_val_batches=1",
    ])
    rcfg = load_yaml("configs/resources.yaml")
    out = ROOT / "runs" / f"smoke_p3_resume_v2_s{cfg['seed']}"
    shutil.rmtree(out, ignore_errors=True)

    tr = Trainer(cfg, rcfg, device="dml", plain=True, keyboard=False)
    events = {}

    def after_batch(t):
        if t.batch_idx == 1 and "pause_sent" not in events:
            subprocess.run([PY, "control.py", "pause"], cwd=ROOT, capture_output=True)
            events["pause_sent"] = True

    tr.batch_callback = after_batch

    def driver():
        t0 = time.time()
        while time.time() - t0 < 120 and not (out / "ckpt.pt").exists():
            time.sleep(0.2)
        time.sleep(1.0)
        events["paused_ckpt"] = ck.load(out / "ckpt.pt")["batch_idx"] if (out / "ckpt.pt").exists() else None
        subprocess.run([PY, "control.py", "stop"], cwd=ROOT, capture_output=True)

    th = threading.Thread(target=driver, daemon=True)
    th.start()
    st1 = tr.fit()
    th.join(5)
    c1 = ck.load(out / "ckpt.pt")
    w_saved = {k: v.clone() for k, v in c1["model"].items()}
    ema_saved = {k: v.clone() for k, v in c1["ema_state"].items()}
    el1 = c1["elapsed_train_sec"]
    del tr

    tr2 = Trainer(cfg, rcfg, device="dml", plain=True, keyboard=False)
    resumed = tr2.maybe_resume("auto")
    same_w = all(torch.equal(w_saved[k], v.detach().cpu()) for k, v in tr2.model.state_dict().items())
    same_ema = all(torch.equal(ema_saved[k], v.detach().cpu()) for k, v in tr2.ema.state_dict().items())
    st2 = tr2.fit()

    has_summary = (out / "run_summary.json").exists()
    has_tel = (out / "step_telemetry.csv").exists()
    has_best = (out / "best.pt").exists()
    best_used_ema = ck.load(out / "best.pt").get("used_ema", False) if has_best else False
    rs = json.loads((out / "run_summary.json").read_text(encoding="utf-8")) if has_summary else {}

    check("v2_pause_resume_ema_roundtrip",
          st1 == "stopped" and resumed and same_w and same_ema and st2 == "done" and tr2.global_step == 2
          and has_summary and has_tel and best_used_ema and rs.get("total_train_sec", 0) >= el1,
          f"st1={st1} st2={st2} same_w={same_w} same_ema={same_ema} best_ema={best_used_ema} "
          f"el1={el1:.2f}s total={rs.get('total_train_sec', 0):.2f}s step_tel={has_tel}")

    (ROOT / "runtime" / "control.json").write_text(json.dumps({"command": "run"}), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)


def main():
    print("=== Phase 3 New Models & Configs Verification ===", flush=True)
    verify_model_2batch("e5_ug_dsf_v2", check_dual=True, check_ema=True, check_no_decay=True)
    verify_model_2batch("e4_concat_balanced", check_dual=True, check_ema=False, check_no_decay=False)
    verify_model_2batch("e1_resnet18_darkaug", check_dual=False, check_ema=False, check_no_decay=False)
    verify_model_2batch("e6_ug_dsf_v2_noise20", check_dual=True, check_ema=True, check_no_decay=True)
    verify_ugdsf_v2_pause_resume()
    print(f"\n=== {len(FAILS)} failure(s) {FAILS if FAILS else ''} ===", flush=True)
    sys.exit(len(FAILS))


if __name__ == "__main__":
    main()
