"""Phase-1 verification suite. Run from the repo root:

  .venv\\Scripts\\python.exe scripts\\smoke_test.py

Checks (each prints PASS/FAIL, exit code = number of failures):
  1. MediaPipe on 20 sample images: detection rate + value ranges
  2. Flip-mirror map: features of the flipped image ~= mirrored features of the original
  3. DirectML device is the RX 6700S (not the iGPU)
  4. UG-DSF 2-batch forward/backward on DML: finite loss, gradients in BOTH streams,
     micro-chunk loss/grad equivalence (eval mode), no DML->CPU fallback warnings
  5. ResourceGovernor readings
  6. Windows DataLoader workers (num_workers=2) or fallback to 0
  7. Pause -> checkpoint -> stop -> resume round-trip via runtime/control.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src import checkpoint as ck  # noqa: E402
from src.config import load_config, load_yaml  # noqa: E402
from src.mp_features import FEAT_MIRROR  # noqa: E402

PY = sys.executable
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def run_extract(args):
    r = subprocess.run([PY, "scripts/extract_mediapipe.py", *args], cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("[extract]")]
    return r.returncode, lines


def main():
    cfg = load_config("configs/smoke_ug_dsf.yaml")
    rcfg = load_yaml("configs/resources.yaml")

    # 1 ---------------------------------------------------------------- MediaPipe 20 images
    rc, lines = run_extract(["--sample", "20", "--out", "cache/mp_check20.parquet"])
    print("\n".join("    " + l for l in lines))
    df = pd.read_parquet(ROOT / "cache/mp_check20.parquet")
    bs = np.stack(df["blendshapes"].to_numpy())
    geo = np.stack(df["geo_ratios"].to_numpy())
    rate = df["detected_mask"].mean()
    check("mediapipe_20_images", rc == 0 and len(df) == 20 and rate >= 0.8 and bs.min() >= 0 and bs.max() <= 1,
          f"detection {rate * 100:.1f}% ({int(df['detected_mask'].sum())}/20), blendshapes in [{bs.min():.3f},{bs.max():.3f}], "
          f"geo mean IOD-ratios {np.round(geo[df['detected_mask'] == 1].mean(0)[:4], 3).tolist()}...")

    # 2 ---------------------------------------------------------------- mirror map
    from src.data import read_split_table
    from src.mp_features import MediaPipeExtractor
    ex = MediaPipeExtractor(ROOT / "assets")
    tab = read_split_table(cfg, "train").set_index("key")
    d_m, d_n = [], []
    for key in df[df["detected_mask"] == 1]["key"].head(10):
        img = cv2.cvtColor(cv2.imread(tab.loc[key, "path"]), cv2.COLOR_BGR2RGB)
        a, b = ex(img), ex(np.ascontiguousarray(img[:, ::-1]))
        if not (a["detected"] and b["detected"]):
            continue
        fa = np.concatenate([a["blendshapes"], a["geo"]])
        fb = np.concatenate([b["blendshapes"], b["geo"]])
        d_m.append(np.abs(fa[FEAT_MIRROR] - fb).mean())
        d_n.append(np.abs(fa - fb).mean())
    ex.close()
    check("flip_mirror_map", len(d_m) > 0 and np.mean(d_m) < np.mean(d_n),
          f"mean|mirror(f(x)) - f(flip x)| = {np.mean(d_m):.4f}  vs unmirrored {np.mean(d_n):.4f}  (n={len(d_m)})")

    # smoke feature cache: 192 train images (enough for 2 batches of 32 + val)
    rc, lines = run_extract(["--sample", "192", "--out", cfg["paths"]["features"]])
    print("\n".join("    " + l for l in lines[-2:]))

    # 3 ---------------------------------------------------------------- device
    from src.device import get_device, is_dml
    dev = get_device("dml", cfg["dml_device_name"])
    check("dml_device", is_dml(dev.device) and "6700S" in dev.name, f"{dev.device} -> {dev.name!r}, amp={dev.use_amp}, pin_memory={dev.pin_memory}")

    # 4 ---------------------------------------------------------------- forward/backward
    from src.trainer import Trainer
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        tr = Trainer(cfg, rcfg, device="dml", plain=True, keyboard=False)
        it = iter(tr.dl_train)
        model = tr.model
        losses, gn = [], {}
        from src.governor import ResourceGovernor
        tr.gov = ResourceGovernor(rcfg, tr.bs)  # not started: fixed chunk for this probe
        for i in range(2):
            b = next(it)
            r = tr._train_batch(b)
            losses.append(r["loss"])
            gn = {"rgb": sum(float(p.grad.norm().cpu()) for p in model.rgb.parameters() if p.grad is not None),
                  "geo": sum(float(p.grad.norm().cpu()) for p in model.geo.parameters() if p.grad is not None),
                  "logvar_rgb": float(model.logvar_rgb.weight.grad.norm().cpu()),
                  "logvar_geo": float(model.logvar_geo.weight.grad.norm().cpu())}
            print(f"    batch {i + 1}: loss {r['loss']:.4f}  w_rgb {r['w_rgb']:.3f} w_geo {r['w_geo']:.3f}  "
                  f"grad-norm rgb {gn['rgb']:.3f} geo {gn['geo']:.3f} s_rgb {gn['logvar_rgb']:.4f} s_geo {gn['logvar_geo']:.4f}")
        check("ugdsf_finite_loss", all(np.isfinite(losses)), f"losses {[round(x, 4) for x in losses]}")
        check("ugdsf_grad_both_streams", gn["rgb"] > 0 and gn["geo"] > 0 and gn["logvar_geo"] > 0,
              f"rgb {gn['rgb']:.3f}, geo {gn['geo']:.3f}")

        # chunk equivalence (eval mode: no dropout, fixed BN stats)
        b = next(it)
        model.eval()
        y = b["y"].to(tr.device)
        den = tr.loss_fn.denominators(y)

        def grads(chunk):
            model.zero_grad(set_to_none=True)
            tot = 0.0
            for s in range(0, len(y), chunk):
                x = {k: v[s:s + chunk].to(tr.device) for k, v in b.items()}
                out = model(x["img"], x["geo"], x["m"], x["c"])
                loss, _ = tr.loss_fn(out, x["y"], x["m"], den)
                loss.backward()
                tot += float(loss.detach().cpu())
            return tot, torch.cat([p.grad.detach().cpu().flatten() for p in model.parameters() if p.grad is not None])
        l32, g32 = grads(32)
        l16, g16 = grads(16)
        model.train()
        rel = float((g32 - g16).norm() / (g32.norm() + 1e-12))
        check("microbatch_equivalence", abs(l32 - l16) < 1e-4 and rel < 1e-3,
              f"loss 32={l32:.6f} 2x16={l16:.6f}; relative grad diff {rel:.2e}")
    fb = [str(w.message) for w in W if "fall back" in str(w.message).lower() or "cpu" in str(w.message).lower()]
    check("no_dml_cpu_fallback", not fb, f"{len(fb)} fallback warnings" + (f": {fb[:3]}" if fb else ""))

    # 5 ---------------------------------------------------------------- governor
    g = ResourceGovernor(rcfg, 32).start()
    time.sleep(4.5)
    s = g.snapshot()
    g.stop()
    check("governor_readings", s["polls"] >= 2 and s["ram_total_gb"] > 1,
          f"mode {s['mode']} cpu {s['cpu']:.0f}% ram {s['ram_gb']:.1f}/{s['ram_total_gb']:.1f} GB ({s['ram_pct']:.0f}%) "
          f"vram {s['vram_gb'] if s['vram_gb'] is None else round(s['vram_gb'], 3)} GB [{s['vram_source']}] "
          f"chunk {s['chunk_size']} sleep {s['sleep_s']:.2f}s polls {s['polls']}")

    # 6 ---------------------------------------------------------------- workers
    from src.data import make_loader
    t = time.time()
    dl = make_loader(tr.ds_train, 32, num_workers=2)
    nb = next(iter(dl))
    check("dataloader_workers", nb["img"].shape == (32, 3, 224, 224),
          f"num_workers={dl.num_workers} persistent={getattr(dl, 'persistent_workers', False)} first batch {time.time() - t:.1f}s")
    del dl, tr, model

    # 7 ---------------------------------------------------------------- pause / resume
    rt = ROOT / cfg["paths"]["runtime_dir"]
    out = ROOT / cfg["paths"]["runs_dir"] / f"{cfg['exp_name']}_s{cfg['seed']}"
    for f in ("ckpt.pt", "best.pt", "metrics.jsonl", "metrics.csv", "DONE"):
        (out / f).unlink(missing_ok=True)
    tr = Trainer(cfg, rcfg, device="dml", plain=True, keyboard=False)
    events = {}

    def after_batch(t):  # exactly like `python control.py pause` typed after batch 1
        if t.batch_idx == 1 and "pause_sent" not in events:
            subprocess.run([PY, "control.py", "pause"], cwd=ROOT, capture_output=True)
            events["pause_sent"] = time.time()
    tr.batch_callback = after_batch

    def driver():
        t0 = time.time()
        while time.time() - t0 < 300 and not (out / "ckpt.pt").exists():
            time.sleep(0.2)
        time.sleep(1.5)
        events["paused_ckpt"] = ck.load(out / "ckpt.pt")["batch_idx"] if (out / "ckpt.pt").exists() else None
        events["paused_mode"] = tr.gov.snapshot()["mode"]
        events["paused_state"] = tr.ctl.paused
        events["status_cli"] = subprocess.run([PY, "control.py", "status"], cwd=ROOT, capture_output=True, text=True).stdout
        subprocess.run([PY, "control.py", "stop"], cwd=ROOT, capture_output=True)

    th = threading.Thread(target=driver, daemon=True)
    th.start()
    st1 = tr.fit()
    th.join(5)
    c1 = ck.load(out / "ckpt.pt")
    w_saved = {k: v.clone() for k, v in c1["model"].items()}
    del tr
    tr2 = Trainer(cfg, rcfg, device="dml", plain=True, keyboard=False)
    resumed = tr2.maybe_resume("auto")
    same = all(torch.equal(w_saved[k], v.detach().cpu()) for k, v in tr2.model.state_dict().items())
    st2 = tr2.fit()
    hist = json.loads((out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    check("pause_checkpoint", events.get("paused_ckpt") == 1 and events.get("paused_state") is True,
          f"ckpt written on pause at batch_idx={events.get('paused_ckpt')}, status paused={events.get('paused_state')}")
    check("stop_and_resume", st1 == "stopped" and resumed and same and c1["batch_idx"] == 1 and st2 == "done"
          and tr2.global_step == 2, f"run1={st1} (saved epoch {c1['epoch']} batch {c1['batch_idx']}), weights identical after load={same}, "
          f"run2={st2} global_step={tr2.global_step}, val acc {hist['val_acc']:.3f} f1 {hist['val_macro_f1']:.3f} "
          f"ece {hist['val_ece']:.3f} w_geo {hist['val_w_geo']}")
    ck2 = ck.load(out / "ckpt.pt")
    devs = {v.device.type for v in ck2["model"].values()}
    check("checkpoint_on_cpu", devs == {"cpu"}, f"tensor devices in ckpt: {devs}")
    (rt / "control.json").write_text(json.dumps({"command": "run"}), encoding="utf-8")

    print(f"\n=== {len(FAILS)} failure(s) {FAILS if FAILS else ''} ===")
    sys.exit(len(FAILS))


if __name__ == "__main__":
    main()
