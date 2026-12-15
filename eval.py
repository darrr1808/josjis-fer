"""Final evaluation of a trained run: temperature scaling on val, test metrics, stress suite.

  python eval.py --run runs/e5_ug_dsf_s42                     # clean test + all stress conditions
  python eval.py --run runs/e5_ug_dsf_s42 --conditions clean  # clean only
Writes runs/<run>/eval.json and runs/<run>/preds_<condition>.npz (used by scripts/make_figures.py).
Stress conditions re-use MediaPipe features from cache/stress/rafdb_mediapipe_<cond>.parquet
(make them with scripts/extract_mediapipe.py --stress <cond>). If that file is missing the
clean features are used and eval.json marks geo_features="clean(MISSING_STRESS_CACHE)".
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src import checkpoint as ck
from src.config import repo_path
from src.data import (GeoScaler, RafDataset, attach_features, load_features, make_loader, make_splits)
from src.device import get_device
from src.metrics import (classification_metrics, fit_temperature, fit_temperature_and_bias,
                         reliability_bins, softmax_np)
from src.models import build_model, count_params
from src.stress import CONDITIONS


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    L, Y, WG, B = [], [], [], []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    for b in loader:
        x = {k: v.to(device) for k, v in b.items()}
        out = model(x["img"], x["geo"], x["m"], x["c"])
        L.append(out["logits"].float().cpu().numpy())
        Y.append(b["y"].numpy())
        WG.append(out["w_geo"].cpu().numpy() if "w_geo" in out else np.full(len(b["y"]), np.nan))
        B.append(((b["img"] * std + mean).clamp(0, 1).mean(dim=(1, 2, 3))).numpy())  # brightness in [0,1]
    return {"logits": np.concatenate(L), "y": np.concatenate(Y), "w_geo": np.concatenate(WG),
            "brightness": np.concatenate(B)}


def latency_ms(model, device, geo_dim, n=30):
    model.eval()
    img = torch.randn(1, 3, 224, 224, device=device)
    g = torch.zeros(1, geo_dim, device=device)
    m = torch.ones(1, device=device)
    with torch.no_grad():
        for _ in range(5):
            model(img, g, m, m)["logits"].cpu()
        t = time.perf_counter()
        for _ in range(n):
            model(img, g, m, m)["logits"].cpu()  # .cpu() forces device sync
    return (time.perf_counter() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    a = ap.parse_args()
    rd = repo_path(a.run)
    s = ck.load(rd / a.ckpt)
    cfg = s["cfg"]
    dev = get_device(a.device, cfg.get("dml_device_name"))
    model = build_model(cfg)
    model.load_state_dict(s["model"])
    model.to(dev.device)
    scaler = GeoScaler.from_state(s["scaler"])
    k = cfg["model"]["num_classes"]
    bs = cfg["data"]["batch_size"] * 2
    splits = make_splits(cfg)
    clean_feats = load_features(repo_path(cfg["paths"]["features"]))

    fv = attach_features(splits["val"], clean_feats)
    pv = predict(model, make_loader(RafDataset(splits["val"], fv, scaler, cfg, train=False), bs), dev.device)
    T = fit_temperature(pv["logits"], pv["y"])
    T_tb, b_tb = fit_temperature_and_bias(pv["logits"], pv["y"], l2=1e-3)
    res = {"run": str(rd), "exp": cfg["exp_name"], "seed": cfg["seed"],
           "temperature": T, "temperature_tb": T_tb, "bias_tb": b_tb.tolist(),
           "params_m": count_params(model), "latency_ms_per_img": latency_ms(model, dev.device, cfg["model"]["geo_dim"]),
           "device": f"{dev.kind}:{dev.name}", "val_uncal": classification_metrics(pv["logits"], pv["y"], k),
           "val_cal": classification_metrics(pv["logits"], pv["y"], k, T),
           "val_cal_tb": classification_metrics(pv["logits"], pv["y"], k, T_tb, b_tb), "test": {}}

    for cond in a.conditions.split(","):
        feats, src = clean_feats, "clean"
        if cond != "clean":
            sp = repo_path(cfg["paths"]["stress_features_dir"]) / f"rafdb_mediapipe_{cond}.parquet"
            if sp.exists():
                feats, src = load_features(sp), f"stress:{sp.name}"
            else:
                src = "clean(MISSING_STRESS_CACHE)"
        ft = attach_features(splits["test"], feats)
        ds = RafDataset(splits["test"], ft, scaler, cfg, train=False, condition=cond)
        p = predict(model, make_loader(ds, bs), dev.device)
        np.savez_compressed(rd / f"preds_{cond}.npz", **p, T=T, T_tb=T_tb, b_tb=b_tb)
        res["test"][cond] = {"geo_features": src, "mp_fail_rate": float(1 - ft["det"].mean()),
                             "uncal": classification_metrics(p["logits"], p["y"], k),
                             "cal": classification_metrics(p["logits"], p["y"], k, T),
                             "cal_tb": classification_metrics(p["logits"], p["y"], k, T_tb, b_tb),
                             "reliability_uncal": reliability_bins(softmax_np(p["logits"]), p["y"]),
                             "reliability_cal": reliability_bins(softmax_np(p["logits"], T), p["y"]),
                             "reliability_cal_tb": reliability_bins(softmax_np(p["logits"], T_tb, b_tb), p["y"]),
                             "mean_w_geo": float(np.nanmean(p["w_geo"])) if np.isfinite(p["w_geo"]).any() else None}
        c = res["test"][cond]["cal"]
        ctb = res["test"][cond]["cal_tb"]
        print(f"[eval] {cond:10s} acc {c['acc']:.4f} macroF1 {c['macro_f1']:.4f} "
              f"ECE(T) {c['ece']:.4f} ECE(T+b) {ctb['ece']:.4f} "
              f"NLL {c['nll']:.4f} Brier {c['brier']:.4f} geo={src}")
    (rd / "eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[eval] T={T:.3f} T_tb={T_tb:.3f} params {res['params_m']:.2f}M latency {res['latency_ms_per_img']:.2f} ms/img -> {rd / 'eval.json'}")


if __name__ == "__main__":
    main()
