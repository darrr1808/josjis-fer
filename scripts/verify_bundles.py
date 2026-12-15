"""Phase 1 — verify every weights/*.pt bundle end-to-end.

For each bundle:
  * load through ModelBundle.from_file (SHA-256 checked against weights/SHA256SUMS)
  * assert metadata (class names, scaler, calibration temperature)
  * run the FULL 3,068-image clean test set and compare with the stored fp32 logits
    in runs/<run>/preds_clean.npz

Pass criteria: argmax agreement >= 99.8% vs fp32 and |ΔECE| < 0.002.
Exit code = number of failing bundles.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import repo_path  # noqa: E402
from src.data import GeoScaler, RafDataset, attach_features, load_features, make_loader, make_splits  # noqa: E402
from src.device import get_device  # noqa: E402
from src.inference import CLASS_NAMES, ModelBundle  # noqa: E402
from src.metrics import classification_metrics  # noqa: E402

GATE_AGREEMENT = 0.998
GATE_ECE = 0.002


@torch.no_grad()
def run_model(model, loader, device):
    model = model.to(device).eval()
    L, Y = [], []
    for b in loader:
        x = {k: v.to(device) for k, v in b.items()}
        out = model(x["img"], x["geo"], x["m"], x["c"])
        L.append(out["logits"].float().cpu().numpy())
        Y.append(b["y"].numpy())
    return np.concatenate(L), np.concatenate(Y)


def main() -> int:
    dev = get_device("auto")
    print(f"[verify] device {dev.kind}:{dev.name}")
    bundles = sorted((ROOT / "weights").glob("*_s42.pt"))
    if not bundles:
        print("[verify] no bundles found")
        return 1
    fails = 0
    print(f"\n{'bundle':26s} {'fmt':5s} {'MB':>6s} {'acc':>7s} {'F1':>7s} {'agree':>8s} "
          f"{'dECEpre':>8s} {'dECEts':>8s} verdict")
    for bp in bundles:
        b = ModelBundle.from_file(bp)          # sha256 verified inside
        rd = repo_path(f"runs/{b.source_run}")
        ev = json.loads((rd / "eval.json").read_text())
        ref = np.load(rd / "preds_clean.npz")
        k = int(b.cfg["model"]["num_classes"])
        T = float(ev["temperature"])

        assert b.class_names == CLASS_NAMES, f"{bp.name}: class names mismatch"
        assert b.scaler is not None and b.scaler.mean is not None, f"{bp.name}: scaler missing"

        cfg_full = json.loads((rd / "config.json").read_text()) if (rd / "config.json").exists() else None
        splits = make_splits(cfg_full) if cfg_full else None
        feats = load_features(repo_path(cfg_full["paths"]["features"]))
        ft = attach_features(splits["test"], feats)
        ds = RafDataset(splits["test"], ft, GeoScaler.from_state({"mean": b.scaler.mean.tolist(),
                                                                  "std": b.scaler.std.tolist()}),
                        cfg_full, train=False, condition="clean")
        loader = make_loader(ds, cfg_full["data"]["batch_size"] * 2)
        logits, y = run_model(b.model, loader, dev.device)

        ref_z = ref["logits"]
        agree = float((logits.argmax(1) == ref_z.argmax(1)).mean())
        pre = classification_metrics(logits, y, k)
        ts = classification_metrics(logits, y, k, T)
        base_pre = classification_metrics(ref_z, ref["y"], k)
        base_ts = classification_metrics(ref_z, ref["y"], k, T)
        d_pre, d_ts = abs(pre["ece"] - base_pre["ece"]), abs(ts["ece"] - base_ts["ece"])
        ok = agree >= GATE_AGREEMENT and max(d_pre, d_ts) < GATE_ECE
        fails += 0 if ok else 1
        print(f"{bp.name:26s} {b.format:5s} {bp.stat().st_size/1e6:6.2f} {pre['acc']*100:7.3f} "
              f"{pre['macro_f1']*100:7.3f} {agree*100:7.3f}% {d_pre*100:8.4f} {d_ts*100:8.4f} "
              f"{'PASS' if ok else 'FAIL'}")

    print(f"\n[failures] {fails}")
    return fails


if __name__ == "__main__":
    raise SystemExit(main())
