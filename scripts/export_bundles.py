"""Phase 1 — export the 7 canonical seed-42 bundles with a compression gate.

For each canonical run:
  1. load runs/<run>/best.pt (fp32) and its stored clean-test logits (preds_clean.npz)
  2. build an INT8 (per-channel) and an FP16 copy of the state dict
  3. run both over the full 3,068-image clean test set on the GPU
  4. gate: argmax agreement >= 99.8% AND ECE drift < 0.002 (pre-TS and post-TS)
     -> INT8 if it passes, else FP16
  5. write a self-contained bundle to weights/<public_id>_s42.pt
     (state + slim cfg + scaler + class names + calibration + provenance)

Outputs:
  weights/<ID>_s42.pt        x7
  weights/SHA256SUMS
  export/compression_report.json
  export/COMPRESSION_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from src import checkpoint as ck
from src.config import repo_path
from src.data import GeoScaler, RafDataset, attach_features, load_features, make_loader, make_splits
from src.device import get_device
from src.inference import CLASS_NAMES
from src.metrics import classification_metrics
from src.models import build_model
from src.quantize import compress_state, dequantize_state, state_nbytes

WIB = timezone(timedelta(hours=7))

GATE_AGREEMENT = 0.998
GATE_ECE_DRIFT = 0.002
FORMATS = ("int8", "fp16")
EPS = 1e-9

CANON = [
    ("E1", "ResNet-18 baseline", "e1_resnet18_rgb_s42"),
    ("E1_darkaug", "ResNet-18 + Dark Augmentation", "e1_resnet18_darkaug_s42"),
    ("E3", "Modified ResNet-18 (MSDF + CA)", "e3_mod_resnet18_rgb_s42"),
    ("E4_balanced", "Aux-Supervised Concatenation", "e4_concat_balanced_s42"),
    ("E5", "UG-DSF", "e5_ug_dsf_v2_s42"),
    ("E6_UG-DSF_noise20", "UG-DSF (20% label noise)", "e6_ug_dsf_v2_noise20_s42"),
    ("E6_ResNet18_noise20", "ResNet-18 (20% label noise)", "e6_resnet18_noise20_s42"),
]


def slim_cfg(cfg: dict) -> dict:
    """Only what build_model + preprocessing need (drops local dataset paths)."""
    d = cfg["data"]
    return {"model": dict(cfg["model"]),
            "data": {"image_size": int(d["image_size"]),
                     "label_offset": int(d.get("label_offset", 1)),
                     # safe inference-mode defaults so RafDataset(train=False) works as-is
                     "augment": {"hflip_p": 0.0},
                     "modality_dropout": {"enabled": False}}}


@torch.no_grad()
def run_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    L, Y, WG = [], [], []
    for b in loader:
        x = {k: v.to(device) for k, v in b.items()}
        out = model(x["img"], x["geo"], x["m"], x["c"])
        L.append(out["logits"].float().cpu().numpy())
        Y.append(b["y"].numpy())
        WG.append(out["w_geo"].cpu().numpy() if "w_geo" in out else np.full(len(b["y"]), np.nan))
    return np.concatenate(L), np.concatenate(Y), np.concatenate(WG)


def evaluate(fmt, ck_model_state, cfg, loader, device) -> dict:
    st = compress_state(ck_model_state, fmt)
    m = build_model(cfg)
    m.load_state_dict(dequantize_state(st))
    m.to(device)
    t0 = time.perf_counter()
    logits, y, w_geo = run_logits(m, loader, device)
    dt = time.perf_counter() - t0
    del m
    return {"logits": logits, "y": y, "w_geo": w_geo, "sec": dt, "state_bytes": state_nbytes(st)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of public ids, e.g. E1,E5")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()}

    dev = get_device(a.device)
    print(f"[export] device: {dev.kind}:{dev.name}")

    manifest = json.loads((ROOT / "export" / "MANIFEST.json").read_text(encoding="utf-8"))
    sha_by_run = {r["run_dir"]: r["best_pt_sha256"] for r in manifest["runs"]}

    wdir = ROOT / "weights"
    wdir.mkdir(exist_ok=True)

    report_path = ROOT / "export" / "compression_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {"models": {}}
    report["gate"] = {"min_argmax_agreement": GATE_AGREEMENT, "max_ece_drift": GATE_ECE_DRIFT,
                      "test_images": 3068, "conditions": ["clean"]}

    for pid, pname, rdir in CANON:
        if only and pid not in only:
            continue
        t_start = time.perf_counter()
        rd = repo_path(f"runs/{rdir}")
        # trust: our own trainer's checkpoint (state_dict + plain cfg/scaler dicts)
        ckpt = ck.load(rd / "best.pt")
        cfg = ckpt["cfg"]
        ev = json.loads((rd / "eval.json").read_text())
        T = float(ev["temperature"])
        k = int(cfg["model"]["num_classes"])

        ref_z = np.load(rd / "preds_clean.npz")
        ref_logits, y_ref = ref_z["logits"], ref_z["y"]

        # baseline metrics recomputed from the stored fp32 logits (must match eval.json)
        base_pre = classification_metrics(ref_logits, y_ref, k)
        base_ts = classification_metrics(ref_logits, y_ref, k, T)

        splits = make_splits(cfg)
        feats = load_features(repo_path(cfg["paths"]["features"]))
        ft = attach_features(splits["test"], feats)
        scaler = GeoScaler.from_state(ckpt["scaler"])
        ds = RafDataset(splits["test"], ft, scaler, cfg, train=False, condition="clean")
        loader = make_loader(ds, cfg["data"]["batch_size"] * 2)

        out = {"public_id": pid, "public_name": pname, "run_dir": rdir,
               "fp32": {"acc": base_pre["acc"], "macro_f1": base_pre["macro_f1"],
                        "ece_pre": base_pre["ece"], "ece_ts": base_ts["ece"],
                        "state_bytes": state_nbytes(ckpt["model"])},
               "formats": {}}
        assert len(ref_logits) == 3068, f"expected 3068 test rows, got {len(ref_logits)}"

        for fmt in FORMATS:
            r = evaluate(fmt, ckpt["model"], cfg, loader, dev.device)
            agree = float((r["logits"].argmax(1) == ref_logits.argmax(1)).mean())
            pre = classification_metrics(r["logits"], y_ref, k)
            ts = classification_metrics(r["logits"], y_ref, k, T)
            drift_pre = abs(pre["ece"] - base_pre["ece"])
            drift_ts = abs(ts["ece"] - base_ts["ece"])
            drift_max = max(drift_pre, drift_ts)
            ok = (agree >= GATE_AGREEMENT - EPS) and (drift_max < GATE_ECE_DRIFT - EPS)
            out["formats"][fmt] = {
                "acc": pre["acc"], "macro_f1": pre["macro_f1"],
                "agreement": agree, "ece_pre": pre["ece"], "ece_ts": ts["ece"],
                "ece_drift_pre": drift_pre, "ece_drift_ts": drift_ts, "ece_drift_max": drift_max,
                "max_abs_logit_diff": float(np.abs(r["logits"] - ref_logits).max()),
                "mean_abs_prob_diff": float(np.abs(r["logits"] - ref_logits).mean()),
                "nll_ts": ts["nll"], "brier_ts": ts["brier"],
                "state_bytes": r["state_bytes"], "eval_sec": round(r["sec"], 1),
                "passes_gate": bool(ok),
            }
            print(f"[export] {pid:20s} {fmt:4s} agree={agree:.5f} drift_pre={drift_pre:.5f} "
                  f"drift_ts={drift_ts:.5f} acc={pre['acc']:.4f} f1={pre['macro_f1']:.4f} "
                  f"{round(r['sec'],1)}s gate={'PASS' if ok else 'FAIL'}", flush=True)

        chosen = "int8" if out["formats"]["int8"]["passes_gate"] else "fp16"
        out["chosen_format"] = chosen

        bundle = {
            "bundle_version": 1,
            "public_id": pid,
            "public_name": pname,
            "seed": 42,
            "source_run": rdir,
            "source_best_pt_sha256": sha_by_run.get(rdir),
            "format": chosen,
            "state": compress_state(ckpt["model"], chosen),
            "cfg": slim_cfg(cfg),
            "scaler": ckpt["scaler"],
            "class_names": CLASS_NAMES,
            "temperature": T,
            "temperature_tb": ev.get("temperature_tb"),
            "bias_tb": ev.get("bias_tb"),
            "metrics_clean": {"acc": base_pre["acc"], "macro_f1": base_pre["macro_f1"],
                              "ece_pre": base_pre["ece"], "ece_ts": base_ts["ece"],
                              "nll_pre": base_pre["nll"], "brier_pre": base_pre["brier"]},
            "compression": {k2: v2 for k2, v2 in out["formats"][chosen].items() if k2 != "state_bytes"},
            "created_at_wib": datetime.now(WIB).isoformat(timespec="seconds"),
        }
        bp = wdir / f"{pid}_s42.pt"
        tmp = bp.with_suffix(".tmp")
        torch.save(bundle, tmp)
        tmp.replace(bp)
        out["bundle"] = {"path": f"weights/{bp.name}", "bytes": bp.stat().st_size,
                         "format": chosen}
        report["models"][pid] = out
        print(f"[export] {pid:20s} -> {bp.name} format={chosen} {bp.stat().st_size/1e6:.2f} MB "
              f"({time.perf_counter()-t_start:.1f}s)", flush=True)

    # ---- checksums over every bundle currently on disk ----
    names = sorted(p.name for p in wdir.glob("*_s*.pt"))
    lines = []
    import hashlib
    for n in names:
        h = hashlib.sha256((wdir / n).read_bytes()).hexdigest()
        lines.append(f"{h}  {n}")
    (wdir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- report ----
    report["generated_at_wib"] = datetime.now(WIB).isoformat(timespec="seconds")
    report["bundle_bytes_total"] = sum((wdir / n).stat().st_size for n in names)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["# Compression gate report — INT8 (per-channel) vs FP16", "",
          f"Gate: argmax agreement >= {GATE_AGREEMENT*100:.1f}% and ECE drift < {GATE_ECE_DRIFT} "
          f"on the full 3,068-image clean test set. INT8 is used when it passes, else FP16.", "",
          "| model | chosen | fp32 MB | int8 MB | int8 agree | int8 ECE drift (pre / TS) | fp16 agree | fp16 ECE drift (pre / TS) |",
          "|---|---|---:|---:|---:|---|---:|---|"]
    tot = {"fp32": 0.0, "chosen": 0.0}
    for pid, _, _ in CANON:
        m = report["models"].get(pid)
        if not m:
            continue
        f8, f16 = m["formats"]["int8"], m["formats"]["fp16"]
        tot["fp32"] += m["fp32"]["state_bytes"] / 1e6
        chosen_bytes = m["bundle"]["bytes"] if "bundle" in m else 0
        tot["chosen"] += chosen_bytes / 1e6
        md.append(
            f"| {pid} | {m['chosen_format']} | {m['fp32']['state_bytes']/1e6:.1f} | "
            f"{f8['state_bytes']/1e6:.1f} | {f8['agreement']*100:.3f}% | "
            f"{f8['ece_drift_pre']*100:.3f}% / {f8['ece_drift_ts']*100:.3f}% | "
            f"{f16['agreement']*100:.3f}% | {f16['ece_drift_pre']*100:.3f}% / {f16['ece_drift_ts']*100:.3f}% |"
        )
    md += ["", f"Totals on disk: fp32 {tot['fp32']:.1f} MB -> shipped {tot['chosen']:.1f} MB "
               f"(bundles incl. cfg/scaler/calibration metadata)."]
    (ROOT / "export" / "COMPRESSION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[export] wrote", ROOT / "export" / "COMPRESSION_REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
