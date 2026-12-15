"""Phase 2 — Zero-Training Paper Diagnostics (read-only on runs/*).

Outputs:
  reports/diagnostics_summary.md
  reports/diagnostics.json

Runs:
  1. BatchNorm micro-chunk audit across all existing runs/*/metrics.csv
  2. Per-condition MediaPipe detection & confidence audit (clean + 5 stress caches)
  3. True end-to-end CPU MediaPipe speed benchmark (5 warmup + 200 random test images)
  4. Calibration upgrade check (pre vs scalar T vs T+b fitted on val ONLY) on existing checkpoints
     + exact best_epoch & final train/val loss gap for every completed run.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src import checkpoint as ck  # noqa: E402
from src.config import load_config, repo_path  # noqa: E402
from src.data import (GeoScaler, RafDataset, attach_features, load_features, make_loader, make_splits,
                      read_split_table)  # noqa: E402
from src.device import get_device  # noqa: E402
from src.metrics import classification_metrics, fit_temperature, fit_temperature_and_bias  # noqa: E402
from src.models import build_model  # noqa: E402
from src.mp_features import MediaPipeExtractor  # noqa: E402

EXCLUDED_RUNS = {"smoke_ug_dsf_s42", "e1_convnext_tiny_rgb_s42"}
CALIB_TARGETS = [
    "e1_resnet18_rgb_s42", "e1_resnet18_rgb_s43", "e1_resnet18_rgb_s44",
    "e3_mod_resnet18_rgb_s42", "e3_mod_resnet18_rgb_s43", "e3_mod_resnet18_rgb_s44",
    "e5_ug_dsf_s42", "e5_ug_dsf_s43", "e5_ug_dsf_s44",
    "e6_resnet18_noise20_s42", "e6_ug_dsf_noise20_s42",
]


def audit_microchunk_and_overfitting() -> tuple[list[dict], list[dict]]:
    per_run = []
    by_exp = defaultdict(list)

    for rd in sorted((ROOT / "runs").iterdir()):
        if not rd.is_dir() or rd.name in EXCLUDED_RUNS or rd.name == "logs":
            continue
        mcsv = rd / "metrics.csv"
        if not mcsv.exists():
            continue
        rows = list(csv.DictReader(open(mcsv, "r", encoding="utf-8", newline="")))
        if not rows:
            continue
        cfg_p = rd / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            exp = cfg.get("exp_name", rd.name.rsplit("_s", 1)[0])
            bs = int(cfg.get("data", {}).get("batch_size", 32))
        else:
            exp = rd.name.rsplit("_s", 1)[0]
            bs = 32

        chunks = [int(float(r["chunk"])) for r in rows if r.get("chunk") not in (None, "")]
        n_ep = len(rows)
        n_mc = sum(1 for c in chunks if c < bs)
        pct_mc = 100.0 * n_mc / max(len(chunks), 1)

        # Best epoch by val_macro_f1 & best val_nll
        best_f1_row = max(rows, key=lambda r: float(r["val_macro_f1"]))
        best_nll_row = min(rows, key=lambda r: float(r["val_nll"]))
        last_row = rows[-1]

        train_loss_last = float(last_row["train_loss"])
        val_nll_last = float(last_row["val_nll"])
        gap_last = val_nll_last - train_loss_last

        rec = {
            "run": rd.name,
            "exp": exp,
            "epochs": n_ep,
            "batch_size": bs,
            "microchunked_epochs": n_mc,
            "pct_microchunked_epochs": round(pct_mc, 2),
            "min_chunk": min(chunks) if chunks else bs,
            "best_epoch_f1": int(float(best_f1_row["epoch"])),
            "best_val_f1": round(float(best_f1_row["val_macro_f1"]) * 100, 2),
            "best_epoch_nll": int(float(best_nll_row["epoch"])),
            "best_val_nll": round(float(best_nll_row["val_nll"]), 4),
            "final_train_loss": round(train_loss_last, 4),
            "final_val_nll": round(val_nll_last, 4),
            "final_loss_gap": round(gap_last, 4),
            "total_epoch_time_min": round(sum(float(r["epoch_time_s"]) for r in rows) / 60.0, 2),
            "done": (rd / "DONE").exists(),
        }
        per_run.append(rec)
        by_exp[exp].append(rec)

    exp_summary = []
    for exp, recs in sorted(by_exp.items()):
        tot_ep = sum(r["epochs"] for r in recs)
        tot_mc = sum(r["microchunked_epochs"] for r in recs)
        exp_summary.append({
            "exp": exp,
            "runs": len(recs),
            "total_epochs": tot_ep,
            "microchunked_epochs": tot_mc,
            "pct_microchunked": round(100.0 * tot_mc / max(tot_ep, 1), 2),
            "min_chunk_seen": min(r["min_chunk"] for r in recs),
            "mean_best_epoch_f1": round(float(np.mean([r["best_epoch_f1"] for r in recs])), 1),
            "mean_best_epoch_nll": round(float(np.mean([r["best_epoch_nll"] for r in recs])), 1),
            "mean_final_train_loss": round(float(np.mean([r["final_train_loss"] for r in recs])), 4),
            "mean_final_val_nll": round(float(np.mean([r["final_val_nll"] for r in recs])), 4),
            "mean_final_gap": round(float(np.mean([r["final_loss_gap"] for r in recs])), 4),
        })
    return exp_summary, per_run


def audit_mediapipe_caches() -> list[dict]:
    results = []
    clean_p = ROOT / "cache" / "rafdb_mediapipe.parquet"
    df_clean = pd.read_parquet(clean_p)
    for label, sub in [
        ("clean (all 15,339)", df_clean),
        ("clean (train 12,271)", df_clean[df_clean["key"].str.startswith("train/")]),
        ("clean (test 3,068)", df_clean[df_clean["key"].str.startswith("test/")]),
    ]:
        det = sub["detected_mask"].to_numpy(dtype=np.float64)
        conf = sub["det_conf"].to_numpy(dtype=np.float64)
        det_sel = det > 0
        results.append({
            "condition": label,
            "n": int(len(sub)),
            "detected_pct": round(float(det.mean() * 100.0), 2),
            "fail_pct": round(float((1.0 - det.mean()) * 100.0), 2),
            "mean_c_all": round(float(conf.mean()), 4),
            "mean_c_detected": round(float(conf[det_sel].mean()) if det_sel.any() else 0.0, 4),
        })

    for cond in ["gamma0.4", "gamma2.5", "gamma3.5", "occl_eyes", "occl_mouth"]:
        p = ROOT / "cache" / "stress" / f"rafdb_mediapipe_{cond}.parquet"
        if not p.exists():
            continue
        sub = pd.read_parquet(p)
        det = sub["detected_mask"].to_numpy(dtype=np.float64)
        conf = sub["det_conf"].to_numpy(dtype=np.float64)
        det_sel = det > 0
        results.append({
            "condition": f"stress:{cond}",
            "n": int(len(sub)),
            "detected_pct": round(float(det.mean() * 100.0), 2),
            "fail_pct": round(float((1.0 - det.mean()) * 100.0), 2),
            "mean_c_all": round(float(conf.mean()), 4),
            "mean_c_detected": round(float(conf[det_sel].mean()) if det_sel.any() else 0.0, 4),
        })
    return results


def benchmark_mediapipe_cpu(n_warmup: int = 5, n_timed: int = 200, seed: int = 42) -> dict:
    cfg = load_config("configs/base.yaml")
    te = read_split_table(cfg, "test")
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(te), size=min(n_warmup + n_timed, len(te)), replace=False)
    paths = [te.iloc[i]["path"] for i in idx]

    # Pre-load RGB images so benchmark measures MediaPipeExtractor (prep + landmarker + detector + ratios) cleanly
    imgs = [cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in paths]
    ex = MediaPipeExtractor(ROOT / "assets")
    try:
        for img in imgs[:n_warmup]:
            ex(img)
        times_ms = []
        det_count = 0
        for img in imgs[n_warmup:n_warmup + n_timed]:
            t0 = time.perf_counter()
            out = ex(img)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            det_count += int(out["detected"])
    finally:
        ex.close()

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=1))
    med_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    sps = float(1000.0 / mean_ms)
    return {
        "n_warmup": n_warmup,
        "n_timed": len(arr),
        "seed": seed,
        "detected_pct": round(100.0 * det_count / max(len(arr), 1), 2),
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(std_ms, 3),
        "median_ms": round(med_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "sps": round(sps, 2),
    }


@torch.no_grad()
def _predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    L, Y = [], []
    for b in loader:
        x = {k: v.to(device) for k, v in b.items() if torch.is_tensor(v)}
        out = model(x["img"], x["geo"], x["m"], x["c"])
        L.append(out["logits"].float().cpu().numpy())
        Y.append(b["y"].numpy())
    return np.concatenate(L), np.concatenate(Y)


def audit_calibration_tb() -> tuple[list[dict], list[dict]]:
    base_cfg = load_config("configs/base.yaml")
    dev = get_device("auto", base_cfg.get("dml_device_name"))
    clean_feats = load_features(repo_path(base_cfg["paths"]["features"]))
    splits_cache: dict[float, dict] = {}

    per_run = []
    by_exp = defaultdict(list)

    for run_name in CALIB_TARGETS:
        rd = ROOT / "runs" / run_name
        best_p = rd / "best.pt"
        if not best_p.exists():
            continue
        s = ck.load(best_p)
        cfg = s["cfg"]
        noise = float(cfg["data"].get("label_noise", 0.0))
        if noise not in splits_cache:
            splits_cache[noise] = make_splits(cfg)
        splits = splits_cache[noise]
        k = cfg["model"]["num_classes"]
        bs = cfg["data"]["batch_size"] * 2
        scaler = GeoScaler.from_state(s["scaler"])

        model = build_model(cfg)
        model.load_state_dict(s["model"])
        model.to(dev.device)

        # Val logits (needed to fit T and T+b on val ONLY)
        fv = attach_features(splits["val"], clean_feats)
        dl_val = make_loader(RafDataset(splits["val"], fv, scaler, cfg, train=False), bs)
        val_logits, val_y = _predict_logits(model, dl_val, dev.device)

        # Test logits: reuse preds_clean.npz if raw logits present, else forward pass
        npz_p = rd / "preds_clean.npz"
        used_cached_test = False
        if npz_p.exists():
            d = np.load(npz_p)
            if "logits" in d and "y" in d:
                test_logits, test_y = d["logits"], d["y"]
                used_cached_test = True
        if not used_cached_test:
            ft = attach_features(splits["test"], clean_feats)
            dl_test = make_loader(RafDataset(splits["test"], ft, scaler, cfg, train=False), bs)
            test_logits, test_y = _predict_logits(model, dl_test, dev.device)

        del model

        T = fit_temperature(val_logits, val_y)
        T_tb, b_tb = fit_temperature_and_bias(val_logits, val_y, l2=1e-3)

        m_pre = classification_metrics(test_logits, test_y, k)
        m_ts = classification_metrics(test_logits, test_y, k, T)
        m_tb = classification_metrics(test_logits, test_y, k, T_tb, b_tb)

        rec = {
            "run": run_name,
            "exp": cfg["exp_name"],
            "seed": int(cfg["seed"]),
            "test_logits_from_npz": used_cached_test,
            "T_scalar": round(T, 4),
            "T_tb": round(T_tb, 4),
            "bias_tb": [round(float(x), 4) for x in b_tb],
            "acc_pre": round(m_pre["acc"] * 100, 2),
            "f1_pre": round(m_pre["macro_f1"] * 100, 2),
            "ece_pre": round(m_pre["ece"] * 100, 2),
            "nll_pre": round(m_pre["nll"], 4),
            "brier_pre": round(m_pre["brier"], 4),
            "acc_ts": round(m_ts["acc"] * 100, 2),
            "f1_ts": round(m_ts["macro_f1"] * 100, 2),
            "ece_ts": round(m_ts["ece"] * 100, 2),
            "nll_ts": round(m_ts["nll"], 4),
            "brier_ts": round(m_ts["brier"], 4),
            "acc_tb": round(m_tb["acc"] * 100, 2),
            "f1_tb": round(m_tb["macro_f1"] * 100, 2),
            "ece_tb": round(m_tb["ece"] * 100, 2),
            "nll_tb": round(m_tb["nll"], 4),
            "brier_tb": round(m_tb["brier"], 4),
        }
        per_run.append(rec)
        by_exp[cfg["exp_name"]].append(rec)
        print(f"[calib] {run_name:28s} ECE pre={rec['ece_pre']:.2f}% | TS={rec['ece_ts']:.2f}% (T={T:.3f}) | "
              f"T+b={rec['ece_tb']:.2f}% (T={T_tb:.3f}) | F1 TS={rec['f1_ts']:.2f}% -> T+b={rec['f1_tb']:.2f}% | "
              f"NLL {rec['nll_ts']:.4f} -> {rec['nll_tb']:.4f}", flush=True)

    def _agg(vals):
        a = np.array(vals, dtype=np.float64)
        return f"{a.mean():.2f}" if len(a) == 1 else f"{a.mean():.2f} ± {a.std(ddof=1):.2f}"

    exp_summary = []
    for exp, recs in sorted(by_exp.items()):
        exp_summary.append({
            "exp": exp,
            "seeds": len(recs),
            "acc_ts": _agg([r["acc_ts"] for r in recs]),
            "acc_tb": _agg([r["acc_tb"] for r in recs]),
            "f1_ts": _agg([r["f1_ts"] for r in recs]),
            "f1_tb": _agg([r["f1_tb"] for r in recs]),
            "ece_pre": _agg([r["ece_pre"] for r in recs]),
            "ece_ts": _agg([r["ece_ts"] for r in recs]),
            "ece_tb": _agg([r["ece_tb"] for r in recs]),
            "nll_ts": round(float(np.mean([r["nll_ts"] for r in recs])), 4),
            "nll_tb": round(float(np.mean([r["nll_tb"] for r in recs])), 4),
            "brier_ts": round(float(np.mean([r["brier_ts"] for r in recs])), 4),
            "brier_tb": round(float(np.mean([r["brier_tb"] for r in recs])), 4),
        })
    return exp_summary, per_run


def format_markdown(mc_exp, mc_runs, mp_audit, mp_bench, cal_exp, cal_runs) -> str:
    lines = [
        "# Zero-Training Paper Diagnostics Summary",
        "",
        "Generated by `scripts/paper_diagnostics.py` (read-only over completed runs; test set never used for calibration fitting).",
        "",
        "---",
        "",
        "## 1. BatchNorm Micro-Chunk Audit & Overfitting Diagnostics (Existing Runs)",
        "",
        "### 1.1 Per-Experiment Summary",
        "",
        "| Experiment | Runs | Total Epochs | Epochs with `chunk < 32` | % Micro-Chunked | Min Chunk | Mean Best Ep (F1) | Mean Best Ep (NLL) | Final Train Loss | Final Val NLL | Final Gap (Val-Train) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in mc_exp:
        lines.append(
            f"| `{r['exp']}` | {r['runs']} | {r['total_epochs']} | {r['microchunked_epochs']} | "
            f"{r['pct_microchunked']:.2f}% | {r['min_chunk_seen']} | {r['mean_best_epoch_f1']:.1f} | "
            f"{r['mean_best_epoch_nll']:.1f} | {r['mean_final_train_loss']:.4f} | "
            f"{r['mean_final_val_nll']:.4f} | {r['mean_final_gap']:+.4f} |"
        )

    lines += [
        "",
        "### 1.2 Per-Run Details (Best Epoch & Train/Val Loss Gap)",
        "",
        "| Run | Epochs | Micro-Chunked Ep | Min Chunk | Best Ep (F1) | Best Val F1 (%) | Best Ep (NLL) | Best Val NLL | Final Train Loss | Final Val NLL | Gap | Train Time (min) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in mc_runs:
        lines.append(
            f"| `{r['run']}` | {r['epochs']} | {r['microchunked_epochs']} ({r['pct_microchunked_epochs']:.1f}%) | "
            f"{r['min_chunk']} | {r['best_epoch_f1']} | {r['best_val_f1']:.2f} | "
            f"{r['best_epoch_nll']} | {r['best_val_nll']:.4f} | {r['final_train_loss']:.4f} | "
            f"{r['final_val_nll']:.4f} | {r['final_loss_gap']:+.4f} | {r['total_epoch_time_min']:.1f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Per-Condition MediaPipe Audit",
        "",
        "| Condition | N | Detected (%) | Fail (%) | Mean `c` (All) | Mean `c` (Detected) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in mp_audit:
        lines.append(
            f"| `{r['condition']}` | {r['n']} | {r['detected_pct']:.2f}% | {r['fail_pct']:.2f}% | "
            f"{r['mean_c_all']:.4f} | {r['mean_c_detected']:.4f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. End-to-End CPU MediaPipe Speed Benchmark",
        "",
        f"- **Protocol:** `MediaPipeExtractor` (20% reflect pad + bicubic upscale to 256×256 + FaceLandmarker + BlazeFace + 14 ratios) on CPU, {mp_bench['n_warmup']} warmup + {mp_bench['n_timed']} random RAF-DB test images (seed={mp_bench['seed']}).",
        f"- **Mean ± Std:** **{mp_bench['mean_ms']:.2f} ± {mp_bench['std_ms']:.2f} ms/img**",
        f"- **Median / P95:** **{mp_bench['median_ms']:.2f} ms/img** / {mp_bench['p95_ms']:.2f} ms/img",
        f"- **Throughput:** **{mp_bench['sps']:.2f} samples/s (img/s)** (detected on benchmark subset: {mp_bench['detected_pct']:.1f}%)",
        "",
        "---",
        "",
        "## 4. Calibration Upgrade Check (`T` vs. `T + b` on Existing Checkpoints — Zero Retraining)",
        "",
        "Fitted via L-BFGS minimizing NLL on **val (1,228 images) ONLY** (`T + b` uses $10^{-3} \\|b\\|_2^2$ L2 penalty); evaluated on clean test (3,068 images).",
        "",
        "### 4.1 Per-Experiment Comparison (Mean ± Std)",
        "",
        "| Experiment | Seeds | Acc (TS) | Acc (T+b) | Macro-F1 (TS) | Macro-F1 (T+b) | ECE Pre (%) | ECE TS (%) | ECE T+b (%) | NLL (TS → T+b) | Brier (TS → T+b) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in cal_exp:
        lines.append(
            f"| `{r['exp']}` | {r['seeds']} | {r['acc_ts']} | {r['acc_tb']} | "
            f"{r['f1_ts']} | {r['f1_tb']} | {r['ece_pre']} | {r['ece_ts']} | **{r['ece_tb']}** | "
            f"{r['nll_ts']:.4f} → {r['nll_tb']:.4f} | {r['brier_ts']:.4f} → {r['brier_tb']:.4f} |"
        )

    lines += [
        "",
        "### 4.2 Per-Run Calibration Breakdown",
        "",
        "| Run | T (scalar) | T (T+b) | Acc TS → T+b | F1 TS → T+b | ECE Pre | ECE TS | ECE T+b | NLL TS → T+b | Brier TS → T+b |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in cal_runs:
        lines.append(
            f"| `{r['run']}` | {r['T_scalar']:.3f} | {r['T_tb']:.3f} | "
            f"{r['acc_ts']:.2f} → {r['acc_tb']:.2f} | {r['f1_ts']:.2f} → {r['f1_tb']:.2f} | "
            f"{r['ece_pre']:.2f}% | {r['ece_ts']:.2f}% | **{r['ece_tb']:.2f}%** | "
            f"{r['nll_ts']:.4f} → {r['nll_tb']:.4f} | {r['brier_ts']:.4f} → {r['brier_tb']:.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main():
    t0 = time.perf_counter()
    print("[diag] 1/4 Auditing BatchNorm micro-chunks & overfitting...", flush=True)
    mc_exp, mc_runs = audit_microchunk_and_overfitting()

    print("[diag] 2/4 Auditing clean + 5 stress MediaPipe parquet caches...", flush=True)
    mp_audit = audit_mediapipe_caches()

    print("[diag] 3/4 Benchmarking true end-to-end CPU MediaPipe speed (5 warmup + 200 timed)...", flush=True)
    mp_bench = benchmark_mediapipe_cpu()

    print("[diag] 4/4 Running T vs T+b calibration check on existing checkpoints...", flush=True)
    cal_exp, cal_runs = audit_calibration_tb()

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "microchunk_by_exp": mc_exp,
        "microchunk_by_run": mc_runs,
        "mediapipe_audit": mp_audit,
        "mediapipe_cpu_benchmark": mp_bench,
        "calibration_by_exp": cal_exp,
        "calibration_by_run": cal_runs,
    }
    out_json = ROOT / "reports" / "diagnostics.json"
    out_md = ROOT / "reports" / "diagnostics_summary.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = format_markdown(mc_exp, mc_runs, mp_audit, mp_bench, cal_exp, cal_runs)
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    print(f"[diag] Saved {out_md} and {out_json} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
