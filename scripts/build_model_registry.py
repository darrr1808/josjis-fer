"""Phase 1 — build `models.json` and `MODEL_LIST.md` from real eval.json files.

Zero training, zero invented numbers: every metric is aggregated from
runs/*/eval.json of the runs marked `published` in export/MANIFEST.json.

Outputs:
  models.json     machine-readable registry (used by the Streamlit app + README)
  MODEL_LIST.md   human-readable model list
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIB = timezone(timedelta(hours=7))

CONDITIONS = ["clean", "gamma0.4", "gamma2.5", "gamma3.5", "occl_eyes", "occl_mouth"]
COND_LABEL = {"clean": "Clean", "gamma0.4": "γ=0.4 (over-exposed)", "gamma2.5": "γ=2.5 (dark)",
              "gamma3.5": "γ=3.5 (very dark)", "occl_eyes": "Eyes occluded", "occl_mouth": "Mouth occluded"}
CLASS_NAMES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]


def mean_std(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return {"mean": m, "std": s, "n": len(vals)}


def get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def main() -> int:
    manifest = json.loads((ROOT / "export" / "MANIFEST.json").read_text(encoding="utf-8"))
    weights_dir = ROOT / "weights"
    checksums = {}
    if (weights_dir / "SHA256SUMS").exists():
        for line in (weights_dir / "SHA256SUMS").read_text().splitlines():
            h, _, name = line.partition("  ")
            if name:
                checksums[name] = h

    # ---- group runs by public id (published only) ----
    groups: dict[str, list[dict]] = {}
    legacy = []
    for r in manifest["runs"]:
        if r["status"] == "legacy":
            legacy.append({"run_dir": r["run_dir"], "reason": r["legacy_reason"],
                           "public_id": r["public_id"]})
            continue
        groups.setdefault(r["public_id"], []).append(r)

    # ---- bundle info on disk ----
    bundles = {}
    for p in sorted(weights_dir.glob("*_s42.pt")):
        pid = p.name[:-len("_s42.pt")]
        try:
            import torch
            # trusted: bundles are written by scripts/export_bundles.py (tensors + plain dicts only)
            meta = torch.load(p, map_location="cpu", weights_only=False)
            bundles[pid] = {
                "path": f"weights/{p.name}", "bytes": p.stat().st_size,
                "sha256": checksums.get(p.name), "format": meta.get("format"),
                "temperature": meta.get("temperature"),
            }
        except Exception as e:  # noqa: BLE001
            bundles[pid] = {"path": f"weights/{p.name}", "bytes": p.stat().st_size,
                            "sha256": checksums.get(p.name), "error": str(e)[:120]}

    release = {}
    for a in manifest["release_assets"]:
        release.setdefault(a["public_id"], []).append({"seed": a["seed"], "run_dir": a["run_dir"]})

    models = []
    for pid, runs in groups.items():
        evs = []
        for r in runs:
            p = ROOT / "runs" / r["run_dir"] / "eval.json"
            if p.exists():
                evs.append((r["seed"], json.loads(p.read_text(encoding="utf-8"))))
        if not evs:
            continue
        evs.sort(key=lambda t: t[0])
        seeds = [s for s, _ in evs]

        clean = lambda *keys: [get(e, "test", "clean", *keys) for _, e in evs]

        # per-condition macro-F1 (same under T — argmax unchanged)
        stress = {}
        for c in CONDITIONS:
            vals = [get(e, "test", c, "uncal", "macro_f1") for _, e in evs]
            if any(v is not None for v in vals):
                stress[c] = mean_std(vals)

        w_geo = {}
        for c in CONDITIONS:
            vals = [get(e, "test", c, "mean_w_geo") for _, e in evs]
            vals = [v for v in vals if v is not None]
            if vals:
                w_geo[c] = mean_std(vals)

        m = {
            "id": pid,
            "name": runs[0]["public_name"],
            "architecture": runs[0]["model_registry_name"],
            "uses_geo": runs[0]["model_registry_name"] in {"mp_mlp", "concat_fusion", "concat_balanced", "ug_dsf", "ug_dsf_v2"},
            "seeds": seeds,
            "n_seeds": len(seeds),
            "params_m": mean_std([get(e, "params_m") for _, e in evs]),
            "latency_ms_per_img": mean_std([get(e, "latency_ms_per_img") for _, e in evs]),
            "temperature": mean_std([get(e, "temperature") for _, e in evs]),
            "bundle": bundles.get(pid),
            "release_assets": release.get(pid, []),
            "source_runs": [r["run_dir"] for r in runs],
            "metrics": {
                "clean": {
                    "acc": mean_std(clean("uncal", "acc")),
                    "macro_f1": mean_std(clean("uncal", "macro_f1")),
                    "ece_pre": mean_std(clean("uncal", "ece")),
                    "ece_ts": mean_std(clean("cal", "ece")),
                    "ece_tb": mean_std(clean("cal_tb", "ece")),
                    "nll_pre": mean_std(clean("uncal", "nll")),
                    "nll_ts": mean_std(clean("cal", "nll")),
                    "brier_pre": mean_std(clean("uncal", "brier")),
                    "brier_ts": mean_std(clean("cal", "brier")),
                    "mp_fail_rate": mean_std(clean("mp_fail_rate")),
                },
                "stress_macro_f1": stress,
                "mean_w_geo": w_geo,
            },
        }
        models.append(m)

    # stable order: canonical 7 first (manifest order), then the rest
    canon_order = {b["public_id"]: i for i, b in enumerate(manifest["canonical_bundles"])}
    models.sort(key=lambda x: (canon_order.get(x["id"], 99), x["id"]))

    payload = {
        "schema": "josjis-fer-models/1",
        "generated_at_wib": datetime.now(WIB).isoformat(timespec="seconds"),
        "task": "7-class facial expression recognition (RAF-DB, single-label subset)",
        "class_names": CLASS_NAMES,
        "dataset": {"name": "RAF-DB single-label 7-class", "total": 15339,
                    "train": 11043, "val": 1228, "test": 3068,
                    "val_fraction": 0.1, "split_seed": 42},
        "bundle_policy": {
            "dir": "weights/", "seed_in_repo": 42, "n_bundles": len(bundles),
            "format_gate": manifest["policy"]["compression_gate"],
            "extra_seeds": "GitHub Releases (see weights/SHA256SUMS + src/inference.py ensure_weights)",
        },
        "counts": {"published_models": len(models), "in_repo_bundles": len(bundles),
                   "release_checkpoints": sum(len(v) for v in release.values()),
                   "legacy_runs": len(legacy)},
        "models": models,
        "legacy_runs": legacy,
    }
    (ROOT / "models.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ MODEL_LIST.md
    def pct(d, key, nd=2):
        v = d.get(key)
        if not v:
            return "—"
        s = f"{v['mean']*100:.{nd}f}"
        if v.get("std") is not None and v.get("n", 0) > 1:
            s += f" ± {v['std']*100:.{nd}f}"
        return s

    L = []
    L.append("# Model List — UG-DSF Facial Expression Recognition")
    L.append("")
    L.append(f"Generated from `runs/*/eval.json` on {payload['generated_at_wib']} · "
             f"{len(models)} published models · {len(bundles)} in-repo bundles (seed 42, fp16) · "
             f"{payload['counts']['release_checkpoints']} extra checkpoints on GitHub Releases.")
    L.append("")
    L.append("All numbers are **3-seed mean ± std** (seeds 42/43/44; E1b is seed 42 only) on the "
             "3,068-image RAF-DB test set. Lower ECE is better; ECE values are in %.")
    L.append("")
    L.append("## Clean test performance")
    L.append("")
    L.append("| ID | Model | Seeds | Params (M) | Acc (%) | Macro-F1 (%) | ECE pre (%) | ECE TS (%) | Bundle |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for m in models:
        c = m["metrics"]["clean"]
        b = m["bundle"]
        bl = f"`{b['path']}` ({b['bytes']/1e6:.1f} MB, {b['format']})" if b else "Release only"
        L.append(f"| {m['id']} | {m['name']} | {m['n_seeds']} | "
                 f"{m['params_m']['mean']:.2f} | {pct(c, 'acc')} | {pct(c, 'macro_f1')} | "
                 f"{pct(c, 'ece_pre')} | {pct(c, 'ece_ts')} | {bl} |")
    L.append("")
    L.append("## Stress Macro-F1 (%) — mean ± std over seeds")
    L.append("")
    L.append("| ID | " + " | ".join(COND_LABEL[c] for c in CONDITIONS) + " |")
    L.append("|---|" + "|".join(["---:"] * len(CONDITIONS)) + "|")
    for m in models:
        st = m["metrics"]["stress_macro_f1"]
        L.append(f"| {m['id']} | " + " | ".join(pct(st, c) for c in CONDITIONS) + " |")
    L.append("")
    L.append("## Release-only checkpoints (GitHub Releases)")
    L.append("")
    L.append("Downloaded on demand by `src.inference.ensure_weights(id, seed)` and verified "
             "against `weights/SHA256SUMS`.")
    L.append("")
    L.append("| ID | extra seeds | checkpoints |")
    L.append("|---|---:|---:|")
    for m in models:
        rel = m["release_assets"]
        if not rel:
            continue
        seeds = ", ".join(str(a["seed"]) for a in rel)
        L.append(f"| {m['id']} | {seeds} | {len(rel)} |")
    L.append("")
    L.append("## Superseded runs (kept for traceability, hidden from the app)")
    L.append("")
    def _public_reason(r: str) -> str:
        if "v1 architecture" in r:
            return "superseded architecture, replaced by the promoted UG-DSF"
        return r

    reasons: dict[str, int] = {}
    for l in legacy:
        r = _public_reason(l["reason"])
        reasons[r] = reasons.get(r, 0) + 1
    for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        L.append(f"- {n} run(s) — {reason}")
    L.append("")
    L.append("Their `eval.json` / `metrics.csv` stay on disk for auditability; they are never "
             "loaded by the app and carry no public model ID.")
    (ROOT / "MODEL_LIST.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print(f"wrote models.json ({len(models)} models, {len(bundles)} bundles)")
    print(f"wrote MODEL_LIST.md")
    for m in models:
        c = m["metrics"]["clean"]
        print(f"  {m['id']:22s} seeds={m['n_seeds']} acc={c['acc']['mean']*100:.2f} "
              f"f1={c['macro_f1']['mean']*100:.2f} ece_pre={c['ece_pre']['mean']*100:.2f} "
              f"ece_ts={c['ece_ts']['mean']*100:.2f} bundle={'yes' if m['bundle'] else 'no'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
