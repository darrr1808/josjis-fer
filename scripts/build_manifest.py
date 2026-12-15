#!/usr/bin/env python
"""Phase 0 — export manifest (inventory + freeze).

Read-only: scans runs/, hashes every best.pt, reads eval.json / best.pt metadata,
classifies each run (published vs legacy), and writes:

    export/MANIFEST.json   machine-readable inventory
    export/MANIFEST.md     human-readable summary

Nothing under runs/ or src/ is modified. Idempotent: re-running gives the same
JSON except `generated_at_wib`.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
EXPORT = ROOT / "export"

WIB = timezone(timedelta(hours=7))

# idx -> (public id, public name, model registry name)
PUBLIC = {
    "e1_resnet18_rgb": ("E1", "ResNet-18 baseline", "resnet18_rgb"),
    "e1_mobilenetv3_rgb": ("E1b", "MobileNetV3-Large", "mobilenetv3_rgb"),
    "e1_resnet18_darkaug": ("E1_darkaug", "ResNet-18 + Dark Augmentation", "resnet18_rgb"),
    "e2_mp_mlp": ("E2", "GeoMLP (MediaPipe only)", "mp_mlp"),
    "e3_mod_resnet18_rgb": ("E3", "Modified ResNet-18 (MSDF + CA)", "mod_resnet18_rgb"),
    "e4_concat_fusion": ("E4", "Naive Concatenation Fusion", "concat_fusion"),
    "e4_concat_balanced": ("E4_balanced", "Aux-Supervised Concatenation", "concat_balanced"),
    "e5_ug_dsf_v2": ("E5", "UG-DSF", "ug_dsf_v2"),
    "e6_resnet18_noise20": ("E6_ResNet18_noise20", "ResNet-18 (20% label noise)", "resnet18_rgb"),
    "e6_ug_dsf_v2_noise20": ("E6_UG-DSF_noise20", "UG-DSF (20% label noise)", "ug_dsf_v2"),
    # legacy (never shipped as a public model id)
    "e5_ug_dsf": ("LEGACY_e5_v1", "UG-DSF v1 (replaced)", "ug_dsf"),
    "e6_ug_dsf_noise20": ("LEGACY_e6_v1_noise20", "UG-DSF v1 (20% noise, replaced)", "ug_dsf"),
    "e6_ug_dsf_noise10": ("LEGACY_e6_v1_noise10", "UG-DSF v1 (10% noise, 1 seed)", "ug_dsf"),
    "e6_resnet18_noise10": ("LEGACY_e6_noise10", "ResNet-18 (10% noise, 1 seed)", "resnet18_rgb"),
    "e1_convnext_tiny_rgb": ("LEGACY_convnext", "ConvNeXt-Tiny (incomplete)", "convnext"),
    "smoke_ug_dsf": ("LEGACY_smoke", "Smoke test run", "ug_dsf"),
}

# 7 canonical in-repo bundles (seed 42): (public id, bundle filename stem)
CANONICAL = [
    ("E1", "e1_resnet18_rgb_s42"),
    ("E1_darkaug", "e1_resnet18_darkaug_s42"),
    ("E3", "e3_mod_resnet18_rgb_s42"),
    ("E4_balanced", "e4_concat_balanced_s42"),
    ("E5", "e5_ug_dsf_v2_s42"),
    ("E6_UG-DSF_noise20", "e6_ug_dsf_v2_noise20_s42"),
    ("E6_ResNet18_noise20", "e6_resnet18_noise20_s42"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_run(name: str) -> tuple[str, int | None]:
    """split 'e5_ug_dsf_v2_s42' -> ('e5_ug_dsf_v2', 42)."""
    stem = name.rsplit("_s", 1)
    if len(stem) == 2 and stem[1].isdigit():
        return stem[0], int(stem[1])
    return name, None


def classify(exp: str, name: str, has_done: bool, has_eval: bool) -> tuple[bool, str]:
    """returns (is_legacy, reason)."""
    if name.startswith("smoke_"):
        return True, "smoke test run (excluded from all tables)"
    if "convnext" in name or not has_done or not has_eval:
        return True, "incomplete run (no DONE/eval.json)"
    if exp == "e5_ug_dsf":
        return True, "v1 architecture, replaced by promoted UG-DSF"
    if exp == "e6_ug_dsf_noise20":
        return True, "v1 architecture, replaced by promoted UG-DSF"
    if "noise10" in name:
        return True, "1-seed 10% label-noise run, omitted from 3-seed tables"
    if exp not in PUBLIC:
        return True, "unrecognized experiment"
    return False, ""


def main() -> int:
    runs = sorted([d for d in RUNS.iterdir() if d.is_dir()], key=lambda p: p.name)
    records = []
    for d in runs:
        name = d.name
        if name == "logs":
            continue
        exp, seed = split_run(name)
        has_done = (d / "DONE").exists()
        has_eval = (d / "eval.json").exists()
        legacy, reason = classify(exp, name, has_done, has_eval)
        pub = PUBLIC.get(exp, (f"UNKNOWN_{exp}", exp, "unknown"))
        rec = {
            "run_dir": name,
            "exp": exp,
            "seed": seed,
            "public_id": pub[0],
            "public_name": pub[1],
            "model_registry_name": pub[2],
            "status": "legacy" if legacy else "published",
            "legacy_reason": reason,
            "has_done": has_done,
            "has_eval": has_eval,
            "has_best_pt": (d / "best.pt").exists(),
            "best_pt_bytes": None,
            "best_pt_sha256": None,
            "params": None,
            "best_epoch": None,
            "best_val_f1": None,
            "used_ema": None,
            "clean_test_acc": None,
            "clean_test_f1": None,
            "clean_test_ece_pre": None,
            "clean_test_ece_ts": None,
            "mean_w_geo_clean": None,
            "mp_fail_rate_clean": None,
        }
        bp = d / "best.pt"
        if bp.exists():
            rec["best_pt_bytes"] = bp.stat().st_size
            rec["best_pt_sha256"] = sha256_file(bp)
            try:
                # weights_only=False is safe here: these checkpoints were produced by
                # this repo's own trainer (state_dict + plain cfg/scaler dicts), and
                # the manifest only reads scalar metadata from them.
                ck = torch.load(bp, map_location="cpu", weights_only=False)
                if isinstance(ck, dict):
                    rec["best_epoch"] = ck.get("epoch")
                    rec["best_val_f1"] = ck.get("best_f1")
                    rec["used_ema"] = ck.get("used_ema")
                    ms = ck.get("model")
                    if isinstance(ms, dict):
                        rec["params"] = int(sum(v.numel() for v in ms.values() if hasattr(v, "numel")))
            except Exception as e:  # noqa: BLE001
                rec["load_error"] = str(e)[:200]
        ep = d / "eval.json"
        if ep.exists():
            try:
                ev = json.loads(ep.read_text())
                clean = (ev.get("test") or {}).get("clean") or {}
                # eval.json nests metrics: test.<cond>.{uncal,cal,cal_tb}.{acc,macro_f1,ece,...}
                uncal = clean.get("uncal") or {}
                cal = clean.get("cal") or {}
                rec["clean_test_acc"] = uncal.get("acc")
                rec["clean_test_f1"] = uncal.get("macro_f1")
                rec["clean_test_ece_pre"] = uncal.get("ece")
                rec["clean_test_ece_ts"] = cal.get("ece")
                rec["mean_w_geo_clean"] = clean.get("mean_w_geo")
                rec["mp_fail_rate_clean"] = clean.get("mp_fail_rate")
                rec["eval_params_m"] = ev.get("params_m")
                rec["temperature"] = ev.get("temperature")
            except Exception as e:  # noqa: BLE001
                rec["eval_error"] = str(e)[:200]
        records.append(rec)

    by_dir = {r["run_dir"]: r for r in records}

    # canonical bundles
    canonical = []
    for pid, rdir in CANONICAL:
        r = by_dir.get(rdir)
        if r is None:
            canonical.append({"public_id": pid, "run_dir": rdir, "missing": True})
            continue
        p = r["params"] or 0
        canonical.append({
            "public_id": pid,
            "public_name": r["public_name"],
            "run_dir": rdir,
            "source_best_pt_sha256": r["best_pt_sha256"],
            "source_best_pt_bytes": r["best_pt_bytes"],
            "params": p,
            "bundle_path": f"weights/{pid}_s42.pt",
            "est_int8_bytes": p + 128 * 1024,
            "est_fp16_bytes": int(p * 2 + 48 * 1024),
            "est_fp32_bytes": int(p * 4 + 48 * 1024),
            "format": "pending-phase1-gate",
        })

    # release assets = published runs that are NOT the 7 canonical s42 bundles
    canonical_dirs = {d for _, d in CANONICAL}
    release = []
    for r in records:
        if r["status"] != "published":
            continue
        if r["run_dir"] in canonical_dirs:
            continue
        release.append({
            "public_id": r["public_id"],
            "seed": r["seed"],
            "run_dir": r["run_dir"],
            "reason": "extra_seed" if r["public_id"] + "_s42" in {x[0] + "_s42" for x in CANONICAL} or True else "extra_model",
            "best_pt_sha256": r["best_pt_sha256"],
            "best_pt_bytes": r["best_pt_bytes"],
        })
    # tag reason properly: extra_seed if the same public_id has a canonical s42 bundle
    canon_pids = {pid for pid, _ in CANONICAL}
    for a in release:
        a["reason"] = "extra_seed" if a["public_id"] in canon_pids else "extra_model"

    payload = {
        "schema": "josjis-fer-export-manifest/1",
        "generated_at_wib": datetime.now(WIB).isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "host": platform.node(),
        },
        "policy": {
            "repo": "darrr1808/josjis-fer (public, no Git LFS)",
            "in_repo_bundles": 7,
            "bundle_dir": "weights/",
            "compression_gate": "INT8 if argmax_agreement>=99.8% and ECE_drift<0.002 else fp16",
            "legacy": "eval.json/metrics.csv kept and tagged legacy; hidden from app dropdown",
            "release_assets": "extra seeds (s43/s44) + non-canonical published models via GitHub Releases with sha256 check",
        },
        "counts": {
            "run_dirs": len(records),
            "published": sum(1 for r in records if r["status"] == "published"),
            "legacy": sum(1 for r in records if r["status"] == "legacy"),
            "with_best_pt": sum(1 for r in records if r["has_best_pt"]),
            "total_best_pt_bytes": sum(r["best_pt_bytes"] or 0 for r in records),
        },
        "canonical_bundles": canonical,
        "release_assets": release,
        "runs": records,
    }

    EXPORT.mkdir(exist_ok=True)
    (EXPORT / "MANIFEST.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ---- human readable ----
    lines = []
    lines.append("# Export Manifest — Phase 0 Freeze")
    lines.append("")
    lines.append(f"Generated: {payload['generated_at_wib']}")
    lines.append("")
    c = payload["counts"]
    lines.append(f"- Run directories scanned: **{c['run_dirs']}** "
                 f"({c['published']} published, {c['legacy']} legacy)")
    lines.append(f"- Checkpoints present: **{c['with_best_pt']}** "
                 f"({c['total_best_pt_bytes']/1e6:.1f} MB fp32 on disk)")
    lines.append("- Repo: `darrr1808/josjis-fer`, public, **no Git LFS**")
    lines.append("")
    lines.append("## 7 canonical in-repo bundles (`weights/`, seed 42)")
    lines.append("")
    lines.append("| id | run_dir | params (M) | fp32 MB | fp16 est MB | int8 est MB |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for b in canonical:
        if b.get("missing"):
            lines.append(f"| {b['public_id']} | {b['run_dir']} | MISSING | | | |")
            continue
        lines.append(
            f"| {b['public_id']} | `{b['run_dir']}` | {b['params']/1e6:.2f} | "
            f"{b['est_fp32_bytes']/1e6:.1f} | {b['est_fp16_bytes']/1e6:.1f} | {b['est_int8_bytes']/1e6:.1f} |"
        )
    lines.append("")
    lines.append("Totals — fp32: "
                 f"{sum(b.get('est_fp32_bytes',0) for b in canonical)/1e6:.1f} MB, "
                 f"fp16: {sum(b.get('est_fp16_bytes',0) for b in canonical)/1e6:.1f} MB, "
                 f"int8: {sum(b.get('est_int8_bytes',0) for b in canonical)/1e6:.1f} MB")
    lines.append("")
    lines.append("## Release assets (planned, GitHub Releases)")
    lines.append("")
    lines.append(f"{len(release)} checkpoints: extra seeds (s43/s44) + non-canonical published models.")
    lines.append("")
    lines.append("| public_id | seed | run_dir | reason | MB |")
    lines.append("|---|---:|---|---|---:|")
    for a in release:
        lines.append(f"| {a['public_id']} | {a['seed'] or '-'} | `{a['run_dir']}` | {a['reason']} | "
                     f"{(a['best_pt_bytes'] or 0)/1e6:.1f} |")
    lines.append("")
    lines.append("## All runs")
    lines.append("")
    lines.append("| run_dir | status | epoch | best_val_f1 | clean acc | clean F1 | ECE pre | ECE TS | best.pt MB | sha256 (12) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in records:
        lines.append(
            f"| `{r['run_dir']}` | {r['status']} | "
            f"{r['best_epoch'] if r['best_epoch'] is not None else '-'} | "
            f"{r['best_val_f1'] if r['best_val_f1'] is not None else '-'} | "
            f"{r['clean_test_acc'] if r['clean_test_acc'] is not None else '-'} | "
            f"{r['clean_test_f1'] if r['clean_test_f1'] is not None else '-'} | "
            f"{r['clean_test_ece_pre'] if r['clean_test_ece_pre'] is not None else '-'} | "
            f"{r['clean_test_ece_ts'] if r['clean_test_ece_ts'] is not None else '-'} | "
            f"{(r['best_pt_bytes'] or 0)/1e6:.1f} | "
            f"{r['best_pt_sha256'][:12] if r['best_pt_sha256'] else '-'} |"
        )
    lines.append("")
    lines.append("## Legacy runs (kept, tagged, hidden from dropdown)")
    lines.append("")
    for r in records:
        if r["status"] == "legacy":
            lines.append(f"- `{r['run_dir']}` — {r['legacy_reason']}")
    lines.append("")
    (EXPORT / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {EXPORT / 'MANIFEST.json'}")
    print(f"wrote {EXPORT / 'MANIFEST.md'}")
    print(json.dumps(payload["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
