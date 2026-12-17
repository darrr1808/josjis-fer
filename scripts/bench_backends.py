"""Benchmark the shipped UG-DSF bundles on every compute device this machine exposes.

    python scripts/bench_backends.py                 # default: E1 + E5, all devices, 40 images
    python scripts/bench_backends.py --n 20 --models E5
    python scripts/bench_backends.py --devices cpu,dml:0

Writes reports/device_benchmark.md (+ .json) with, per device and model:
  * forward      — model only, one 224x224 tensor, median ms/img (no preprocessing, no MediaPipe)
  * predict      — ModelBundle.predict_image, median ms/img (transform + MediaPipe for gated models + model)
  * live loop    — live.analyze on a 640x480 frame with BlazeFace crop (what the Live tab / live_demo.py does)
  * throughput   — 1000 / predict ms
plus the standalone MediaPipe geometry cost on the CPU.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from streamlit_app import live  # noqa: E402
from src import runtime  # noqa: E402
from src.inference import ModelBundle, build_eval_transform  # noqa: E402


def registry() -> dict:
    return json.loads((ROOT / "models.json").read_text(encoding="utf-8"))


def bundle_path(public_id: str) -> Path:
    for m in registry()["models"]:
        if m.get("id") == public_id and m.get("bundle"):
            return ROOT / m["bundle"]["path"]
    raise SystemExit(f"no bundle for model {public_id!r}")


def sample_images(n: int) -> list[str]:
    import pandas as pd
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    p = cfg["paths"]
    root = Path(p["dataset_root"])
    df = pd.read_csv(root / p["test_csv"])
    df = df.sort_values("image")
    out = []
    for _, row in df.iterrows():
        f = root / p["image_root_subdir"] / "test" / str(int(row["label"])) / str(row["image"])
        if f.exists():
            out.append(str(f))
        if len(out) >= n:
            break
    if not out:
        raise SystemExit("no RAF-DB test images found (configs/base.yaml paths.dataset_root)")
    return out


def read_rgb(path: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def stats(v: list[float]) -> dict:
    a = np.asarray(v, dtype="float64")
    return {"median": float(np.median(a)), "mean": float(a.mean()), "p95": float(np.percentile(a, 95))}


def bench_device(profile: runtime.DeviceProfile, models: list[str], images: list[np.ndarray],
                 extractor, n_crop: int) -> list[dict]:
    rows: list[dict] = []
    dev = profile.device()
    tf = build_eval_transform(224)
    for mid in models:
        bundle = ModelBundle.from_file(bundle_path(mid))
        x = tf(np.ascontiguousarray(images[0])).unsqueeze(0)
        geo = torch.zeros(1, bundle.geo_dim)

        # warmup (loads weights onto the device, builds caches)
        for im in images[:5]:
            bundle.predict_image(im, extractor=extractor if bundle.uses_geo else None, device=dev)

        fwd: list[float] = []
        for _ in range(max(10, len(images) // 2)):
            t0 = time.perf_counter()
            bundle.predict_tensor(x, geo, torch.ones(1), torch.ones(1), dev)
            fwd.append((time.perf_counter() - t0) * 1000.0)

        pred: list[float] = []
        for im in images:
            t0 = time.perf_counter()
            bundle.predict_image(im, extractor=extractor if bundle.uses_geo else None, device=dev)
            pred.append((time.perf_counter() - t0) * 1000.0)

        # RGB-only models have no face-crop step (crop needs the geometric extractor) -> whole frame
        loop_crop = bool(bundle.uses_geo)
        loop: list[float] = []
        for im in images[:n_crop]:
            frame = np.full((480, 640, 3), 70, np.uint8)
            frame[110:370, 190:450] = cv2.resize(im, (260, 260), interpolation=cv2.INTER_CUBIC)
            t0 = time.perf_counter()
            live.analyze(bundle, frame, extractor if bundle.uses_geo else None, dev, crop=loop_crop)
            loop.append((time.perf_counter() - t0) * 1000.0)

        rows.append({
            "device": profile.key, "device_label": profile.label, "kind": profile.kind,
            "model": mid, "uses_geo": bool(bundle.uses_geo),
            "params_m": round(bundle.num_params() / 1e6, 2),
            "forward_ms": stats(fwd), "predict_ms": stats(pred), "live_loop_ms": stats(loop),
            "live_loop_crop": loop_crop,
            "img_per_s": round(1000.0 / stats(pred)["median"], 1),
        })
        del bundle
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="images for predict_image timing")
    ap.add_argument("--n-crop", type=int, default=20, help="frames for the 640x480 live-loop timing")
    ap.add_argument("--models", default="E1,E5")
    ap.add_argument("--devices", default="all", help="all | cpu | dml:0,dml:1 ...")
    ap.add_argument("--out", default="reports/device_benchmark.md")
    ap.add_argument("--json-out", default="reports/device_benchmark.json")
    a = ap.parse_args()

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    profs = list(runtime.available_devices())
    if a.devices != "all":
        want = [d.strip() for d in a.devices.split(",")]
        profs = [p for p in profs if p.key in want]
    if not profs:
        raise SystemExit("no matching device profiles")

    paths = sample_images(a.n)
    images = [read_rgb(p) for p in paths]

    from src.mp_features import MediaPipeExtractor
    extractor = MediaPipeExtractor(ROOT / "assets")

    # standalone MediaPipe cost on the CPU (scaler loaded once, outside the timed loop)
    from src.inference import extract_geo
    _scaler = ModelBundle.from_file(bundle_path("E5")).scaler
    for im in images[:3]:  # warmup
        extract_geo(im, extractor, _scaler)
    geo_ms: list[float] = []
    for im in images[: min(20, len(images))]:
        t0 = time.perf_counter()
        extract_geo(im, extractor, _scaler)
        geo_ms.append((time.perf_counter() - t0) * 1000.0)
    geo_stats = stats(geo_ms)

    rows: list[dict] = []
    errors: list[dict] = []
    for prof in profs:
        try:
            print(f"[bench] {prof.key}: {prof.label} ...", flush=True)
            rows += bench_device(prof, models, images, extractor, a.n_crop)
        except Exception as e:  # noqa: BLE001 - a device can fail (driver, iGPU OOM, ...)
            print(f"[bench] {prof.key} FAILED: {type(e).__name__}: {e}", flush=True)
            errors.append({"device": prof.key, "label": prof.label, "error": f"{type(e).__name__}: {e}"})

    meta = {
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.platform(), "python": sys.version.split()[0],
        "torch": torch.__version__,
        "images": a.n, "crop_frames": a.n_crop,
        "mediapipe_cpu_ms": geo_stats,
        "rows": rows, "errors": errors,
    }
    (ROOT / a.json_out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.json_out).write_text(json.dumps(meta, indent=1), encoding="utf-8")

    lines = [
        "# Device benchmark — UG-DSF bundles",
        "",
        f"_{meta['generated']} · {meta['platform']} · Python {meta['python']} · torch {meta['torch']}_",
        "",
        f"Inputs: {a.n} RAF-DB test images (100×100 aligned) and {a.n_crop} synthetic 640×480 frames "
        "with a 260 px face for the live-loop column. One image per call (batch 1), as in the live "
        "app. Median over all timed calls; p95 in the JSON.",
        "",
        "| device | model | params (M) | forward ms | predict_image ms | live loop (crop) ms | images/s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        loop_txt = f"{r['live_loop_ms']['median']:.1f}" if r.get("live_loop_crop") else \
            f"{r['live_loop_ms']['median']:.1f} †"
        lines.append(
            f"| {r['device_label']} (`{r['device']}`, {r['kind']}) | {r['model']} | {r['params_m']:.2f} | "
            f"{r['forward_ms']['median']:.1f} | {r['predict_ms']['median']:.1f} | "
            f"{loop_txt} | {r['img_per_s']:.0f} |"
        )
    lines += [
        "",
        f"- **MediaPipe geometry alone (CPU)**: median **{geo_stats['median']:.1f} ms/img** "
        f"(mean {geo_stats['mean']:.1f}, p95 {geo_stats['p95']:.1f}). It is included in `predict_image` "
        "and `live loop` for gated models (E5, E3, E1_darkaug, E4_balanced, E6_*) and skipped for RGB-only "
        "models (E1).",
        "- `forward` is the model only on a prepared 224×224 tensor — the number that says how much "
        "GPU work a frame really is (~5 ms for ResNet-18 on the RX 6700S).",
        "- `live loop` = BlazeFace detection on the 640×480 frame → square crop → MediaPipe geometry "
        "+ model → whatever the device does with the CNN. † RGB-only models (E1) have no crop step "
        "(crop uses the geometric extractor) → whole frame is fed directly, so the number is just "
        "transform + CNN on a 640×480 input.",
    ]
    if errors:
        lines += ["", "## Failed devices", ""]
        lines += [f"- `{e['device']}` ({e['label']}): {e['error']}" for e in errors]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({len(rows)} rows, {len(errors)} failed devices)")


if __name__ == "__main__":
    main()
