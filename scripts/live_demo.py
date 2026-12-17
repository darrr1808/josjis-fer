"""Standalone live demo for UG-DSF — no Streamlit, native OpenCV window.

Same pipeline as the app's Live tab: source frame -> BlazeFace face crop -> MediaPipe
geometry -> model -> EMA smoothing -> annotated frame (label, w_geo, class bars, HUD).

    python scripts/live_demo.py                        # first camera, else RAF-DB test images
    python scripts/live_demo.py --list-cameras
    python scripts/live_demo.py --source cam:1         # pick a camera by index
    python scripts/live_demo.py --source "cam:Camo"    # ... or by part of its device name
    python scripts/live_demo.py --source video:clip.mp4 --record out.mp4
    python scripts/live_demo.py --source images --max-frames 200 --headless   # timing only
    python scripts/live_demo.py --model E1 --no-crop   # RGB-only model, whole frame

Window keys: q / Esc quit · s save snapshot PNG (runtime/) · r toggle recording (with --record)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from streamlit_app import live  # noqa: E402

CONDITIONS = ["clean", "gamma0.4", "gamma2.5", "gamma3.5", "occl_eyes", "occl_mouth"]


# ----------------------------------------------------------------------------- helpers
def registry() -> dict:
    return json.loads((ROOT / "models.json").read_text(encoding="utf-8"))


def find_model(public_id: str) -> tuple[dict, Path]:
    for m in registry()["models"]:
        if str(m.get("id", "")).lower() == public_id.lower():
            b = m.get("bundle")
            if not b:
                raise SystemExit(f"model {public_id} ships no bundle in this repo "
                                 "(only the published seed-42 bundles are in weights/)")
            return m, ROOT / b["path"]
    ids = ", ".join(str(m.get("id")) for m in registry()["models"] if m.get("bundle"))
    raise SystemExit(f"unknown model {public_id!r}; bundled models: {ids}")


def test_images(limit: int = 64) -> list[str]:
    import pandas as pd
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    p = cfg["paths"]
    root = Path(p["dataset_root"])
    df = pd.read_csv(root / p["test_csv"])
    rng = np.random.default_rng(7)
    pick = rng.choice(len(df), size=min(limit, len(df)), replace=False)
    out: list[str] = []
    for i in pick:
        row = df.iloc[int(i)]
        f = root / p["image_root_subdir"] / "test" / str(int(row["label"])) / str(row["image"])
        if f.exists():
            out.append(str(f))
    if not out:
        raise SystemExit("no RAF-DB test images found — check configs/base.yaml paths.dataset_root")
    return out


def pick_source(spec: str | None):
    """spec: None/'auto' | 'cam:N' | 'cam:<name part>' | 'video:<path>' | 'images' | '<N>'"""
    names = live.list_cameras()
    s = (spec or "auto").strip()
    if s == "auto":
        if names:
            return live.FrameSource("cam", 0, name=names[0])
        return live.FrameSource("images", images=test_images())
    if s == "images":
        return live.FrameSource("images", images=test_images())
    if s.startswith("video:"):
        return live.FrameSource("video", target=s.split(":", 1)[1])
    if s.startswith("cam:"):
        s = s.split(":", 1)[1]
    if s.isdigit():
        idx = int(s)
        return live.FrameSource("cam", idx, name=names[idx] if idx < len(names) else None)
    low = s.lower()
    for i, n in enumerate(names):
        if low in n.lower():
            return live.FrameSource("cam", i, name=n)
    raise SystemExit(f"no camera matches {spec!r}; devices: {names or '(none)'}")


# ------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="UG-DSF standalone live demo (OpenCV window)")
    ap.add_argument("--model", default="E5", help="public model id from models.json (default E5)")
    ap.add_argument("--source", default="auto",
                    help="auto | cam:N | cam:<name> | video:<path> | images (RAF-DB test cycle)")
    ap.add_argument("--device", default="auto", help="auto | cpu | dml:0 | dml:1 | cuda:0 | rocm:0 ...")
    ap.add_argument("--condition", default="clean", choices=CONDITIONS,
                    help="stress condition applied to every frame")
    ap.add_argument("--no-crop", action="store_true", help="feed the whole frame (no BlazeFace crop)")
    ap.add_argument("--no-smooth", action="store_true", help="disable probability EMA")
    ap.add_argument("--record", default=None, help="write the annotated stream to this .mp4")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = endless)")
    ap.add_argument("--headless", action="store_true", help="no window; print timing only")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    if a.list_cameras:
        names = live.list_cameras()
        print("\n".join(f"{i}: {n}" for i, n in enumerate(names)) or "(no camera found)")
        return
    if a.list_models:
        for m in registry()["models"]:
            if m.get("bundle"):
                print(f"{m['id']:<22s} {m['name']}  ({m['bundle']['path']}, uses_geo={m.get('uses_geo')})")
        return

    from src import runtime
    from src.inference import ModelBundle

    meta, wpath = find_model(a.model)
    bundle = ModelBundle.from_file(wpath)
    prof = runtime.resolve(a.device)
    dev = prof.device()
    extractor = None
    if bundle.uses_geo:
        from src.mp_features import MediaPipeExtractor
        extractor = MediaPipeExtractor(ROOT / "assets")

    src = pick_source(a.source)
    if not src.is_open:
        raise SystemExit(f"cannot open source {a.source!r} (device busy or missing)")
    if not a.quiet:
        print(f"model {meta['id']} ({meta['name']}) | {prof.label} | source: {src.describe()} | "
              f"condition: {a.condition} | crop: {not a.no_crop} | smooth: {not a.no_smooth}")

    win = f"UG-DSF live — {meta['id']} · {src.describe()} — q quit · s snapshot · r rec"
    if not a.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    record_path = Path(a.record).expanduser().resolve() if a.record else None
    rec_on = record_path is not None
    writer = None
    ema = None
    ts: deque[float] = deque(maxlen=40)
    lat: list[float] = []
    n = 0
    t_start = time.perf_counter()

    try:
        while True:
            frame = src.read()
            if frame is None:
                print("source returned no frame — stopping")
                break
            t0 = time.perf_counter()
            out, status, box = live.analyze(bundle, frame, extractor, dev,
                                            condition=a.condition, crop=not a.no_crop)
            ms = (time.perf_counter() - t0) * 1000.0
            lat.append(ms)
            now = time.perf_counter()
            ts.append(now)
            fps = ((len(ts) - 1) / (ts[-1] - ts[0])) if len(ts) > 1 and ts[-1] > ts[0] else 0.0

            if out is None:
                ann = live.annotate(frame, hud=f"{status} | {ms:.0f} ms | fps {fps:.1f} | {prof.label}")
                line = status
            else:
                probs = np.asarray(out["probs"], dtype="float64")
                if not a.no_smooth:
                    if ema is not None and ema.shape == probs.shape:
                        probs = 0.65 * ema + 0.35 * probs
                    ema = probs
                else:
                    ema = None
                pred = int(np.argmax(probs))
                label = bundle.class_names[pred]
                conf = float(probs[pred])
                disp = dict(out)
                disp.update(label=label, confidence=conf)
                ann = live.annotate(frame, disp, box,
                                    hud=f"fps {fps:.1f} | {ms:.0f} ms | {prof.label}",
                                    probs=probs, classes=bundle.class_names)
                line = f"{label} {conf * 100:.1f}%"

            n += 1
            if rec_on and record_path is not None:
                if writer is None:
                    h, w = ann.shape[:2]
                    record_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(record_path), cv2.VideoWriter.fourcc(*"mp4v"),
                                             20.0, (w, h))
                writer.write(cv2.cvtColor(ann, cv2.COLOR_RGB2BGR))

            if a.headless:
                if not a.quiet and n % 25 == 0:
                    print(f"frame {n:4d} | {line:<22s} | {ms:.0f} ms | fps {fps:.1f}")
            else:
                cv2.imshow(win, cv2.cvtColor(ann, cv2.COLOR_RGB2BGR))
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("s"):
                    snap = ROOT / "runtime" / f"live_snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    snap.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(snap), cv2.cvtColor(ann, cv2.COLOR_RGB2BGR))
                    print("snapshot", snap)
                if k == ord("r"):
                    rec_on = (not rec_on) and record_path is not None
                    print("recording", "ON" if rec_on else "OFF")

            if a.max_frames and n >= a.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.release()
        if writer is not None:
            writer.release()
        if not a.headless:
            cv2.destroyAllWindows()

    dur = time.perf_counter() - t_start
    if lat:
        arr = np.asarray(lat)
        print(f"frames {n} in {dur:.1f}s | mean fps {n / max(dur, 1e-6):.1f} | "
              f"per-frame ms mean {arr.mean():.1f} p50 {np.percentile(arr, 50):.1f} "
              f"p95 {np.percentile(arr, 95):.1f} | {prof.label}")
    if record_path is not None:
        print("recording target:", record_path)


if __name__ == "__main__":
    main()
