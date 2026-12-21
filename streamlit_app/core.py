"""Streamlit support layer for the UG-DSF test server.

Everything that touches torch / MediaPipe / disk lives here so `app.py` stays pure UI.

Memory policy (must stay safe on a CPU-only 1 GB container):
  * bundles are cached with @st.cache_resource(max_entries=2) — at most two models
    (<= ~50 MB of fp16 weights each, dequantized to fp32 in RAM) are resident
  * MediaPipe extractor is a singleton (@st.cache_resource(max_entries=1))
  * the test table / feature parquet are read once
  * the side-by-side tab walks models strictly sequentially and clears the bundle
    cache between models (see `clear_bundle_cache`)
"""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]

CONDITIONS = ["clean", "gamma0.4", "gamma2.5", "gamma3.5", "occl_eyes", "occl_mouth"]
COND_LABELS = {
    "clean": "Clean",
    "gamma0.4": "γ = 0.4 (over-exposed)",
    "gamma2.5": "γ = 2.5 (dark)",
    "gamma3.5": "γ = 3.5 (very dark)",
    "occl_eyes": "Eyes occluded",
    "occl_mouth": "Mouth occluded",
}


# ----------------------------------------------------------------------- registry
@st.cache_data(show_spinner=False)
def registry() -> dict:
    return json.loads((ROOT / "models.json").read_text(encoding="utf-8"))


def models_with_bundle() -> list[dict]:
    """Models that ship a checkpoint inside weights/ (work offline from a plain clone)."""
    return [m for m in registry()["models"] if m.get("bundle")]


def model_meta(public_id: str) -> dict:
    return next(m for m in registry()["models"] if m["id"] == public_id)


# ------------------------------------------------------------------------ bundles
@st.cache_resource(max_entries=2, show_spinner=False)
def _load_bundle(public_id: str, path: str, mtime: float):
    from src.inference import ModelBundle
    return ModelBundle.from_file(ROOT / path)


def get_bundle(public_id: str):
    b = model_meta(public_id)["bundle"]
    p = ROOT / b["path"]
    return _load_bundle(public_id, b["path"], p.stat().st_mtime)


def clear_bundle_cache() -> None:
    """Drop every cached bundle (used by the sequential side-by-side sweep)."""
    _load_bundle.clear()


@st.cache_resource(max_entries=1, show_spinner=False)
def get_extractor():
    from src.mp_features import MediaPipeExtractor
    return MediaPipeExtractor(ROOT / "assets")


# ------------------------------------------------------------------------- device
@st.cache_data(show_spinner=False)
def device_profiles() -> list[dict]:
    """All usable devices (CUDA / ROCm / DirectML / MPS / CPU) in preference order."""
    from src import runtime
    return [p.as_dict() for p in runtime.available_devices()]


@st.cache_data(show_spinner=False)
def auto_device() -> dict:
    """The profile 'auto' resolves to on this machine."""
    from src import runtime
    return runtime.resolve("auto").as_dict()


@st.cache_data(ttl=15, show_spinner=False)
def camera_list() -> list[str]:
    """Video capture devices (names, DirectShow order). TTL-cached; call .clear() to rescan."""
    from streamlit_app import live as _live
    return _live.list_cameras()


def gpu_available() -> bool:
    return any(p["key"] != "cpu" for p in device_profiles())


def device_for(kind: str):
    """Preference key ('auto' | 'cpu' | 'cuda:0' | 'rocm:0' | 'dml:0' | ...) -> torch device."""
    from src import runtime
    return runtime.torch_device_for(kind or "cpu")


# -------------------------------------------------------------------------- data
def _root_ready(root: Path, p: dict) -> bool:
    return (root / p["test_csv"]).exists() and (root / p["image_root_subdir"]).exists()


def _paths() -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    p = cfg["paths"]
    # Cloud / alternate dataset location: JOSJIS_DATASET_ROOT replaces paths.dataset_root when
    # set (e.g. JOSJIS_DATASET_ROOT=/nonexistent simulates a dataset-less deployment). Unset
    # keeps the config value unchanged.
    override = os.environ.get("JOSJIS_DATASET_ROOT", "").strip()
    if override:
        p["dataset_root"] = override
    # Dataset-less host (e.g. Streamlit Cloud): when the resolved dataset_root (env override
    # or base.yaml) is not ready, fall back to the bundled RAF-DB test sample. A ready
    # override always wins over demo_data.
    if not _root_ready(Path(p["dataset_root"]), p):
        demo = ROOT / "demo_data"
        if _root_ready(demo, p):
            p["dataset_root"] = str(demo)
    return p


@st.cache_data(show_spinner=False)
def dataset_ready() -> bool:
    try:
        p = _paths()
        return _root_ready(Path(p["dataset_root"]), p)
    except Exception:  # noqa: BLE001
        return False


def dataset_source() -> str | None:
    """'local' | 'bundled' (repo demo_data/) | None when no test set is available."""
    try:
        if not dataset_ready():
            return None
        root = Path(_paths()["dataset_root"]).resolve()
        demo = (ROOT / "demo_data").resolve()
        return "bundled" if root == demo else "local"
    except Exception:  # noqa: BLE001
        return None


@st.cache_resource(show_spinner=False)
def test_table() -> pd.DataFrame | None:
    """RAF-DB test split (3,068 rows) with absolute paths. None when the dataset is absent."""
    if not dataset_ready():
        return None
    p = _paths()
    root = Path(p["dataset_root"])
    df = pd.read_csv(root / p["test_csv"])
    df["y"] = df["label"].astype(int) - 1
    df["path"] = [str(root / p["image_root_subdir"] / "test" / str(int(l)) / str(im))
                  for im, l in zip(df["image"], df["label"])]
    df["key"] = "test/" + df["image"].astype(str)
    return df


@st.cache_resource(show_spinner=False)
def test_feats():
    p = _paths()
    fp = ROOT / p["features"]
    if not fp.exists():
        fp = ROOT / "demo_data" / "test_features.parquet"
    if not fp.exists():
        return None
    from src.data import load_features
    return load_features(fp)


def read_rgb(source) -> np.ndarray:
    """bytes | path | file-like -> HxWx3 uint8 RGB."""
    from PIL import Image
    if isinstance(source, (bytes, bytearray)):
        im = Image.open(io.BytesIO(source))
    elif isinstance(source, (str, Path)):
        im = Image.open(source)
    else:
        im = Image.open(source)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_test_image(idx: int) -> tuple[np.ndarray, int, str] | None:
    df = test_table()
    if df is None:
        return None
    row = df.iloc[int(idx)]
    path = Path(row["path"])
    if not path.exists():
        return None
    return read_rgb(path), int(row["y"]), str(row["image"])


# ----------------------------------------------------------------------- inference
def predict(bundle, rgb: np.ndarray, condition: str = "clean", device: str = "cpu") -> dict:
    ex = get_extractor() if bundle.uses_geo else None
    return bundle.predict_image(rgb, extractor=ex, condition=condition,
                                device=device_for(device))


def stored_eval(bundle) -> dict | None:
    """eval.json of the exact run this bundle was exported from (seed 42)."""
    if not bundle.source_run:
        return None
    p = ROOT / "runs" / bundle.source_run / "eval.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def run_batch(bundle, condition: str, n: int, device: str = "cpu",
              batch_size: int = 64, progress=None) -> dict:
    """Run a bundle over n clean/degraded test images (n = all when n <= 0)."""
    import torch
    from src.data import RafDataset, attach_features, make_loader
    from src.metrics import classification_metrics

    df = test_table()
    if df is None:
        raise RuntimeError("RAF-DB test set not found on this machine")
    feats = test_feats()
    if feats is None and bundle.uses_geo:
        raise RuntimeError("cache/rafdb_mediapipe.parquet missing (needed for geometry models)")

    dfn = df if (n <= 0 or n >= len(df)) else df.sample(n=int(n), random_state=0).reset_index(drop=True)
    fd = attach_features(dfn, feats)
    ds = RafDataset(dfn, fd, bundle.scaler, bundle.cfg, train=False, condition=condition)
    loader = make_loader(ds, batch_size)
    model = bundle.model.to(device_for(device)).eval()
    k = int(bundle.cfg["model"]["num_classes"])

    t0 = time.perf_counter()
    L, Y, WG = [], [], []
    with torch.no_grad():
        for i, b in enumerate(loader):
            x = {kk: v.to(device_for(device)) for kk, v in b.items()}
            out = model(x["img"], x["geo"], x["m"], x["c"])
            L.append(out["logits"].float().cpu().numpy())
            Y.append(b["y"].numpy())
            WG.append(out["w_geo"].cpu().numpy() if "w_geo" in out else np.full(len(b["y"]), np.nan))
            if progress is not None:
                progress((i + 1) / len(loader))
    logits, y = np.concatenate(L), np.concatenate(Y)
    w_geo = np.concatenate(WG)
    T = float(bundle.temperature)
    pre = classification_metrics(logits, y, k)
    ts = classification_metrics(logits, y, k, T)
    return {
        "acc": pre["acc"], "macro_f1": pre["macro_f1"],
        "ece_pre": pre["ece"], "ece_ts": ts["ece"],
        "nll_pre": pre["nll"], "nll_ts": ts["nll"],
        "brier_pre": pre["brier"], "brier_ts": ts["brier"],
        "confusion": np.asarray(pre["confusion"]),
        "per_class_recall": pre["per_class_recall"],
        "y": y, "pred": logits.argmax(1),
        "mean_w_geo": float(np.nanmean(w_geo)) if np.isfinite(w_geo).any() else None,
        "n": int(len(y)), "sec": time.perf_counter() - t0,
        "device": device,
    }
