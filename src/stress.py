"""Synthetic stress conditions applied to raw uint8 RGB test images (before CNN transforms).

The same function is used by scripts/extract_mediapipe.py --stress so the geometry stream
sees the degraded pixels too (re-extracted MediaPipe features), never clean features.
RAF-DB 'aligned' crops are 100x100 with eyes/mouth at near-fixed positions, so occlusion
boxes use a fixed aligned-face template; each box covers 20% of the image area.
"""
from __future__ import annotations

import numpy as np

CONDITIONS = ["clean", "gamma2.5", "gamma3.5", "gamma0.4", "occl_eyes", "occl_mouth"]


def _gamma(img: np.ndarray, g: float) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    return np.clip(255.0 * np.power(x, g), 0, 255).astype(np.uint8)


def _box(img: np.ndarray, cy: float, bw: float, bh: float) -> np.ndarray:
    out = img.copy()
    h, w = img.shape[:2]
    y0, y1 = int(round((cy - bh / 2) * h)), int(round((cy + bh / 2) * h))
    x0, x1 = int(round((0.5 - bw / 2) * w)), int(round((0.5 + bw / 2) * w))
    out[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 0
    return out


def apply_condition(img: np.ndarray, cond: str) -> np.ndarray:
    if cond == "clean":
        return img
    if cond.startswith("gamma"):
        return _gamma(img, float(cond[5:]))
    if cond == "occl_eyes":   # 0.80 x 0.25 = 20% area, centred on the eye band
        return _box(img, cy=0.42, bw=0.80, bh=0.25)
    if cond == "occl_mouth":  # 0.50 x 0.40 = 20% area, centred on the mouth
        return _box(img, cy=0.78, bw=0.50, bh=0.40)
    raise ValueError(f"unknown stress condition {cond!r}")
