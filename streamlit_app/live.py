"""Live camera / video helpers for the UG-DSF test server.

Shared by the app's 📷 Live tab and (later) ``scripts/live_demo.py``:

  * FrameSource   — a frame pump: a webcam index, a video file, or a list of images
                    (RAF-DB test images => live demo without a camera)
  * analyze()     — one frame -> crop (BlazeFace bbox from the MediaPipe extractor) ->
                    100x100 -> model -> prediction dict, with per-frame timing
  * annotate()    — draw the box, label and HUD on the frame for display
"""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

CROP_MARGIN = 0.30        # square crop = face box * (1 + margin)
TARGET_SIZE = 100         # RAF-DB aligned image size; bundle transform resizes 100->224


# ------------------------------------------------------------------------ cameras
def list_cameras() -> list[str]:
    """Names of the video capture devices, in the order OpenCV DirectShow indexes them.

    Uses pygrabber (tiny comtypes wrapper around the DirectShow moniker enumeration) when
    available so virtual cameras (Camo Studio, OBS, ...) show up under their real names;
    falls back to probing indices when COM enumeration is unavailable.
    """
    try:
        import comtypes
        try:
            comtypes.CoInitialize()
        except Exception:  # noqa: BLE001 - already initialised
            pass
        from pygrabber.dshow_graph import FilterGraph
        names = [str(n).strip() for n in FilterGraph().get_input_devices() if str(n).strip()]
        if names:
            return names
    except Exception:  # noqa: BLE001 - fall back to probing
        pass
    import cv2
    backend = getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY) if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
    found: list[str] = []
    for i in range(4):
        try:
            cap = cv2.VideoCapture(i, backend)
            if cap.isOpened():
                found.append(f"Camera {i}")
            cap.release()
        except Exception:  # noqa: BLE001
            break
    return found


# ------------------------------------------------------------------------ sources
class FrameSource:
    """Frame pump.  kind: 'cam' (webcam index) | 'video' (file) | 'images' (list)."""

    def __init__(self, kind: str, target: int | str | None = None,
                 images: Iterable[str | Path] | None = None, name: str | None = None):
        self.kind = kind
        self.target = target
        self.name = name
        self._cap = None
        self._images = [str(p) for p in (images or [])]
        self._i = 0
        self._started = False
        if kind == "cam":
            import sys
            import cv2
            idx = int(target or 0)
            cap = None
            # Windows: MediaFoundation (the default) opens but cannot grab frames on some
            # webcams (error -1072875772) and can take 20 s to open; DirectShow is reliable.
            if sys.platform.startswith("win"):
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = None
            if cap is None:
                cap = cv2.VideoCapture(idx)
            self._cap = cap
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif kind == "video":
            import cv2
            self._cap = cv2.VideoCapture(str(target))
        elif kind == "images":
            if not self._images:
                raise ValueError("FrameSource('images') needs at least one image path")
        else:
            raise ValueError(f"unknown source kind: {kind!r}")

    # -- status ---------------------------------------------------------------
    @property
    def is_open(self) -> bool:
        if self._cap is not None:
            try:
                return bool(self._cap.isOpened())
            except Exception:  # noqa: BLE001
                return False
        return bool(self._images)

    def describe(self) -> str:
        if self.kind == "cam":
            return self.name or f"camera {self.target}"
        if self.kind == "video":
            return f"video {Path(str(self.target)).name}"
        return f"{len(self._images)} images"

    # -- frames ---------------------------------------------------------------
    def read(self) -> np.ndarray | None:
        """Next RGB uint8 frame (H, W, 3) or None if the source gave nothing."""
        import cv2
        if self.kind in ("cam", "video"):
            if self._cap is None or not self._cap.isOpened():
                return None
            ok, frame = self._cap.read()
            if (not ok or frame is None) and self.kind == "video":
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)      # loop the clip
                ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # synthetic camera: cycle through the image list
        from PIL import Image
        p = self._images[self._i % len(self._images)]
        self._i += 1
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None


# ------------------------------------------------------------------------ analysis
def crop_face(rgb: np.ndarray, box: Sequence[float], margin: float = CROP_MARGIN,
              size: int = TARGET_SIZE) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Square crop around a face box -> (size x size RGB, clamped (x0, y0, x1, y1))."""
    import cv2
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * (1.0 + margin)
    half = side / 2.0
    xa, ya = int(max(0, cx - half)), int(max(0, cy - half))
    xb, yb = int(min(w, cx + half)), int(min(h, cy + half))
    xb, yb = max(xb, xa + 2), max(yb, ya + 2)
    patch = rgb[ya:yb, xa:xb]
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA), (xa, ya, xb, yb)


def prepare_frame(bundle, rgb: np.ndarray, extractor=None, crop: bool = True,
                  condition: str = "clean", min_face_score: float = 0.5):
    """CPU half of analyze(): face crop -> preprocessing -> MediaPipe geometry.

    Returns ``(prep | None, status, box)`` where prep is the dict from
    ``ModelBundle.prepare_image``. With crop=True a non-100x100 frame is cropped to the
    BlazeFace box (square, 30% margin), resized to 100x100 and fed through the same path as
    an aligned RAF-DB image. The crop step is skipped when no extractor is available
    (RGB-only models load no face detector).
    """
    if rgb is None:
        return None, "no-frame", None
    aligned = (rgb.shape[0] == TARGET_SIZE and rgb.shape[1] == TARGET_SIZE)
    box = None
    img = rgb
    if crop and not aligned and extractor is not None and hasattr(extractor, "detect_box"):
        det = extractor.detect_box(rgb, min_score=min_face_score)
        if det is None:
            return None, "no-face", None
        img, box = crop_face(rgb, det)
    prep = bundle.prepare_image(img, extractor=extractor, condition=condition)
    return prep, "ok", box


def analyze(bundle, rgb: np.ndarray, extractor=None, device="cpu", condition: str = "clean",
            crop: bool = True, min_face_score: float = 0.5) -> tuple[dict | None, str, tuple | None]:
    """One RGB frame -> (prediction dict | None, status, face box in frame coords).

    status: 'ok' | 'no-face' | 'no-frame'.  With crop=True a non-100x100 frame is
    cropped to the BlazeFace box (square, 30% margin), resized to 100x100 and then fed
    through exactly the same path as an aligned RAF-DB image.
    """
    t0 = time.perf_counter()
    prep, status, box = prepare_frame(bundle, rgb, extractor, crop=crop, condition=condition,
                                      min_face_score=min_face_score)
    if prep is None:
        return None, status, box
    out = bundle.infer_prepared(prep, device=device)
    out["ms"] = (time.perf_counter() - t0) * 1000.0
    return out, "ok", box


# ----------------------------------------------------------------------- rendering
def _fit(rgb: np.ndarray, min_side: int) -> tuple[np.ndarray, float]:
    """Upscale tiny frames (aligned 100x100 test images) so text is readable."""
    h, w = rgb.shape[:2]
    m = max(h, w)
    if m >= min_side:
        return rgb, 1.0
    import cv2
    s = float(min_side) / float(m)
    return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_NEAREST), s


def annotate(rgb: np.ndarray, out: dict | None = None, box: Sequence[float] | None = None,
             hud: str | None = None, min_side: int = 340,
             probs: np.ndarray | None = None, classes: Sequence[str] | None = None) -> np.ndarray:
    """Draw box + label + HUD (+ optional class-probability bars) on a copy of the frame.

    The probability bars are painted straight into the image (7 rows, bottom-right) so the
    live loop does not need a chart element per tick — that is what keeps the tick fast.
    Returns RGB uint8 for st.image.
    """
    import cv2
    disp, s = _fit(rgb, min_side)
    bgr = cv2.cvtColor(np.ascontiguousarray(disp), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    green = (110, 220, 140)
    panel_left = w

    if probs is not None and classes is not None and len(classes) == len(probs):
        n = len(classes)
        panel_w = int(min(250, max(150, w * 0.40)))
        row_h = int(max(11, min(19, (h * 0.55) / n)))
        x0 = w - panel_w - 6
        y0 = h - n * row_h - 10
        cv2.rectangle(bgr, (x0 - 6, y0 - 6), (w - 1, h - 1), (24, 24, 24), -1)
        top = int(np.argmax(probs))
        bar_max = panel_w - 82
        for i, name in enumerate(classes):
            y = y0 + i * row_h + row_h - 3
            cv2.putText(bgr, str(name)[:8], (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        (235, 235, 235), 1, cv2.LINE_AA)
            bw = int(bar_max * float(probs[i]))
            col = (120, 230, 150) if i == top else (175, 175, 175)
            cv2.rectangle(bgr, (x0 + 78, y - row_h + 4), (x0 + 78 + max(1, bw), y), col, -1)
        panel_left = x0 - 8

    if box is not None:
        x0b, y0b, x1b, y1b = (int(box[0] * s), int(box[1] * s), int(box[2] * s), int(box[3] * s))
        cv2.rectangle(bgr, (x0b, y0b), (x1b, y1b), green, 2)
    if out is not None:
        text = f"{out['label']} {out['confidence'] * 100:.0f}%"
        if out.get("uses_geo") and "w_geo" in out:
            text += f"  w_geo {out['w_geo']:.2f}"
        font, fscale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
        (tw, th), _ = cv2.getTextSize(text, font, fscale, thick)
        ty = 8 + th
        if box is not None:
            ty = int(box[1] * s) - 8
            if ty - th < 4:
                ty = int(box[3] * s) + th + 10
        ty = int(min(max(ty, th + 6), h - 6))
        tx = int(min(max(4, (box[0] * s if box is not None else 4)), max(4, w - tw - 8)))
        cv2.rectangle(bgr, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 6), (30, 30, 30), -1)
        cv2.putText(bgr, text, (tx, ty), font, fscale, green, thick, cv2.LINE_AA)
    if hud:
        font, fscale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        (tw, th), _ = cv2.getTextSize(hud, font, fscale, thick)
        right = min(w, tw + 10, max(40, panel_left)) if probs is not None else min(w, tw + 10)
        cv2.rectangle(bgr, (0, h - th - 12), (right, h), (25, 25, 25), -1)
        cv2.putText(bgr, hud, (5, h - 6), font, fscale, (235, 235, 235), thick, cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
