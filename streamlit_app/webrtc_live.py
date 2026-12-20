"""Browser-camera live mode (streamlit-webrtc) for the Streamlit test server.

Used by the 📷 Live tab on deployments with no server camera and no RAF-DB images
(Streamlit Community Cloud / Hugging Face Spaces Docker): the viewer's own browser
webcam feeds frames into the same ``live.analyze`` / ``live.annotate`` pipeline as the
local MJPEG worker.

Heavy / optional dependencies (``streamlit_webrtc``, ``av``) are imported lazily inside
functions so this module imports cleanly when the package is not installed.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from streamlit_app import live

EMA_OLD = 0.65   # same smoothing as the local MJPEG worker (streamlit_app/mjpeg.py)
EMA_NEW = 0.35
FPS_WINDOW = 30


def available() -> bool:
    """True when both streamlit-webrtc and PyAV (its frame library) can be imported."""
    try:
        import av  # noqa: F401
        import streamlit_webrtc  # noqa: F401
    except Exception:  # noqa: BLE001 - optional dependency
        return False
    return True


def video_processor_factory(bundle, extractor, device, dev_label, condition: str = "clean",
                            crop: bool = True, smooth: bool = True):
    """Return a ``streamlit_webrtc.VideoProcessorBase`` subclass for webrtc_streamer.

    ``recv`` converts the browser frame to RGB uint8, runs the model pipeline, applies EMA
    probability smoothing, draws the HUD / label / bars and returns an ``av.VideoFrame``.
    Any error returns the unmodified frame so the WebRTC thread never crashes.
    """
    import av
    from streamlit_webrtc import VideoProcessorBase

    class _FaceVideoProcessor(VideoProcessorBase):
        def __init__(self) -> None:  # noqa: D107
            self._ema: np.ndarray | None = None
            self._ts: deque[float] = deque(maxlen=FPS_WINDOW)

        def recv(self, frame):
            try:
                rgb = np.asarray(frame.to_ndarray(format="rgb24"), dtype=np.uint8)
                now = time.time()
                self._ts.append(now)
                fps = ((len(self._ts) - 1) / (self._ts[-1] - self._ts[0])
                       if len(self._ts) > 1 and self._ts[-1] > self._ts[0] else 0.0)
                out, status, box = live.analyze(bundle, rgb, extractor, device,
                                                condition=condition, crop=crop)
                if out is not None:
                    ms = float(out.get("ms", 0.0))
                    probs = np.asarray(out["probs"], dtype=np.float64)
                    if smooth:
                        if self._ema is not None and self._ema.shape == probs.shape:
                            probs = EMA_OLD * self._ema + EMA_NEW * probs
                        self._ema = probs
                    else:
                        self._ema = None
                    pred = int(np.argmax(probs))
                    disp = dict(out)
                    disp.update(label=bundle.class_names[pred],
                                confidence=float(probs[pred]), probs=probs)
                    hud = f"fps {fps:.1f} | {ms:.0f} ms | {dev_label}"
                    annotated = live.annotate(rgb, disp, box, hud=hud, probs=probs,
                                              classes=bundle.class_names)
                else:
                    hud = f"{status} | fps {fps:.1f} | {dev_label}"
                    annotated = live.annotate(rgb, hud=hud)
                return av.VideoFrame.from_ndarray(annotated, format="rgb24")
            except Exception:  # noqa: BLE001 - never crash the WebRTC thread
                return frame

    return _FaceVideoProcessor


def streamer_kwargs(bundle, extractor, device, dev_label, condition: str = "clean",
                    crop: bool = True, smooth: bool = True) -> dict:
    """Keyword arguments for ``streamlit_webrtc.webrtc_streamer`` (no import here)."""
    return {
        "video_processor_factory": video_processor_factory(
            bundle, extractor, device, dev_label, condition=condition, crop=crop,
            smooth=smooth),
        "media_stream_constraints": {"video": True, "audio": False},
        "async_processing": True,
    }
