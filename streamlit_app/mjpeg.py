"""MJPEG stream + stats endpoint for the Live tab.

The Streamlit fragment loop repaints at ~3 fps because every tick re-runs the script and
ships widgets over the websocket. Here a plain worker thread owns the camera, the face
crop, MediaPipe and the model, and a tiny HTTP server hands the browser a standard
multipart/x-mixed-replace stream — so the page can run at the pipeline rate (~25 fps on
the RX 6700S via DirectML) while Streamlit only renders one <img> element.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from streamlit_app import live

JPEG_QUALITY = 82


class LiveWorker:
    """One frame pump: source -> analyze -> annotate -> JPEG (latest frame kept in memory)."""

    def __init__(self, bundle, src, extractor=None, device="cpu", dev_label="", condition="clean",
                 crop=True, smooth=True, fps_limit=30.0):
        self.bundle = bundle
        self.src = src
        self.extractor = extractor
        self.device = device
        self.dev_label = dev_label
        self.condition = condition
        self.crop = bool(crop)
        self.smooth = bool(smooth)
        self.fps_limit = float(fps_limit)

        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._ema: np.ndarray | None = None
        self._ts: deque[float] = deque(maxlen=40)

        self.frame_jpg: bytes | None = None
        self.frame_id = 0
        self.last_client = time.time()
        self.stats: dict = {
            "status": "starting", "hint": "", "label": "…", "confidence": 0.0, "fps": 0.0,
            "ms": 0.0, "w_geo": 0.0, "m": 0.0, "c": 0.0, "s_rgb": 0.0, "s_geo": 0.0,
            "device": dev_label, "source": getattr(src, "describe", lambda: "")(),
            "condition": condition,
        }

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> "LiveWorker":
        self._thread = threading.Thread(target=self._loop, name="josjis-live", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        try:
            self.src.release()
        except Exception:  # noqa: BLE001
            pass

    @property
    def running(self) -> bool:
        return not self._stop.is_set() and self._thread is not None and self._thread.is_alive()

    # -- loop -----------------------------------------------------------------
    def _publish(self, jpg: bytes, stats: dict) -> None:
        with self._cond:
            self.frame_jpg = jpg
            self.frame_id += 1
            self.stats = stats
            self._cond.notify_all()

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                if time.time() - self.last_client > 90.0:  # nobody watching any more
                    break
                t0 = time.perf_counter()
                frame = self.src.read()
                if frame is None:
                    time.sleep(0.02)
                    continue
                now = time.time()
                self._ts.append(now)
                fps = ((len(self._ts) - 1) / (self._ts[-1] - self._ts[0])
                       if len(self._ts) > 1 and self._ts[-1] > self._ts[0] else 0.0)
                dev_txt = ("CPU fallback (GPU reset)" if getattr(self.bundle, "device_note", None)
                           else self.dev_label)
                try:
                    out, status, box = live.analyze(self.bundle, frame, self.extractor, self.device,
                                                    condition=self.condition, crop=self.crop)
                except Exception as e:  # noqa: BLE001 - never kill the stream on a GPU/driver error
                    msg = f"{type(e).__name__}: {e}"
                    ann = live.annotate(frame, hud=f"error | fps {fps:.1f} | {dev_txt}")
                    stats = {"status": "error", "hint": msg, "label": "—", "confidence": 0.0,
                             "fps": fps, "ms": 0.0, "w_geo": 0.0, "m": 0.0, "c": 0.0,
                             "s_rgb": 0.0, "s_geo": 0.0, "device": dev_txt}
                    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(ann, cv2.COLOR_RGB2BGR),
                                           [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                    if ok:
                        self._publish(jpg.tobytes(), stats)
                    time.sleep(0.25)
                    continue
                ms = (time.perf_counter() - t0) * 1000.0

                if out is None:
                    hint = ""
                    if status == "no-face":
                        hint = "No face found in the frame (BlazeFace) — move closer / add light."
                        fr = np.asarray(frame, dtype="float32")
                        if float(fr.mean()) < 2.0 and float(fr.std()) < 1.5:
                            hint = ("Camera is returning BLACK frames — press Fn+F10 (ASUS camera "
                                    "kill switch), open a privacy shutter, or close the app holding it.")
                    hud = f"{status} | fps {fps:.1f} | {ms:.0f} ms | {dev_txt}"
                    ann = live.annotate(frame, hud=hud)
                    stats = {"status": status, "hint": hint, "label": "—", "confidence": 0.0,
                             "fps": fps, "ms": ms, "w_geo": 0.0, "m": 0.0, "c": 0.0,
                             "s_rgb": 0.0, "s_geo": 0.0, "device": dev_txt}
                else:
                    probs = np.asarray(out["probs"], dtype="float64")
                    if self.smooth:
                        if self._ema is not None and self._ema.shape == probs.shape:
                            probs = 0.65 * self._ema + 0.35 * probs
                        self._ema = probs
                    else:
                        self._ema = None
                    pred = int(np.argmax(probs))
                    label = self.bundle.class_names[pred]
                    conf = float(probs[pred])
                    disp = dict(out)
                    disp.update(label=label, confidence=conf, probs=probs)
                    hud = f"fps {fps:.1f} | {ms:.0f} ms | {dev_txt}"
                    ann = live.annotate(frame, disp, box, hud=hud, probs=probs,
                                        classes=self.bundle.class_names)
                    stats = {"status": "ok", "hint": "", "label": label, "confidence": conf,
                             "fps": fps, "ms": ms, "w_geo": float(out.get("w_geo", 0.0)),
                             "m": float(out.get("m", 0.0)), "c": float(out.get("c", 0.0)),
                             "s_rgb": float(out.get("s_rgb", 0.0)),
                             "s_geo": float(out.get("s_geo", 0.0)), "device": dev_txt}

                ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(ann, cv2.COLOR_RGB2BGR),
                                       [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if ok:
                    self._publish(jpg.tobytes(), stats)

                dt = time.perf_counter() - t0
                lim = 1.0 / max(1.0, self.fps_limit)
                if dt < lim and not self._stop.is_set():
                    time.sleep(lim - dt)
        except Exception as e:  # noqa: BLE001 - surface the error instead of dying quietly
            with self._cond:
                self.stats = dict(self.stats, status="error", hint=f"{type(e).__name__}: {e}")
                self._cond.notify_all()
            self._stop.set()


class _Handler(BaseHTTPRequestHandler):
    worker: LiveWorker = None  # type: ignore[assignment]

    def log_message(self, format: str, *args) -> None:  # keep the console quiet
        pass

    def _no_cache(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")

    def do_GET(self) -> None:  # noqa: N802
        w = self.worker
        w.last_client = time.time()
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self._no_cache()
            self.end_headers()
            last = -1
            try:
                while not w._stop.is_set():
                    with w._cond:
                        w._cond.wait(timeout=1.0)
                        if w.frame_id == last or w.frame_jpg is None:
                            continue
                        last = w.frame_id
                        jpg = w.frame_jpg
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    self.wfile.flush()
                    w.last_client = time.time()
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                pass
        elif self.path.startswith("/stats"):
            body = json.dumps(w.stats).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._no_cache()
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/stop"):
            w.stop()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self._no_cache()
            self.end_headers()
            self.wfile.write(b"ok")
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()


class LiveServer:
    """HTTP server (127.0.0.1, free port) that serves /stream, /stats and /stop."""

    def __init__(self, worker: LiveWorker, host: str = "127.0.0.1", port: int = 0):
        handler = type("LiveHandler", (_Handler,), {"worker": worker})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.host, self.port = self.httpd.server_address[0], int(self.httpd.server_address[1])
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="josjis-mjpeg",
                                        daemon=True)

    def start(self) -> "LiveServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        try:
            self.httpd.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.httpd.server_close()
        except Exception:  # noqa: BLE001
            pass


def launch(bundle, src, extractor=None, device="cpu", dev_label="", condition="clean",
           crop=True, smooth=True, fps_limit=30.0) -> tuple[LiveWorker, LiveServer]:
    """Start the frame pump and its HTTP server; returns (worker, server)."""
    worker = LiveWorker(bundle, src, extractor, device, dev_label, condition=condition,
                        crop=crop, smooth=smooth, fps_limit=fps_limit).start()
    server = LiveServer(worker).start()
    return worker, server
