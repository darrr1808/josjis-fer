# Phase 4 — Live camera tab + hardware-aware runtime (build log)

_2026-12-17 (WIB) — app-first pass done; benchmark + standalone demo still to come_

| step | what | status |
|---|---|---|
| 4.1 | `src/runtime.py` — device ladder CUDA → ROCm → DirectML (discrete > integrated) → MPS → CPU; `DeviceProfile`, `resolve()`, `torch_device_for()` | done |
| 4.1b | `MediaPipeExtractor.detect_box()` — BlazeFace bbox mapped back through the 20% pad + 256 upscale | done |
| 4.2 | `streamlit_app/live.py` — FrameSource (webcam / video / image list), `analyze()`, `annotate()` with in-frame probability bars + HUD | done |
| 4.3 | `app.py` — 📷 Live tab (source radio, condition simulator, auto-crop, EMA smoothing, Save-frame) + sidebar Compute selector (auto + every detected adapter) | done |
| 4.4 | `scripts/live_demo.py` standalone OpenCV window + `--record` (cam / video / images; headless timing mode) | done |
| 4.5 | `scripts/bench_backends.py` → `reports/device_benchmark.md` (+ .json) — 3 devices × E1/E5 | done |
| 4.6 | verification + docs + push | this commit |

## Measured on this machine (RX 6700S via DirectML, fp32)

| path | ms / frame | fps |
|---|---:|---:|
| aligned 100x100 → MediaPipe + E5 (no crop) | 32.4 | 30.9 |
| webcam-like 640x480 → BlazeFace crop → MediaPipe + E5 | 40.5 | 24.7 |
| same, CPU (8 threads) | 77.2 | 13.0 |

The Streamlit Live tab repaints a few times per second (fragment `run_every=0.15`, JPEG
bytes straight to the browser) — that is UI overhead, not the model. The standalone
`live_demo.py` will run at the pipeline rate.

## Verification

- `src/runtime.py`: local venv → `dml:0 AMD Radeon RX 6700S · DirectML` (auto), `dml:1` iGPU, `cpu 8 threads`;
  ROCm venv (`C:\ai\venv-rocm-fp16`, torch 2.13+rocm) → `rocm:0 AMD Radeon RX 6700S · ROCm (HIP)` (auto);
  mocked CUDA/ROCm → `cuda:0` / `rocm:0` with the right labels.
- `detect_box`: 260 px face pasted in a 640x480 frame → box (194,136,441,383) at score 0.9 (expected ~(190,110,450,370));
  100 px face → below the 0.5 threshold (small faces miss, as expected for BlazeFace short-range).
- `scripts/smoke_test.py` → `=== 0 failure(s) ===`; AppTest: 6 tabs, 0 exceptions, Live tick renders a frame.
- Browser: Live tab + Test images (RAF-DB) → annotated frame with label, bars, HUD, live stats line.
- Webcam 0 on this laptop delivers **black frames at 1 fps** (mean pixel 0.001, DSHOW; MSMF cannot grab at all)
  → the tab correctly shows "No face found in the frame (BlazeFace)". Check the privacy shutter / camera switch
  before a live demo; the Test-images source is the fallback for recording.


## Update (2026-12-17, second pass): MJPEG worker + camera picker

- **Why the first live tab was laggy (2.8 fps, CPU pegged, GPU idle):** the Streamlit fragment
  re-ran the snippet every 0.15 s and shipped image + markdown + caption + download button over the
  websocket: ~350 ms per tick. Measured pipeline cost: `detect_box` 4.1 ms, `extract_geo` 13.5 ms,
  DML forward 11.1 ms (of which 1.5 ms was `model.to(device)` repeated every call — now cached),
  annotate 0.8 ms, JPEG 0.9 ms -> ~32 ms/frame (30 fps ceiling). The GPU only does ~11 ms of work
  per frame, hence low GPU utilisation while Python/Streamlit/MediaPipe burn CPU.
- **Fix (`streamlit_app/mjpeg.py`):** a worker thread owns camera -> crop -> MediaPipe -> model ->
  annotate -> JPEG; a `ThreadingHTTPServer` on 127.0.0.1:<free port> serves
  `/stream` (multipart/x-mixed-replace MJPEG), `/stats` (JSON) and `/stop`; the Live tab embeds one
  `components.html` iframe (`<img src=/stream>` + a JS 250 ms `/stats` poll). Measured in Chrome:
  **28.8-28.9 fps, 31 ms/frame** on the RX 6700S via DirectML (matches the pipeline ceiling).
- **Camera picker:** `streamlit_app/live.py::list_cameras()` enumerates Windows capture devices by
  name via `pygrabber` (DirectShow order == OpenCV DSHOW index) and the Live tab lists them in a
  selectbox with a ↻ rescan button (`core.camera_list()` TTL cache). On this laptop:
  `USB2.0 HD UVC WebCam`, `Dear's S25 Ultra (Windows Virtual Camera)`, `Test images (RAF-DB)`.
  Camo Studio's virtual camera appears after it is started + ↻.
- Verified: AppTest start/stop 0 exceptions; worker HTTP `/stream` & `/stats`; Chrome renders the
  stream natively and inside a `components.html` iframe (340x340 frame + HUD + class bars).


## Third pass — standalone demo + device benchmark (2026-12-17)

- `scripts/live_demo.py`: OpenCV window, keys q / s (snapshot) / r (record toggle), `--source auto|cam:N|cam:<name>|video:<path>|images`, `--record x.mp4`, `--max-frames N --headless` for timing,
  `--list-cameras`, `--list-models`. Headless check: E5+images 30 frames = 19.0 fps mean (p50 37.4 ms per frame incl. first-frame warmup), E1 RGB-only = 33.8 fps; record -> 30-frame mp4 (430 KB) -> `--source video:` reads back fine.
- `scripts/bench_backends.py --n 40 --n-crop 20` -> `reports/device_benchmark.md` + `.json`:
  E5 on RX 6700S: forward 14.3 ms, predict 36.9 ms, live loop 42.5 ms (27 img/s); CPU: 36.7 / 60.1 / 66.5 (17 img/s);
  E1 on RX 6700S: 5.5 / 7.4 ms (134 img/s); MediaPipe geometry alone 21.3 ms CPU.
  iGPU (`dml:1`) is almost as fast as the dGPU for this tiny CNN (DirectML dispatch-bound) — the ladder still prefers the discrete GPU.


## Fourth pass — public demo (tunnels) + pipelined live worker (2026-12-20)

- `src/inference.py`: `predict_image` split into `prepare_image` (CPU: condition → transform → MediaPipe)
  and `infer_prepared` (GPU forward + softmax dict); `predict_image` = both. `streamlit_app/live.py`
  gained `prepare_frame()` and `analyze()` now composes the two.
- `streamlit_app/mjpeg.py`: `LiveWorker` is now two threads — capture+preprocess || infer+annotate —
  meeting at a one-slot mailbox (drop-oldest). Measured on the Radeon iGPU via DirectML: **32-34 fps**
  (was 25 fps single-thread on the dGPU), 46-55 ms end-to-end latency; CPU-only ~18 fps.
  `launch(port=..., idle_timeout=...)`; `idle_timeout=0` in tunnel mode.
- `app.py`: one shared live worker per process (`st.cache_resource` hub, replaces session_state),
  env vars `LIVE_PORT`, `LIVE_STREAM_BASE`, `LIVE_FPS`, `LIVE_DEFAULT_SOURCE`; `_live_html` and the
  raw link use the env base instead of hardcoded 127.0.0.1.
- `src/runtime.py`: auto ladder is CUDA/ROCm → discrete DirectML → **integrated DirectML** → MPS → CPU.
- `scripts/share_app.py`: one-command public demo (2 cloudflared quick tunnels + Streamlit env).
- Verified 2026-12-20: public app URL 200 through Cloudflare; Live tab streamed via the public stream
  tunnel, iframe 340x340 painting, stats `Neutral · 43.3% | fps 31.3 · 56 ms`, 2.36 MB pulled over the
  tunnel in 4 s (~4.7 Mbps, uplink measured 34 Mbps).
- NOTE (hardware): during testing the RX 6700S went `CM_PROB_PHANTOM` in PnP (DirectML device-reset
  cascade) — auto now falls back to the Radeon(TM) Graphics iGPU via DirectML and still hits ~32 fps;
  a reboot (or Armoury Crate GPU-mode toggle) restores the dGPU. `smoke_test.py` dml_device check
  expects "6700S" in the adapter name and fails while the dGPU is phantom.
