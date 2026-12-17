# Phase 4 — Live camera tab + hardware-aware runtime (build log)

_2026-12-17 (WIB) — app-first pass done; benchmark + standalone demo still to come_

| step | what | status |
|---|---|---|
| 4.1 | `src/runtime.py` — device ladder CUDA → ROCm → DirectML (discrete > integrated) → MPS → CPU; `DeviceProfile`, `resolve()`, `torch_device_for()` | done |
| 4.1b | `MediaPipeExtractor.detect_box()` — BlazeFace bbox mapped back through the 20% pad + 256 upscale | done |
| 4.2 | `streamlit_app/live.py` — FrameSource (webcam / video / image list), `analyze()`, `annotate()` with in-frame probability bars + HUD | done |
| 4.3 | `app.py` — 📷 Live tab (source radio, condition simulator, auto-crop, EMA smoothing, Save-frame) + sidebar Compute selector (auto + every detected adapter) | done |
| 4.4 | `scripts/live_demo.py` standalone OpenCV window + `--record` | pending |
| 4.5 | `scripts/bench_backends.py` → `reports/device_benchmark.md` | pending |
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
