# UG-DSF — Uncertainty-Gated Dual-Stream Fusion for Facial Expression Recognition (RAF-DB)

7-class facial expression recognition on RAF-DB with two streams: a multi-scale modified
ResNet-18 on the RGB image and a small MLP on 66 MediaPipe geometric features
(52 blendshape scores + 14 landmark ratios). A per-sample uncertainty gate decides how much
to trust each stream, and an auxiliary loss supervises both streams during training.

This repo contains the full training/eval code, **7 self-contained seed-42 model bundles
(fp16, 167 MB)**, the model list with 3-seed metrics, and a **Streamlit test server** to try
the checkpoints on single images, stress conditions, and the 3,068-image test split.

![Streamlit test server — Predict tab](docs/screenshot_app.png)

## Results (3-seed mean ± std, clean RAF-DB test, 3,068 images)

| ID | Model | Params (M) | Acc (%) | Macro-F1 (%) | ECE pre (%) | ECE after TS (%) |
|---|---|---:|---:|---:|---:|---:|
| E1 | ResNet-18 baseline | 11.18 | 86.00 ± 0.24 | 78.67 ± 0.08 | 1.72 ± 0.15 | 1.82 ± 0.30 |
| E1_darkaug | ResNet-18 + dark augmentation | 11.18 | 85.97 ± 0.77 | 79.19 ± 1.32 | 1.86 ± 0.46 | 2.07 ± 0.32 |
| E3 | Modified ResNet-18 (MSDF + coordinate attention) | 12.31 | 84.98 ± 0.15 | 77.46 ± 0.49 | 4.94 ± 0.42 | 4.09 ± 0.08 |
| E4_balanced | Aux-supervised concatenation | 12.40 | 85.13 ± 0.48 | 77.15 ± 1.26 | 5.14 ± 0.40 | 4.76 ± 0.67 |
| **E5** | **UG-DSF (proposed)** | 12.59 | **85.51 ± 0.32** | **78.41 ± 0.76** | 5.05 ± 0.30 | 4.76 ± 0.68 |
| E6_UG-DSF_noise20 | UG-DSF, 20% label noise | 12.59 | 82.44 ± 0.48 | 73.57 ± 1.03 | 19.12 ± 2.09 | 2.67 ± 0.74 |
| E6_ResNet18_noise20 | ResNet-18, 20% label noise | 11.18 | 76.21 ± 2.05 | 67.17 ± 1.83 | 17.60 ± 0.81 | 2.51 ± 0.68 |
| E1b | MobileNetV3-Large (1 seed) | 2.98 | 81.98 | 74.10 | 1.88 | 1.63 |
| E2 | GeoMLP only (MediaPipe features) | 0.09 | 66.35 ± 0.24 | 56.47 ± 0.41 | 2.47 ± 0.20 | 2.42 ± 0.31 |
| E4 | Naive concatenation (collapsed, diagnostic) | 12.39 | 65.90 ± 0.80 | 55.49 ± 1.37 | 3.82 ± 0.43 | 2.61 ± 0.28 |

Stress Macro-F1 under severe low light (gamma 3.5) is 72.15 ± 1.60 for UG-DSF against
69.77 ± 1.30 for the ResNet-18 baseline. Full clean + 6-condition stress tables, per-model
provenance and the list of extra seeds live in [`MODEL_LIST.md`](MODEL_LIST.md) and
[`models.json`](models.json); result tables are in [`reports/`](reports/).

## Test server

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/Scripts/python.exe --prerelease=allow -r requirements.txt
uv pip install --python .venv/Scripts/python.exe -r requirements-app.txt

.venv/Scripts/python.exe -m streamlit run app.py            # http://localhost:8501
# LAN:  .venv/Scripts/python.exe -m streamlit run app.py --server.address 0.0.0.0 --server.port 8505
```

| tab | what it does |
|---|---|
| Predict | upload an image or draw a random RAF-DB test face, pick a condition (clean, γ 0.4/2.5/3.5, eyes/mouth occluded); shows label, confidence, probability bars, gate weight `w_geo`, detector confidence, stream scores `s_rgb`/`s_geo`, raw logits and the 66-D geometry vector |
| Live | camera by device name (built-in webcam, phone / Camo Studio virtual cameras — ↻ to rescan) or RAF-DB test images cycling. A worker thread runs BlazeFace crop → MediaPipe geometry → model → annotated frame (label, `w_geo`, class bars, fps/ms HUD) and serves it as MJPEG (~29 fps on the RX 6700S); condition simulator, EMA smoothing, Start/Stop |
| Stress sweep | the same face through all 6 conditions — thumbnails and a table |
| Batch benchmark | a checkpoint over 100 / 500 / all 3,068 test images; Acc, Macro-F1, ECE pre/post temperature scaling, NLL, Brier next to the stored eval, plus a confusion matrix |
| Side-by-side | one image through all 7 in-repo checkpoints (sequential, cache cleared between models) with a consensus row |
| Models | the model registry table from `models.json` |

The dataset-backed tabs need RAF-DB at `paths.dataset_root` in
[`configs/base.yaml`](configs/base.yaml); the app says so instead of crashing when it is missing.
**The RAF-DB dataset is not redistributed here.**

## Compute device selection

The sidebar **Compute** box (and `src/runtime.py`) picks a device automatically:

| ladder | detected by | label |
|---|---|---|
| 1 | `torch.cuda` + `torch.version.hip` | **ROCm (HIP) → AMD Radeon …** |
| 2 | `torch.cuda` + `torch.version.cuda` | **CUDA → NVIDIA RTX …** |
| 3 | `torch_directml` adapters (discrete first, then integrated) | **DirectML → RX 6700S / RTX / Arc / iGPU …** |
| 4 | `torch.backends.mps` | Apple GPU |
| 5 | fallback | **CPU (8 threads)** |

Auto order is **CUDA / ROCm → discrete DirectML → integrated DirectML → MPS → CPU**: an iGPU is
never picked while a discrete GPU is present, but it beats the CPU when the dGPU is gone (laptop
in Eco mode) — DirectML on the Radeon iGPU measured ~38 ms/img vs ~60 ms on the CPU for E5.
Every device can be forced from the dropdown. `python -m src.runtime` prints the table:

```
dml:0 | AMD Radeon RX 6700S · DirectML | discrete
dml:1 | AMD Radeon(TM) Graphics · DirectML | integrated
cpu   | CPU (8 threads) | cpu
auto  -> dml:0   AMD Radeon RX 6700S · DirectML
```

## Live camera without Streamlit

`scripts/live_demo.py` runs the same pipeline in a native OpenCV window (faster than the web UI
and it can record):

```bash
.venv/Scripts/python.exe scripts/live_demo.py                       # first camera, else test images
.venv/Scripts/python.exe scripts/live_demo.py --list-cameras
.venv/Scripts/python.exe scripts/live_demo.py --source "cam:Camo"   # device-name match
.venv/Scripts/python.exe scripts/live_demo.py --source cam:1 --record demo.mp4
.venv/Scripts/python.exe scripts/live_demo.py --source video:clip.mp4
.venv/Scripts/python.exe scripts/live_demo.py --source images --max-frames 200 --headless   # timing
```

Keys in the window: `q`/`Esc` quit · `s` snapshot to `runtime/` · `r` toggle recording.

### Measured speed (`reports/device_benchmark.md`, 40 RAF-DB test images, batch 1)

| device | E1 forward / predict ms | E5 forward / predict ms | E5 live loop (crop) | E5 img/s |
|---|---:|---:|---:|---:|
| AMD Radeon RX 6700S · DirectML | 5.5 / 7.4 | 14.3 / 36.9 | 42.5 ms | 27 |
| AMD Radeon(TM) Graphics · DirectML (iGPU) | 7.1 / 8.9 | 15.6 / 38.0 | 43.6 ms | 26 |
| CPU (8 threads) | 27.1 / 28.7 | 36.7 / 60.1 | 66.5 ms | 17 |

MediaPipe geometry alone costs ~21 ms of CPU per frame, which is why the gated models are
CPU-bound while the GPU sits near idle (the CNN is only ~5–14 ms of work per image).
`scripts/bench_backends.py` regenerates the table on any machine (it probes CUDA / ROCm /
DirectML / MPS / CPU automatically).

## Share it publicly (live demo link)

> **Cloud deploys (Linux, CPU-only):** Streamlit Community Cloud and Hugging Face Spaces
> instructions, the `Dockerfile` and cloud env vars live in [`DEPLOY.md`](DEPLOY.md).

`scripts/share_app.py` opens two Cloudflare quick tunnels — one for the app, one for the MJPEG
stream — and starts Streamlit with the right environment:

```bash
.venv/Scripts/python.exe scripts/share_app.py                     # prints PUBLIC APP + PUBLIC STREAM URLs
.venv/Scripts/python.exe scripts/share_app.py --fps 20            # lower fps for a slow uplink
.venv/Scripts/python.exe scripts/share_app.py --no-stream         # app only (live video stays local)
```

Manual equivalent (the env vars are all optional; local defaults stay `http://127.0.0.1:<port>`):

```bash
cloudflared tunnel --url http://localhost:8505    # -> https://<app>.trycloudflare.com
cloudflared tunnel --url http://localhost:8765    # -> https://<stream>.trycloudflare.com
LIVE_PORT=8765 LIVE_STREAM_BASE=https://<stream>.trycloudflare.com \
LIVE_DEFAULT_SOURCE="Test images (RAF-DB)" \
.venv/Scripts/python.exe -m streamlit run app.py --server.port 8505
```

| env var | meaning |
|---|---|
| `LIVE_PORT` | fixed MJPEG worker port (so the second tunnel can point at it) |
| `LIVE_STREAM_BASE` | public base URL the browser should use for `/stream` and `/stats` |
| `LIVE_FPS` | live frame-rate cap (default 30) |
| `LIVE_DEFAULT_SOURCE` | source preselected in the Live tab, e.g. `Test images (RAF-DB)` |

Quick-tunnel URLs change on every run; a permanent name needs a free Cloudflare account
(`cloudflared login` → named tunnel). The tunnels only reach the app while this script runs.

The live worker is two-stage: a CPU thread (camera → BlazeFace crop → MediaPipe → tensor) and a
GPU thread (model → softmax → annotate → JPEG) overlap through a one-slot mailbox, so the 30 fps
cap is reachable again (~31-32 fps measured on DirectML; single-thread was ~25 fps).

## Using a bundle from Python

```python
from src.inference import ModelBundle

b = ModelBundle.from_file("weights/E5_s42.pt")   # SHA-256 checked, fp16 -> fp32 on load
out = b.predict("face.jpg")                      # pass attention=False on CPU-only torch
print(out["label"], out["confidence"], out["probs"].round(3))
```

Bundles are self-contained: weights, model config, geometry scaler, class names and the fitted
temperature. Extra seeds and checkpoints (s43/s44, E1b, E2, E4) are distributed as GitHub
Release assets and fetched on demand by `src.inference.ensure_weights(model_id, seed)` with
SHA-256 verification against `weights/SHA256SUMS`.

## Repo layout

| path | what |
|---|---|
| `app.py`, `streamlit_app/` | test server (UI + cached bundle / MediaPipe layer) |
| `weights/` | 7 seed-42 fp16 bundles + `SHA256SUMS` |
| `models.json`, `MODEL_LIST.md` | model registry (3-seed metrics, provenance, release assets) |
| `src/` | models, data pipeline, MediaPipe features, losses, metrics, trainer, stress tests, inference, quantisation |
| `train.py`, `eval.py`, `control.py` | training, evaluation (clean + 5 stress conditions + calibration), live run control |
| `configs/` | YAML experiment configs (`base.yaml` holds the fixed 90/10 split) |
| `scripts/` | export/verify bundles, registry builder, smoke test, figure and table scripts, `live_demo.py`, `bench_backends.py` |
| `runs/` | per-run metadata only (`eval.json`, `metrics.csv`, `config.json`, `run_summary.json`, `preds_*.npz`) — raw `.pt` checkpoints stay local |
| `splits/split_keys.json` | the fixed stratified split keys (split seed 42) |
| `reports/` | result, stress and efficiency tables (Markdown + LaTeX), `device_benchmark.md` |
| `export/` | manifest, compression report, phase status notes |
| `docs/` | working notes and the app screenshot |

## Method in one paragraph

RAF-DB single-label subset: 12,271 official train images split 90:10 (11,043 train / 1,228 val,
stratified, seed 42), and 3,068 official test images never seen during training. MediaPipe Face
Landmarker runs offline once per image and caches the 66-D geometry vector, a detection flag
`m` and a confidence `c` (zero vector and `m = c = 0` when no face is found, about 6.9% of
images). For stress conditions the geometry is re-extracted from the degraded images. The gate
weights each stream by `α = exp(−s)` where `s` is a learned per-stream log-variance; the fusion
is a residual correction, `h = u_rgb + w_geo · delta(u_rgb, u_geo)`, so at initialisation the
clean RGB feature passes through untouched. Exact equations and layer shapes are in
[`reports/methodology_facts.md`](reports/methodology_facts.md).

## Reproduction notes

- Fixed split: never change `data.split_seed` or `data.val_fraction`.
- Temperature scaling is fitted on the validation split only; the test set is used once per run by `eval.py`.
- `scripts/smoke_test.py` checks device, dataloader, pause/resume and CPU-only checkpoint saves; it must end with `=== 0 failure(s) ===`.
- Training env is pinned (`requirements.txt`): Python 3.10, torch 2.4.1+cpu with torch-directml (Radeon RX 6700S), MediaPipe 1.2.3.

## License

Code MIT (see [`LICENSE`](LICENSE)). RAF-DB is not included and remains under its own terms.
MediaPipe model assets in `assets/` are Apache-2.0.
