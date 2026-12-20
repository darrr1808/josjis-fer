# Deploying the test server (Linux · CPU-only)

The same repo runs three ways:

| Where | Python | Compute backend | Notes |
|---|---|---|---|
| Local Windows | 3.10 in `.venv` | DirectML GPU (or CPU) | full feature set, live MJPEG worker |
| Streamlit Community Cloud | 3.10 | CPU (`torch==2.4.1+cpu`) | free tier, no RAF-DB, no server camera |
| Hugging Face Spaces (Docker) | 3.10 (`Dockerfile`) | CPU | same limits as Cloud |

`requirements.txt` is a single cross-platform file: PEP 508 environment markers install
`torch-directml` / `torch` (GPU world) + `opencv-python` + `pygrabber` on Windows, and
`torch==2.4.1+cpu` / `torchvision==0.19.1+cpu` (from `--extra-index-url
https://download.pytorch.org/whl/cpu`) + `opencv-python-headless` on Linux. Everything
else is pinned identically. `requirements-app.txt` is legacy (its packages are already in
`requirements.txt`).

## a) Streamlit Community Cloud

1. Go to <https://share.streamlit.io> → **Create app** → **Deploy a public app from GitHub**.
2. Repo `darrr1808/josjis-fer`, branch `main`, Main file path `app.py`.
3. Advanced settings → **Python 3.10** → **Deploy**.

No extra configuration is needed: the model bundles in `weights/` (seed-42, ~167 MB total)
and `assets/` are in the repo, and RAF-DB is **not** in the repo, so the app starts in
cloud mode.

What works without RAF-DB:

- **🔍 Predict** — upload any face photo; clean + 5 stress conditions, probability bars,
  gate values, geometry inspector.
- **🌗 Stress sweep** — all 6 conditions on the uploaded image.
- **⚖️ Side-by-side** — the uploaded image through every in-repo checkpoint.
- **📋 Models** — the results table from `models.json`.
- **📊 Batch benchmark** — shows a "RAF-DB not found" note (needs the dataset).
- **📷 Live** — uses the **viewer's browser camera** when `streamlit-webrtc` installed
  (it is in `requirements.txt`); otherwise it shows a hint to use Predict instead.

Notes:

- The free tier **sleeps after inactivity**; the first visit after a pause cold-starts the
  server (and reloads the first checkpoint).
- ~1 vCPU: prefer **E1** (ResNet-18, RGB-only) — the fastest on CPU. Measured single-image
  latency: **24 ms/img** for E1 vs **53 ms** for E5 on 8 desktop CPU threads; cloud 1 vCPU
  is several times slower, E5 (dual-stream + MediaPipe geometry) most of all.
- To run against a dataset elsewhere, set `JOSJIS_DATASET_ROOT` in the app's Secrets
  (`JOSJIS_DATASET_ROOT = "/path/to/rafdb"`) — only useful if the path exists in the
  container, which on Cloud it normally does not.

## b) Hugging Face Spaces (Docker)

The repo ships a `Dockerfile` (`python:3.10-slim`, port **7860**) and a `.dockerignore`
that keeps `.venv`, `.git`, `cache/`, `runtime/`, `docs/`, `export/`, `*.mp4` and
`runs/*/*.pt` out of the image while keeping `weights/`, `assets/`, `configs/`,
`models.json`, `splits/` and the `runs/` metadata.

1. Create a Space: <https://huggingface.co/new-space> → SDK **Docker**, template
   **Blank**, hardware **CPU basic (free)**.
2. Push this repo to it:

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<name>
   git push space main
   ```

Hugging Face builds the `Dockerfile` and serves container port 7860 automatically
(`EXPOSE 7860`, `streamlit run app.py --server.port 7860 --server.address 0.0.0.0`).
If the Space has a YAML header in `README.md` (HF adds one), set `sdk: docker` and
`app_port: 7860`.

Local check (any machine with Docker):

```bash
docker build -t josjis-fer .
docker run --rm -p 7860:7860 josjis-fer     # http://localhost:7860
```

Optional environment variables for the Space: Settings → Variables and secrets.

## c) Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `JOSJIS_DATASET_ROOT` | `configs/base.yaml` `paths.dataset_root` | overrides the RAF-DB root; set to a non-existent path (e.g. `/nonexistent`) to simulate a dataset-less cloud deployment locally |
| `LIVE_PORT` | `0` (ephemeral) | fixed port for the local MJPEG worker so a second tunnel can point at it |
| `LIVE_STREAM_BASE` | `http://127.0.0.1:<port>` | public base URL the browser uses for `/stream` and `/stats` |
| `LIVE_FPS` | `30` | live frame-rate cap of the MJPEG worker |
| `LIVE_DEFAULT_SOURCE` | empty | source preselected in the Live tab, e.g. `Test images (RAF-DB)` |

`LIVE_*` only affect the local (server-camera / RAF-DB image) live worker; browser-camera
mode on cloud does not use the MJPEG hub or tunnels.

## d) Local-only features

These need Windows / a GPU / the RAF-DB dataset and are not available on Cloud or Spaces:

- **DirectML GPU inference** (`torch-directml`, AMD/NVIDIA/Intel via DX12); cloud is CPU-only.
- **pygrabber camera enumeration** and virtual cameras (Camo Studio, OBS, phone link);
  `camera_list()` returns `[]` on Linux.
- **Two-thread MJPEG live worker** (camera source, `/stream` + `/stats` HTTP endpoints,
  tunnel/LAN sharing via `scripts/share_app.py` and `cloudflared`).
- **RAF-DB test images**: "Random test face", "Test images (RAF-DB)" live source,
  **Batch benchmark**, and the stress image picker.
- **Training / evaluation** (`train.py`, `eval.py`, `scripts/smoke_test.py`,
  `scripts/bench_backends.py`) — require the dataset and a GPU.
