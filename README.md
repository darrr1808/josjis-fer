# UG-DSF — Uncertainty-Gated Dual-Stream Fusion for Facial Expression Recognition

7-class facial expression recognition on RAF-DB (single-label subset) with a dual-stream model:
a multi-scale ResNet-18 RGB branch plus a 66-d MediaPipe geometric branch, merged by a
per-sample uncertainty gate.

This repository also contains the **test server** (Streamlit) used to try the checkpoints
on single images, stress conditions, and the full test split.

## Quick start

```bash
# 1. environment (Python 3.10)
uv venv --python 3.10 .venv
uv pip install --python .venv/Scripts/python.exe --prerelease=allow -r requirements.txt
uv pip install --python .venv/Scripts/python.exe -r requirements-app.txt

# 2. run the test server
.venv/Scripts/python.exe -m streamlit run app.py
#   -> http://localhost:8501   (share on the LAN: --server.address 0.0.0.0)
```

## What is in here

| path | what |
|---|---|
| `app.py`, `streamlit_app/` | test server: Predict · Stress sweep · Batch benchmark · Side-by-side · Models |
| `weights/` | 7 seed-42 model bundles (fp16, self-contained: weights + config + scaler + calibration) |
| `models.json`, `MODEL_LIST.md` | model list with 3-seed metrics and checkpoint locations |
| `src/` | models, data pipeline, MediaPipe features, metrics, trainer, inference, quantisation |
| `scripts/` | export / verify / registry builders, smoke test, figure scripts |
| `reports/` | result tables and figures |
| `configs/` | experiment configs (YAML) |

The RAF-DB dataset itself is **not** redistributed here — place it at the path in
`configs/base.yaml` (`paths.dataset_root`) to use the dataset-backed tabs.
