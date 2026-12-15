# Phase 2 — Streamlit test server (build status)

_Updated: 2026-12-15 09:19 WIB — **complete** (11 min wall-clock, est. 45 min)_

| step | description | est | actual | status |
|---|---|---|---|---|
| 2.0 | install Streamlit, verify training pins unchanged | 5 min | 4 min | done |
| 2.1 | `streamlit_app/core.py` (cached bundles, MediaPipe singleton, dataset, batch runner) | 10 min | 2 min | done |
| 2.2 | `app.py` — Predict / Stress sweep / Batch benchmark / Side-by-side / Models tabs | 20 min | 3 min | done |
| 2.3 | verification: AppTest harness, live server, HTTP 200, screenshots | 10 min | 3 min | done |
| 2.4 | `.streamlit/config.toml`, `requirements-app.txt`, README stub | 5 min | 1 min | done |

Progress: 5/5 steps (100%)

Notes:
- Streamlit 1.65.0 installed with `uv pip install`; torch 2.4.1 / torchvision 0.19.1 / mediapipe 1.2.3 / numpy 2.2.6 / pyarrow 25.0.1 unchanged (diff checked against `export/venv_pins_before_streamlit.json`).
- No paper-submission wording anywhere in app strings (grep over app.py, streamlit_app/, .streamlit/, README.md, requirements-app.txt -> CLEAN).
- AppTest: 0 exceptions on fresh run, Random test face, Run all 6 conditions, Compare all checkpoints, Run benchmark (100 imgs, E1, 2.3 s CPU).
- Live server: http://localhost:8505 (/_stcore/health -> 200 ok); Predict gave "Happiness 93.1% correct, w_geo 0.052"; Side-by-side consensus Anger 5/7; Models tab renders.
- Memory policy: @st.cache_resource(max_entries=2) for bundles, singleton MediaPipe extractor, side-by-side clears the bundle cache after every model.
