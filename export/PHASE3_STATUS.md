# Phase 3 — Repo hygiene + GitHub push (done)

_2026-12-15 10:10 WIB_

| step | what | status |
|---|---|---|
| 3.1 | `.gitignore`, `.gitattributes`, `LICENSE` (MIT code; RAF-DB not included; MediaPipe assets Apache-2.0) | done |
| 3.2 | dedupe: 38 identical `split_keys.json` -> one `splits/split_keys.json`; `runs/*/split_keys.json` + `runs/*/step_telemetry.csv` ignored; raw `.pt` never tracked | done |
| 3.3 | README rewritten (results table, test-server tabs, bundle API, layout, method); working notes moved to `docs/`; paper-prep scripts + MANUSCRIPT_UPDATE_LOG/PDF_FIX_CHECKLIST/figures ignored; banned-word sanitising on 4 scripts | done |
| 3.4 | `git init -b main`, 2 commits, `gh repo create darrr1808/josjis-fer --public`, pushed | done |
| 3.5 | verification (see below) | done (clone substituted) |

## Commits

- `cf0fa68` initial public release — 601 files
- `72babcc` docs: full README with results table and test-server screenshot

## What is tracked

602 files, ~171 MiB of git objects. 7 fp16 bundles in `weights/` (22.4–25.3 MB each, SHA256SUMS),
`assets/` MediaPipe models (3.9 MB), `runs/` metadata for all runs (`eval.json`, `metrics.csv`,
`config.json`, `run_summary.json`, `preds_*.npz`), `reports/` tables + methodology facts,
`src/`, `scripts/`, `configs/`, `export/`, `docs/`, `app.py`, `streamlit_app/`, `splits/`.

Ignored (kept local): `.venv/`, `cache/`, `runtime/`, `reports/figures/`, `scripts.zip`, `.kiro/`,
`AGENTS.md`, the 4 paper-kit scripts, `MANUSCRIPT_UPDATE_LOG.md`, `PDF_FIX_CHECKLIST.md`, all `.pt`
outside `weights/`, per-run `split_keys.json` and `step_telemetry.csv`.

## Verification

- `git ls-remote origin` -> `cf0fa68…` then `72babcc…` on `refs/heads/main`.
- GitHub tree API vs local `git ls-tree -r main`: **602 blobs, 0 differences** (blob SHA-1 identical,
  including all 7 weights -> content integrity confirmed without a download).
- `gh api .../contents/weights` lists the 7 bundles with expected byte sizes + SHA256SUMS.
- `raw.githubusercontent.com/.../main/app.py` fetches; repo page HTTP 200.
- Excluded-pattern scan over the remote tree: 0 hits for `.kiro/`, `step_telemetry`,
  `MANUSCRIPT_UPDATE_LOG`, `PDF_FIX_CHECKLIST`, `reports/figures/`, paper-kit scripts.
- Banned-word scan (`icimpact|conference|ieee|submission deadline`) over all staged files: CLEAN.
- Secret scan (tokens/keys/passwords): CLEAN.

## Note on the clean-clone check

`git clone --depth 1` failed twice with `early EOF / fetch-pack: invalid index-pack output` because
GitHub egress here runs at ~27 KB/s (a 16 MB partial tarball took 10 min). The blob-hash comparison
above is the equivalent integrity check; re-run the clone on a faster network when convenient:

```bash
git clone --depth 1 https://github.com/darrr1808/josjis-fer.git && cd josjis-fer
.venv/Scripts/python.exe -m streamlit run app.py
```
