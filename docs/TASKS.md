# TASKS (Phase 2 checklist)

Legend: `[ ]` todo, `[~]` running, `[x]` done, `[!]` blocked. Rules: see `AGENTS.md`.
`$py = ".\.venv\Scripts\python.exe"` from repo root `C:\Users\darre\.kiro\crew\workspace\josjis_fer`.

## Phase 1 (done by architect)
- [x] Environment, venv, dataset schema verified
- [x] Codebase built; `scripts\smoke_test.py` = 0 failures (13 checks)

## 0. Sanity
- [x] `& $py scripts\smoke_test.py` ends with `=== 0 failure(s) ===` (last run after final data.py fix: 13 PASS, 0 failures)

## 1. MediaPipe features
- [x] Clean features: `& $py scripts\extract_mediapipe.py` -> `cache\rafdb_mediapipe.parquet`. Total 15,339 images (train 12,271 + test 3,068), runtime 5 min 20 s (~48 img/s). Detection: train 93.2% (11,433/12,271), test 93.0% (2,852/3,068), overall 93.1%. Mean det_conf 0.719.
- [x] Stress features (test only), all five caches built; each extraction exited 0:
  - [x] `--stress gamma2.5`
  - [x] `--stress gamma3.5`
  - [x] `--stress gamma0.4`
  - [x] `--stress occl_eyes`
  - [x] `--stress occl_mouth`

## 2. Training (seed 42 first; seeds 43, 44 after all seed-42 runs are done)
Command: `& $py train.py --config configs\<cfg>.yaml --seed <s> --plain` ; if exit 3 -> add `--resume auto`.
| Task | Config | s42 | s43 | s44 |
|---|---|---|---|---|
| E1 ResNet-18 RGB | e1_resnet18_rgb | [x] 86.2% acc, 78.7% macro-F1, ECE 0.018→0.021 | [ ] | [ ] |
| E1b MobileNetV3 | e1_mobilenetv3_rgb | [ ] | | |
| E1c ConvNeXt-T | e1_convnext_tiny_rgb | [!] SKIPPED by Darren 2026-11-23: ~36 min/epoch on DirectML (~13 h total); stopped at epoch 11/30, ckpt kept in runs\e1_convnext_tiny_rgb_s42 | | |
| E2 Geometry MLP | e2_mp_mlp | [x] completed; eval.json present | [ ] | [ ] |
| E3 Mod-ResNet-18 (MSDF+CA) | e3_mod_resnet18_rgb | [x] completed; eval.json present | [ ] | [ ] |
| E4 Concat fusion | e4_concat_fusion | [x] 66.79% acc, 57.00% macro-F1, ECE 0.0291, latency 8.48 ms/img | [ ] | [ ] |
| E5 UG-DSF (proposed) | e5_ug_dsf | [x] best val F1 0.7899; test (after TS) acc 84.81%, macro-F1 76.46%, ECE 0.0480, T=1.171, 6.95 ms/img | [ ] | [ ] |
| E6 UG-DSF 10% label noise | e6_ug_dsf_noise10 | [ ] | | |
| E6 UG-DSF 20% label noise | e6_ug_dsf_noise20 | [ ] | | |
| E6 ResNet-18 10% label noise | e6_resnet18_noise10 | [ ] | | |
| E6 ResNet-18 20% label noise | e6_resnet18_noise20 | [ ] | | |
Record best val macro-F1 (printed at the end, also in `DONE`).

## 3. Evaluation (after each run has `DONE`)
- [ ] `& $py eval.py --run runs\<exp>_s<seed>` for every finished run (clean + 5 stress conditions; TS fitted on val).
- [ ] Check every `eval.json` stress entry says `geo_features: stress:...` (not `MISSING_STRESS_CACHE`).

## 4. Figures and tables
- [ ] Delete `runs\smoke_ug_dsf_s42\eval.json` (test run, not a result).
- [ ] `& $py scripts\make_figures.py` -> `reports\figures\*.png`, `reports\results_table.md/.tex`, `reports\stress_table.md`.
- [ ] Sanity: E5 `gate_vs_brightness` plot should show w_geo rising as brightness drops. Note if not.

## Notes
(append problems, fixes, and decisions here with date)
- 2026-11-22 10:30: E1c ConvNeXt-T run was killed at epoch 2 (05:24, no error; the chain and train process both vanished, so likely the Kiro runtime recycle that kills processes it launched). Also ConvNeXt on DirectML is very slow (~7 img/s, ~26 min/epoch, ~13 h for 30 epochs) and hit one OOM at chunk 32. E1c left NOT done; decision pending with Darren.
- 2026-11-22 10:30: Seed-42 done for E1, E1b, E2, E3, E4, E5, E6 x4. `make_figures.py` run; `runs\smoke_ug_dsf_s42\eval.json` renamed to `eval.json.bak`. Old smoke PNGs in `reports\figures` are stale, ignore them.
- 2026-11-21: Original chain (`scripts\run_seed42.ps1`) stopped during E4 (PC sleep likely). E4 resumed and finished; E5 run alone.
- 2026-11-22: Remaining seed-42 runs (E6 x4, E1b, E1c) chained by `scripts\run_seed42_rest.ps1`; log `runs\chain_seed42_rest.log`. Resource limits in `runtime\control.json` raised by user request (cpu 90/95, ram 85/92).
