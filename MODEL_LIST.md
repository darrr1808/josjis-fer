# Model List — UG-DSF Facial Expression Recognition

Generated from `runs/*/eval.json` on 2026-12-14T16:38:24+07:00 · 10 published models · 7 in-repo bundles (seed 42, fp16) · 21 extra checkpoints on GitHub Releases.

All numbers are **3-seed mean ± std** (seeds 42/43/44; E1b is seed 42 only) on the 3,068-image RAF-DB test set. Lower ECE is better; ECE values are in %.

## Clean test performance

| ID | Model | Seeds | Params (M) | Acc (%) | Macro-F1 (%) | ECE pre (%) | ECE TS (%) | Bundle |
|---|---|---:|---:|---:|---:|---:|---:|---|
| E1 | ResNet-18 baseline | 3 | 11.18 | 86.00 ± 0.24 | 78.67 ± 0.08 | 1.72 ± 0.15 | 1.82 ± 0.30 | `weights/E1_s42.pt` (22.4 MB, fp16) |
| E1_darkaug | ResNet-18 + Dark Augmentation | 3 | 11.18 | 85.97 ± 0.77 | 79.19 ± 1.32 | 1.86 ± 0.46 | 2.07 ± 0.32 | `weights/E1_darkaug_s42.pt` (22.4 MB, fp16) |
| E3 | Modified ResNet-18 (MSDF + CA) | 3 | 12.31 | 84.98 ± 0.15 | 77.46 ± 0.49 | 4.94 ± 0.42 | 4.09 ± 0.08 | `weights/E3_s42.pt` (24.7 MB, fp16) |
| E4_balanced | Aux-Supervised Concatenation | 3 | 12.40 | 85.13 ± 0.48 | 77.15 ± 1.26 | 5.14 ± 0.40 | 4.76 ± 0.67 | `weights/E4_balanced_s42.pt` (24.9 MB, fp16) |
| E5 | UG-DSF | 3 | 12.59 | 85.51 ± 0.32 | 78.41 ± 0.76 | 5.05 ± 0.30 | 4.76 ± 0.68 | `weights/E5_s42.pt` (25.3 MB, fp16) |
| E6_UG-DSF_noise20 | UG-DSF (20% label noise) | 3 | 12.59 | 82.44 ± 0.48 | 73.57 ± 1.03 | 19.12 ± 2.09 | 2.67 ± 0.74 | `weights/E6_UG-DSF_noise20_s42.pt` (25.3 MB, fp16) |
| E6_ResNet18_noise20 | ResNet-18 (20% label noise) | 3 | 11.18 | 76.21 ± 2.05 | 67.17 ± 1.83 | 17.60 ± 0.81 | 2.51 ± 0.68 | `weights/E6_ResNet18_noise20_s42.pt` (22.4 MB, fp16) |
| E1b | MobileNetV3-Large | 1 | 2.98 | 81.98 | 74.10 | 1.88 | 1.63 | Release only |
| E2 | GeoMLP (MediaPipe only) | 3 | 0.09 | 66.35 ± 0.24 | 56.47 ± 0.41 | 2.47 ± 0.20 | 2.42 ± 0.31 | Release only |
| E4 | Naive Concatenation Fusion | 3 | 12.39 | 65.90 ± 0.80 | 55.49 ± 1.37 | 3.82 ± 0.43 | 2.61 ± 0.28 | Release only |

## Stress Macro-F1 (%) — mean ± std over seeds

| ID | Clean | γ=0.4 (over-exposed) | γ=2.5 (dark) | γ=3.5 (very dark) | Eyes occluded | Mouth occluded |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 78.67 ± 0.08 | 76.69 ± 0.85 | 74.73 ± 0.16 | 69.77 ± 1.30 | 60.00 ± 0.54 | 59.98 ± 1.76 |
| E1_darkaug | 79.19 ± 1.32 | 77.54 ± 0.73 | 76.41 ± 0.89 | 74.32 ± 1.14 | 59.09 ± 1.15 | 62.35 ± 0.96 |
| E3 | 77.46 ± 0.49 | 76.53 ± 0.28 | 73.40 ± 0.56 | 68.66 ± 0.24 | 61.40 ± 0.50 | 60.70 ± 0.09 |
| E4_balanced | 77.15 ± 1.26 | 75.53 ± 0.99 | 72.15 ± 0.98 | 67.52 ± 1.19 | 59.20 ± 1.24 | 57.44 ± 1.33 |
| E5 | 78.41 ± 0.76 | 76.64 ± 0.57 | 75.77 ± 1.56 | 72.15 ± 1.60 | 59.95 ± 2.72 | 62.34 ± 1.80 |
| E6_UG-DSF_noise20 | 73.57 ± 1.03 | 71.00 ± 1.56 | 70.40 ± 0.73 | 66.81 ± 0.59 | 53.82 ± 2.65 | 55.10 ± 1.22 |
| E6_ResNet18_noise20 | 67.17 ± 1.83 | 64.87 ± 0.73 | 60.67 ± 0.59 | 54.34 ± 0.37 | 49.43 ± 1.72 | 52.82 ± 0.96 |
| E1b | 74.10 | 71.98 | 69.00 | 63.50 | 57.15 | 52.53 |
| E2 | 56.47 ± 0.41 | 55.96 ± 0.90 | 52.86 ± 0.86 | 47.60 ± 0.37 | 31.46 ± 0.85 | 29.76 ± 0.54 |
| E4 | 55.49 ± 1.37 | 56.11 ± 0.26 | 51.79 ± 0.98 | 47.46 ± 0.75 | 32.86 ± 0.78 | 28.88 ± 0.35 |

## Release-only checkpoints (GitHub Releases)

Downloaded on demand by `src.inference.ensure_weights(id, seed)` and verified against `weights/SHA256SUMS`.

| ID | extra seeds | checkpoints |
|---|---:|---:|
| E1 | 43, 44 | 2 |
| E1_darkaug | 43, 44 | 2 |
| E3 | 43, 44 | 2 |
| E4_balanced | 43, 44 | 2 |
| E5 | 43, 44 | 2 |
| E6_UG-DSF_noise20 | 43, 44 | 2 |
| E6_ResNet18_noise20 | 43, 44 | 2 |
| E1b | 42 | 1 |
| E2 | 42, 43, 44 | 3 |
| E4 | 42, 43, 44 | 3 |

## Superseded runs (kept for traceability, hidden from the app)

- 6 run(s) — superseded architecture, replaced by the promoted UG-DSF
- 2 run(s) — 1-seed 10% label-noise run, omitted from 3-seed tables
- 1 run(s) — incomplete run (no DONE/eval.json)
- 1 run(s) — smoke test run (excluded from all tables)

Their `eval.json` / `metrics.csv` stay on disk for auditability; they are never loaded by the app and carry no public model ID.
