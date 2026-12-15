# Rare-Class Precision, Recall, F1 & Confusion Matrix Audit (`E5 v2` vs. `E1`)

Zero-training audit on clean RAF-DB test predictions (`preds_clean.npz`, $N=3,068$, 3 seeds: 42, 43, 44; `ddof=1`).

---

## 1. Complete 7-Class Precision / Recall / F1 Table (3-Seed `mean ± std`, %)

| Class (n) | Metric | `E1` (ResNet-18) | `E1_darkaug` | `E5 v1` (UG-DSF v1) | `E5 v2` (UG-DSF v2) | Δ (`E5 v2 − E1`) | Δ (`E5 v2 − E1_darkaug`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Surprise (329) | Prec | 86.43 ± 2.67 | 86.60 ± 3.16 | 84.82 ± 0.57 | 86.83 ± 2.77 | +0.40 | +0.23 |
|  | Rec | 86.63 ± 1.39 | 87.54 ± 1.61 | 85.51 ± 1.83 | 84.19 ± 1.99 | -2.44 | -3.35 |
|  | F1 | 86.51 ± 1.30 | 87.02 ± 0.96 | 85.16 ± 1.05 | 85.46 ± 0.81 | -1.05 | -1.56 |
| **Fear (74)** | Prec | 71.19 ± 4.55 | 74.90 ± 6.57 | 63.89 ± 7.66 | 65.91 ± 9.09 | -5.28 | -8.99 |
|  | Rec | 55.86 ± 2.81 | 59.46 ± 1.35 | 54.95 ± 2.81 | 61.71 ± 4.34 | +5.85 | +2.25 |
|  | F1 | 62.47 ± 1.01 | 66.23 ± 3.14 | 58.88 ± 2.90 | 63.43 ± 4.51 | +0.96 | -2.80 |
| **Disgust (160)** | Prec | 62.87 ± 3.39 | 61.91 ± 5.12 | 61.80 ± 0.93 | 59.61 ± 2.25 | -3.26 | -2.30 |
|  | Rec | 60.83 ± 2.19 | 60.42 ± 1.30 | 60.63 ± 1.65 | 62.92 ± 2.01 | +2.09 | +2.50 |
|  | F1 | 61.75 ± 0.52 | 61.05 ± 2.10 | 61.19 ± 0.70 | 61.20 ± 1.75 | -0.55 | +0.15 |
| Happiness (1185) | Prec | 94.76 ± 0.62 | 94.73 ± 0.76 | 95.10 ± 1.60 | 95.45 ± 0.94 | +0.69 | +0.72 |
|  | Rec | 93.00 ± 0.30 | 92.88 ± 0.48 | 92.26 ± 1.11 | 92.88 ± 1.24 | -0.12 | +0.00 |
|  | F1 | 93.87 ± 0.24 | 93.79 ± 0.18 | 93.65 ± 0.24 | 94.14 ± 0.21 | +0.27 | +0.35 |
| Sadness (478) | Prec | 84.73 ± 1.11 | 82.18 ± 0.93 | 81.26 ± 2.55 | 81.05 ± 2.28 | -3.68 | -1.13 |
|  | Rec | 83.89 ± 1.11 | 84.87 ± 2.42 | 84.17 ± 1.90 | 86.12 ± 2.24 | +2.23 | +1.25 |
|  | F1 | 84.30 ± 0.84 | 83.49 ± 1.35 | 82.65 ± 0.61 | 83.48 ± 0.99 | -0.82 | -0.01 |
| Anger (162) | Prec | 78.13 ± 2.06 | 80.10 ± 1.20 | 75.72 ± 6.17 | 76.84 ± 4.14 | -1.29 | -3.26 |
|  | Rec | 79.22 ± 1.55 | 79.42 ± 2.34 | 79.84 ± 1.98 | 81.89 ± 0.94 | +2.67 | +2.47 |
|  | F1 | 78.66 ± 1.25 | 79.74 ± 1.25 | 77.68 ± 4.11 | 79.24 ± 2.13 | +0.58 | -0.50 |
| Neutral (680) | Prec | 80.61 ± 0.91 | 81.70 ± 0.73 | 81.40 ± 1.12 | 82.42 ± 3.04 | +1.81 | +0.72 |
|  | Rec | 85.78 ± 1.70 | 84.41 ± 2.04 | 83.53 ± 1.03 | 81.62 ± 3.08 | -4.16 | -2.79 |
|  | F1 | 83.11 ± 0.97 | 83.02 ± 0.70 | 82.44 ± 0.08 | 81.94 ± 0.25 | -1.17 | -1.08 |

## 2. False-Positive & Prediction-Volume Audit on Rare Classes (*Fear* & *Disgust*)

| Model | Fear TP (of 74) | Fear FP (mean ± std) | Total Pred Fear | Disgust TP (of 160) | Disgust FP (mean ± std) | Total Pred Disgust |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1` | 41.3 | 17.0 ± 4.6 | 58.3 | 97.3 | 58.0 ± 10.5 | 155.3 |
| `E1_darkaug` | 44.0 | 15.0 ± 5.0 | 59.0 | 96.7 | 60.3 ± 14.0 | 157.0 |
| `E5 v1` | 40.7 | 23.7 ± 7.8 | 64.3 | 97.0 | 60.0 ± 3.6 | 157.0 |
| `E5 v2` | 45.7 | 24.7 ± 11.0 | 70.3 | 100.7 | 68.3 ± 6.1 | 169.0 |

## 3. Confusion Matrix Shifts (`E5 v2 − E1`) for *Fear* and *Disgust*

### Fear (True n = 74)
| Predicted Class | `E1` (%) [cnt] | `E5 v2` (%) [cnt] | Shift Δ (pp) |
| :--- | :---: | :---: | :---: |
| Surprise | 16.67% [12.3] | 13.51% [10.0] | -3.15 |
| Fear | 55.86% [41.3] | 61.71% [45.7] | +5.86 |
| Disgust | 3.15% [2.3] | 3.15% [2.3] | +0.00 |
| Happiness | 3.60% [2.7] | 3.15% [2.3] | -0.45 |
| Sadness | 12.16% [9.0] | 11.26% [8.3] | -0.90 |
| Anger | 5.41% [4.0] | 2.70% [2.0] | -2.70 |
| Neutral | 3.15% [2.3] | 4.50% [3.3] | +1.35 |

### Disgust (True n = 160)
| Predicted Class | `E1` (%) [cnt] | `E5 v2` (%) [cnt] | Shift Δ (pp) |
| :--- | :---: | :---: | :---: |
| Surprise | 2.71% [4.3] | 2.50% [4.0] | -0.21 |
| Fear | 0.63% [1.0] | 1.46% [2.3] | +0.83 |
| Disgust | 60.83% [97.3] | 62.92% [100.7] | +2.08 |
| Happiness | 6.87% [11.0] | 5.21% [8.3] | -1.67 |
| Sadness | 7.50% [12.0] | 10.42% [16.7] | +2.92 |
| Anger | 6.46% [10.3] | 7.92% [12.7] | +1.46 |
| Neutral | 15.00% [24.0] | 9.58% [15.3] | -5.42 |

## 4. Statistical Significance on Rare Classes

### 4.1 Paired McNemar Tests (Restricted to Rare Samples)
| Comparison | Subset | Pooled `(b, c)` | Pooled ΔAcc (pp) | Pooled χ² | Pooled `p` | Majority-Vote `(b, c)` | Maj `p` | Per-Seed `p` (s42 / s43 / s44) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E5_v2_vs_E1` | `Rare_234_Fear+Disgust` | (74, 51) | +3.28 | 3.87 | 0.0487 | (15, 12) | 0.7011 | 0.5424 / 0.3240 / 0.1352 |
| `E5_v2_vs_E1` | `Fear_74` | (19, 6) | +5.86 | 5.76 | 0.0146 | (3, 0) | 0.2500 | 1.0000 / 0.0312 / 0.0215 |
| `E5_v2_vs_E1` | `Disgust_160` | (55, 45) | +2.08 | 0.81 | 0.3682 | (12, 12) | 1.0000 | 0.3915 / 1.0000 / 0.7359 |
| `E5_v2_vs_E1_darkaug` | `Rare_234_Fear+Disgust` | (71, 54) | +2.42 | 2.05 | 0.1521 | (14, 16) | 0.8555 | 0.6076 / 0.1263 / 0.8854 |
| `E5_v2_vs_E1_darkaug` | `Fear_74` | (14, 9) | +2.25 | 0.70 | 0.4049 | (2, 4) | 0.6875 | 0.3750 / 0.2891 / 0.3438 |
| `E5_v2_vs_E1_darkaug` | `Disgust_160` | (57, 45) | +2.50 | 1.19 | 0.2760 | (12, 12) | 1.0000 | 0.2649 / 0.3105 / 0.8714 |

### 4.2 Welch's Two-Sample t-Test Across 3 Seeds (Fear & Disgust F1 / Precision / Recall)
| Comparison | Class | Metric | `E5 v2` (%) | Ref (%) | Δ (pp) | Welch `t` | `p`-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E5_v2_vs_E1` | Fear | F1 | 63.43 ± 4.51 | 62.47 ± 1.01 | +0.96 | +0.361 | 0.7496 |
| `E5_v2_vs_E1` | Fear | PRECISION | 65.91 ± 9.09 | 71.19 ± 4.55 | -5.28 | -0.899 | 0.4361 |
| `E5_v2_vs_E1` | Fear | RECALL | 61.71 ± 4.34 | 55.86 ± 2.81 | +5.86 | +1.960 | 0.1334 |
| `E5_v2_vs_E1` | Disgust | F1 | 61.20 ± 1.75 | 61.75 ± 0.52 | -0.55 | -0.519 | 0.6484 |
| `E5_v2_vs_E1` | Disgust | PRECISION | 59.61 ± 2.25 | 62.87 ± 3.39 | -3.26 | -1.387 | 0.2480 |
| `E5_v2_vs_E1` | Disgust | RECALL | 62.92 ± 2.01 | 60.83 ± 2.19 | +2.08 | +1.213 | 0.2925 |
| `E5_v2_vs_E1_darkaug` | Fear | F1 | 63.43 ± 4.51 | 66.23 ± 3.14 | -2.79 | -0.881 | 0.4337 |
| `E5_v2_vs_E1_darkaug` | Fear | PRECISION | 65.91 ± 9.09 | 74.90 ± 6.57 | -8.99 | -1.388 | 0.2439 |
| `E5_v2_vs_E1_darkaug` | Fear | RECALL | 61.71 ± 4.34 | 59.46 ± 1.35 | +2.25 | +0.858 | 0.4686 |
| `E5_v2_vs_E1_darkaug` | Disgust | F1 | 61.20 ± 1.75 | 61.05 ± 2.10 | +0.15 | +0.094 | 0.9299 |
| `E5_v2_vs_E1_darkaug` | Disgust | PRECISION | 59.61 ± 2.25 | 61.91 ± 5.12 | -2.30 | -0.712 | 0.5322 |
| `E5_v2_vs_E1_darkaug` | Disgust | RECALL | 62.92 ± 2.01 | 60.42 ± 1.30 | +2.50 | +1.809 | 0.1566 |

## 5. Honest Verdict

- Fear (n=74): Recall rises +5.85 pp (55.86% -> 61.71%), while Precision shifts -5.28 pp (71.19% -> 65.91%), yielding F1 +0.96 pp (62.47% -> 63.43%, Welch p=0.7496); mean FPs predicted as Fear change by +7.7 (17.0 -> 24.7).
- Disgust (n=160): Recall rises +2.09 pp (60.83% -> 62.92%), while Precision shifts -3.26 pp (62.87% -> 59.61%), yielding F1 -0.55 pp (61.75% -> 61.20%, Welch p=0.6484); mean FPs predicted as Disgust change by +10.3 (58.0 -> 68.3).
- Pooled paired McNemar across the 234 rare samples (702 paired predictions across 3 seeds): `(b=74, c=51)`, ΔAcc `+3.28 pp`, χ²=`3.87`, `p=0.0487` (majority vote: `(b=15, c=12)`, `p=0.7011`).

**Bottom-line verdict:** `E5 v2` **primarily trades precision for recall** on *Fear* and *Disgust* rather than cleanly separating them with higher F1. It predicts more samples as Fear/Disgust (higher Recall, but more false positives and lower Precision), leaving class-level F1 statistically flat vs. `E1` (and slightly behind `E1_darkaug`). Do NOT claim `E5 v2` solves or decisively improves rare-class differentiation — frame it honestly as a recall/precision operating-point shift.
