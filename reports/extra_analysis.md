# Extra Zero-Training Paper Analyses

## 1. 7-Class Per-Class Recall & 5-Class Supplementary Subset (No Fear/Disgust)

| Model | 7-Class Acc (%) | 7-Class Macro-F1 (%) | 5-Class Acc (%) | 5-Class Macro-F1 (%) | Fear Recall (%) | Disgust Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `e1_resnet18_rgb` | 86.00 ± 0.24 | 78.67 ± 0.08 | 89.81 ± 0.29 | 88.11 ± 0.40 | 55.86 ± 2.81 | 60.83 ± 2.19 |
| `e1_resnet18_darkaug` | 85.97 ± 0.77 | 79.19 ± 1.32 | 89.85 ± 0.34 | 88.40 ± 0.34 | 59.46 ± 1.35 | 60.42 ± 1.30 |
| `e3_mod_resnet18_rgb` | 84.98 ± 0.15 | 77.46 ± 0.49 | 89.07 ± 0.18 | 87.39 ± 0.19 | 56.76 ± 1.35 | 57.08 ± 4.73 |
| `e4_concat_balanced` | 85.13 ± 0.48 | 77.15 ± 1.26 | 89.11 ± 0.18 | 87.03 ± 0.50 | 56.76 ± 2.70 | 52.29 ± 4.02 |
| `e5_ug_dsf` | 85.14 ± 0.30 | 77.38 ± 0.84 | 89.16 ± 0.34 | 87.23 ± 0.71 | 54.95 ± 2.81 | 60.63 ± 1.65 |
| `e5_ug_dsf_v2` | 85.51 ± 0.32 | 78.41 ± 0.76 | 89.54 ± 0.18 | 87.68 ± 0.65 | 61.71 ± 4.34 | 62.92 ± 2.01 |

## 2. Paired McNemar's Significance Tests (3,068 Test Images)

| Comparison | Condition | Pooled 3-Seed `(b, c)` | Pooled ΔAcc (pp) | Pooled χ² | Pooled `p` | Majority-Vote `(b, c)` | Maj `p` | Per-Seed `p` (s42 / s43 / s44) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 v1 vs E1 (clean) | `clean` | (386, 465) | -0.86 | 7.15 | 7.46e-03 | (96, 111) | 3.31e-01 | 1.70e-02 / 5.83e-01 / 1.25e-01 |
| E5 v2 vs E1 (clean) | `clean` | (414, 459) | -0.49 | 2.22 | 1.36e-01 | (93, 96) | 8.84e-01 | 4.44e-01 / 3.31e-01 / 4.73e-01 |
| E5 v2 vs E5 v1 (clean) | `clean` | (464, 430) | +0.37 | 1.22 | 2.70e-01 | (99, 87) | 4.20e-01 | 1.10e-01 / 6.87e-01 / 4.57e-01 |
| E5 v1 vs E1 (gamma3.5) | `gamma3.5` | (830, 519) | +3.38 | 71.24 | 3.17e-17 | (237, 129) | 1.77e-08 | 6.35e-07 / 2.02e-08 / 6.09e-05 |
| E5 v2 vs E1 (gamma3.5) | `gamma3.5` | (763, 584) | +1.94 | 23.52 | 1.23e-06 | (198, 127) | 9.73e-05 | 3.74e-03 / 5.89e-02 / 2.91e-04 |
| E5 v1 vs E1-darkaug (clean) | `clean` | (406, 483) | -0.84 | 6.50 | 1.08e-02 | (92, 127) | 2.14e-02 | 3.52e-04 / 8.57e-01 / 6.08e-01 |
| E5 v2 vs E1-darkaug (clean) | `clean` | (395, 438) | -0.47 | 2.12 | 1.46e-01 | (85, 108) | 1.13e-01 | 3.23e-02 / 5.21e-01 / 8.59e-01 |
| E5 v1 vs E1-darkaug (gamma3.5) | `gamma3.5` | (493, 523) | -0.33 | 0.83 | 3.63e-01 | (111, 124) | 4.34e-01 | 1.07e-01 / 1.59e-01 / 1.36e-01 |
| E5 v2 vs E1-darkaug (gamma3.5) | `gamma3.5` | (478, 640) | -1.76 | 23.18 | 1.47e-06 | (100, 150) | 1.88e-03 | 6.96e-05 / 4.71e-07 / 4.25e-01 |
| E6-v1 vs E6-ResNet18 (20% noise) | `clean` | (928, 679) | +2.71 | 38.27 | 6.15e-10 | (229, 148) | 3.55e-05 | 9.78e-13 / 8.20e-01 / 2.01e-03 |
| E6-v2 vs E6-ResNet18 (20% noise) | `clean` | (1055, 481) | +6.24 | 213.76 | 2.08e-48 | (266, 107) | 9.57e-17 | 2.31e-33 / 1.04e-07 / 4.29e-16 |
| E6-v2 vs E6-v1 (20% noise) | `clean` | (790, 465) | +3.53 | 83.65 | 5.92e-20 | (188, 110) | 7.30e-06 | 2.77e-07 / 3.55e-08 / 1.96e-07 |
| E4-bal vs E4-naive (clean) | `clean` | (2277, 507) | +19.23 | 1124.05 | 1.96e-246 | (791, 152) | 8.64e-105 | 1.46e-79 / 4.42e-100 / 1.66e-90 |

## 3. Geometric Stream Permutation Importance (Top 12, 3-Seed Mean ± Std, 5 Repeats)

### `e2_mp_mlp_clean` (Base Macro-F1: 56.47%, Base Acc: 66.35%)

| Rank | Feature | Type | Macro-F1 Drop (pp) | Acc Drop (pp) |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `mar` | ratio | 15.107 ± 2.267 | 12.501 |
| 2 | `mouth_width` | ratio | 8.734 ± 0.752 | 7.568 |
| 3 | `nose_chin` | ratio | 7.871 ± 1.354 | 9.374 |
| 4 | `mouth_corner_elev_left` | ratio | 7.461 ± 0.129 | 7.710 |
| 5 | `mouth_corner_elev_right` | ratio | 6.854 ± 0.252 | 7.992 |
| 6 | `brow_inner_left` | ratio | 6.130 ± 0.719 | 5.487 |
| 7 | `brow_inner_right` | ratio | 5.853 ± 0.996 | 5.315 |
| 8 | `nose_upperlip` | ratio | 4.742 ± 0.808 | 4.455 |
| 9 | `lip_open_outer` | ratio | 4.506 ± 1.421 | 3.505 |
| 10 | `ear_right` | ratio | 3.657 ± 0.309 | 3.407 |
| 11 | `brow_eye_left` | ratio | 3.248 ± 0.599 | 3.635 |
| 12 | `ear_left` | ratio | 3.102 ± 0.996 | 2.897 |

### `e2_mp_mlp_gamma3.5` (Base Macro-F1: 47.60%, Base Acc: 59.47%)

| Rank | Feature | Type | Macro-F1 Drop (pp) | Acc Drop (pp) |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `mar` | ratio | 11.689 ± 1.335 | 10.897 |
| 2 | `mouth_width` | ratio | 6.462 ± 0.462 | 6.854 |
| 3 | `nose_chin` | ratio | 5.927 ± 0.496 | 8.183 |
| 4 | `mouth_corner_elev_right` | ratio | 5.610 ± 0.987 | 6.960 |
| 5 | `brow_inner_right` | ratio | 5.049 ± 0.631 | 4.583 |
| 6 | `mouth_corner_elev_left` | ratio | 4.861 ± 1.040 | 5.845 |
| 7 | `brow_inner_left` | ratio | 4.417 ± 0.489 | 4.252 |
| 8 | `lip_open_outer` | ratio | 3.519 ± 1.214 | 3.740 |
| 9 | `nose_upperlip` | ratio | 3.409 ± 0.525 | 3.183 |
| 10 | `ear_right` | ratio | 2.358 ± 0.164 | 2.310 |
| 11 | `brow_eye_left` | ratio | 1.807 ± 0.707 | 2.384 |
| 12 | `ear_left` | ratio | 1.463 ± 0.829 | 1.502 |

### `e5_ug_dsf_v2_clean` (Base Macro-F1: 78.41%, Base Acc: 85.51%)

| Rank | Feature | Type | Macro-F1 Drop (pp) | Acc Drop (pp) |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `mar` | ratio | 0.597 ± 0.230 | 0.443 |
| 2 | `nose_chin` | ratio | 0.330 ± 0.119 | 0.250 |
| 3 | `mouth_width` | ratio | 0.241 ± 0.103 | 0.230 |
| 4 | `ear_left` | ratio | 0.223 ± 0.185 | 0.196 |
| 5 | `eyeLookOutRight` | blendshape | 0.198 ± 0.045 | 0.111 |
| 6 | `brow_inner_left` | ratio | 0.186 ± 0.016 | 0.150 |
| 7 | `ear_right` | ratio | 0.178 ± 0.079 | 0.143 |
| 8 | `brow_inner_right` | ratio | 0.175 ± 0.156 | 0.122 |
| 9 | `lip_open_outer` | ratio | 0.163 ± 0.071 | 0.130 |
| 10 | `eyeLookInLeft` | blendshape | 0.157 ± 0.118 | 0.117 |
| 11 | `mouth_corner_elev_right` | ratio | 0.157 ± 0.078 | 0.133 |
| 12 | `mouthLowerDownRight` | blendshape | 0.156 ± 0.036 | 0.104 |

### `e5_ug_dsf_v2_gamma3.5` (Base Macro-F1: 72.15%, Base Acc: 80.10%)

| Rank | Feature | Type | Macro-F1 Drop (pp) | Acc Drop (pp) |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `mar` | ratio | 1.257 ± 0.367 | 0.958 |
| 2 | `mouth_width` | ratio | 0.539 ± 0.536 | 0.458 |
| 3 | `brow_inner_left` | ratio | 0.220 ± 0.229 | 0.109 |
| 4 | `ear_left` | ratio | 0.174 ± 0.397 | 0.080 |
| 5 | `nose_chin` | ratio | 0.172 ± 0.501 | 0.093 |
| 6 | `mouthLowerDownRight` | blendshape | 0.151 ± 0.176 | 0.096 |
| 7 | `ear_right` | ratio | 0.133 ± 0.503 | 0.078 |
| 8 | `brow_inner_right` | ratio | 0.129 ± 0.192 | 0.028 |
| 9 | `lip_open_outer` | ratio | 0.117 ± 0.244 | 0.126 |
| 10 | `mouthLowerDownLeft` | blendshape | 0.111 ± 0.081 | 0.091 |
| 11 | `eyeLookOutRight` | blendshape | 0.104 ± 0.128 | 0.063 |
| 12 | `eyeLookInLeft` | blendshape | 0.097 ± 0.179 | 0.037 |

## 4. Grad-CAM Selected Test Cases (`seed=42`)

| Case | Condition | Image | True | MP `(m, c)` | E1 Pred | E3 Pred | E5-v2 Pred (`w_geo`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Clean (Rare Class) | `clean` | `test_0281_aligned.jpg` | Disgust | (0, 0.00) | ✗ Neutral (79%) | ✓ Disgust (64%) | ✓ Disgust (86%, w=0.00) |
| Clean (E5-v2 Win) | `clean` | `test_0056_aligned.jpg` | Happiness | (1, 0.58) | ✗ Sadness (67%) | ✗ Sadness (51%) | ✓ Happiness (94%, w=0.02) |
| Dark γ=3.5 #1 | `gamma3.5` | `test_0052_aligned.jpg` | Happiness | (1, 0.85) | ✗ Neutral (86%) | ✓ Happiness (79%) | ✓ Happiness (76%, w=0.09) |
| Dark γ=3.5 #2 | `gamma3.5` | `test_0057_aligned.jpg` | Anger | (1, 0.87) | ✗ Disgust (40%) | ✗ Disgust (69%) | ✓ Anger (91%, w=0.04) |
| Occl. Eyes | `occl_eyes` | `test_0056_aligned.jpg` | Happiness | (0, 0.00) | ✗ Sadness (38%) | ✓ Happiness (56%) | ✓ Happiness (47%, w=0.00) |
| Occl. Mouth (Failure) | `occl_mouth` | `test_0006_aligned.jpg` | Sadness | (1, 0.62) | ✗ Neutral (76%) | ✗ Neutral (74%) | ✗ Neutral (50%, w=0.62) |
