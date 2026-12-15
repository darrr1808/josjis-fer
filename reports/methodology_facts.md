# Methodology facts (read from the code, not from memory)

Repo: `C:\Users\darre\.kiro\crew\workspace\josjis_fer`. Files read: `src/models.py`, `src/losses.py`, `src/data.py`, `src/mp_features.py`, `src/stress.py`, `src/optim.py`, `src/metrics.py`, `src/trainer.py`, `eval.py`, `configs/*.yaml`, `scripts/make_figures.py`. Anything I did not verify is marked **unsure**.

Notation: B = batch size (32), K = 7 classes, h = 256 hidden size.

---

## 1. Pipeline overview

### 1.1 One training sample, end to end

| # | Stage | Code | Shape / content |
|---|---|---|---|
| 0 | Offline MediaPipe (once, before training) | `scripts/extract_mediapipe.py` -> `src/mp_features.py::MediaPipeExtractor` | `cache/rafdb_mediapipe.parquet`, key `"<split>/<image>"`: `blendshapes` (52), `geo_ratios` (14), `detected_mask`, `det_conf` |
| 1 | Read image | `RafDataset.__getitem__` (`src/data.py`) | `cv2.imread` -> RGB, uint8, (100,100,3) |
| 2 | Look up cached features | `attach_features` | raw vector (66) = 52 blendshapes + 14 ratios, plus `m` and `c` |
| 3 | Synchronized flip (p = 0.5) | `__getitem__` | image `[:, ::-1]`; vector `raw[FEAT_MIRROR]` (left/right swap) |
| 4 | Modality dropout (UG-DSF only) | `__getitem__` | one draw r: r < 0.15 -> `m = 0`; 0.15 <= r < 0.30 -> `degrade_rgb(img)`; else none |
| 5 | Geometry vector | `__getitem__` | blendshapes unchanged; 14 ratios -> `GeoScaler.transform`; if `m == 0` the whole 66-vector is set to 0 |
| 6 | Image transform | `build_transforms(train=True)` | Resize 224 -> RandomAffine -> ColorJitter -> RandomGamma -> ToTensor -> ImageNet Normalize -> RandomErasing. Output (3,224,224) |
| 7 | Batch | default DataLoader collate | `img` (B,3,224,224), `geo` (B,66), `m` (B), `c` (B), `y` (B) |
| 8 | RGB stream | `ModResNet18` | `h_rgb` (B,256) |
| 9 | Geometry stream | `GeoMLP` | `h_geo` (B,256) |
| 10 | Aux heads and uncertainty | `UGDSF.forward` | `z_rgb`, `z_geo` (B,7); `s_rgb`, `s_geo` (B,1) |
| 11 | Gate and fusion | `UGDSF.forward` | `w_rgb`, `w_geo` (B,1); `h` (B,256) |
| 12 | Fused classifier | `UGDSF.cls` | `z_fused` (B,7) |
| 13 | Loss | `FERLoss.__call__` (`src/losses.py`) | scalar |
| 14 | Step | `Trainer._train_batch` (`src/trainer.py`) | grad clip 5.0, AdamW, scheduler step |

### 1.2 Parallel or sequential? Offline or on the fly?
- **Geometry features are precomputed offline.** MediaPipe never runs during training or evaluation. Training reads the parquet cache.
- **The two streams are independent computation graphs, but they run one after the other** in `UGDSF.forward`: `h_rgb = self.rgb(img)`, then `h_geo = self.geo(geo)`. There are no separate device streams.
- The two graphs meet only at the gate.
- Validation and test use the same cache. Stress conditions use separate caches re-extracted from the degraded images: `cache/stress/rafdb_mediapipe_<cond>.parquet`.

---

## 2. RGB stream (`ModResNet18`, used in E3, E4, E5)

### 2.1 Backbone and what is modified
torchvision ResNet-18, `IMAGENET1K_V1` weights (`pretrained: true`). Original `fc` is removed. **Unmodified:** stem, `layer1`, `layer2`, `layer3`, `layer4`.
**Added:** `msdf3` after `layer3`, `msdf4` after `layer4`, and a new projection head.

| Point | Tensor (input 224) |
|---|---|
| stem (conv1 s2, BN, ReLU, maxpool) | (B,64,56,56) |
| layer1 | (B,64,56,56) |
| layer2 | (B,128,28,28) |
| layer3 -> **msdf3** | (B,256,14,14) |
| layer4 -> **msdf4** | (B,512,7,7) |
| global average pool | (B,512) |
| proj | (B,256) |

### 2.2 What "multi-scale" means here
**Multi-scale means receptive field, not resolution.** Inside each MSDF block, three parallel 3x3 convolutions with dilation 1, 2 and 3 run on one reduced feature map.
- Features are not taken from several resolutions.
- There is no FPN or cross-stage fusion.
- Each block refines its own stage in place, at 14x14 and at 7x7.

```python
class MSDFusion(nn.Module):           # c = 256 (stage 3) or 512 (stage 4)
    def __init__(self, c):
        r = c // 4                    # 64 or 128
        self.reduce   = Sequential(Conv2d(c, r, 1, bias=False), BatchNorm2d(r), ReLU())
        self.branches = ModuleList([Sequential(Conv2d(r, r, 3, padding=d, dilation=d, bias=False),
                                               BatchNorm2d(r), ReLU()) for d in (1, 2, 3)])
        self.fuse  = Sequential(Conv2d(4 * r, c, 1, bias=False), BatchNorm2d(c))
        self.gamma = nn.Parameter(torch.zeros(1))      # zero-init residual scale
        self.ca    = CoordAttention(c)
    def forward(self, x):
        z = self.reduce(x)                                         # (B, r, H, W)
        z = torch.cat([z] + [b(z) for b in self.branches], 1)      # (B, 4r, H, W); branches are PARALLEL on z
        return self.ca(x + self.gamma * self.fuse(z))              # residual, then CA
```

Because `gamma` starts at 0, each block starts as identity plus CA. Note that CA is applied to the sum, so it is also on the identity path.

### 2.3 Coordinate Attention
Inserted inside each MSDF block, **after the residual sum**. So it sits after `layer3` (c = 256, 14x14) and after `layer4` (c = 512, 7x7). **Reduction ratio 32**: `mid = max(8, c // 32)` = 8 for c = 256 and 16 for c = 512.

```python
class CoordAttention(nn.Module):
    def __init__(self, c, reduction=32):
        mid = max(8, c // reduction)
        self.conv1 = Conv2d(c, mid, 1, bias=False); self.bn1 = BatchNorm2d(mid)
        self.act = Hardswish(); self.conv_h = Conv2d(mid, c, 1); self.conv_w = Conv2d(mid, c, 1)
    def forward(self, x):                                            # (n,c,h,w)
        xh = x.mean(dim=3, keepdim=True)                             # (n,c,h,1)
        xw = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)         # (n,c,w,1)
        y  = self.act(self.bn1(self.conv1(torch.cat([xh, xw], dim=2))))   # (n,mid,h+w,1)
        yh, yw = torch.split(y, [h, w], dim=2)
        ah = torch.sigmoid(self.conv_h(yh))                          # (n,c,h,1)
        aw = torch.sigmoid(self.conv_w(yw.permute(0, 1, 3, 2)))      # (n,c,1,w)
        return x * ah * aw
```

### 2.4 Feature map to logits
`adaptive_avg_pool2d(x, 1)` -> flatten (B,512) -> `proj` = `Dropout(0.2)` -> `Linear(512,256)` -> `LayerNorm(256)` -> `GELU` -> `h_rgb` (B,256).
- **E3:** `Linear(256,7)`.
- **E5 aux head:** `head_rgb = Linear(256,7)` -> `z_rgb`.
- **E1 (not modified):** pooled 512 -> `Dropout(0.2)` -> `Linear(512,7)`, no hidden layer.

---

## 3. Geometric stream (`GeoMLP`)

### 3.1 MediaPipe task and outputs
- **Task:** `mediapipe.tasks.python.vision.FaceLandmarker`, IMAGE mode, `num_faces=1`, `min_face_detection_confidence=0.2`, `min_face_presence_confidence=0.2`, `output_face_blendshapes=True`. Model file `face_landmarker.task` (float16).
- **Version:** `project-context.md` records mediapipe 1.2.3. **Unsure:** I did not re-run `pip show` this turn.
- **Input to MediaPipe only:** a 20% reflect border (`cv2.copyMakeBorder`, `BORDER_REFLECT_101`, 20 px on each side of the 100x100 image, giving 140x140), then bicubic upscale to 256x256. The image the CNN sees is not changed.
- **Outputs used:** both. The 52 blendshape scores, and 14 ratios computed from the 478 landmarks.
- **Blendshapes:** `np.clip(score, 0, 1)`. **No other normalization.** Index 0 (`_neutral`) is included.
- **14 ratios** (`GEO_NAMES`): `ear_right, ear_left, mar, brow_eye_right, brow_eye_left, brow_inner_right, brow_inner_left, mouth_corner_elev_right, mouth_corner_elev_left, mouth_width, nose_chin, brow_gap, lip_open_outer, nose_upperlip`. Landmarks are 2D pixel (x, y). Most distances are divided by inter-ocular distance (`iod` = distance between the two outer eye corners, indices 33 and 263). EAR is divided by eye width. MAR is `d(13,14) / d(61,291)`.
- **Standardization:** the 14 ratios only, with `(x - mean) / (std + 1e-6)`. Mean and std come from **detected train-split rows only** (`GeoScaler.fit`). Saved to `runs/<run>/scaler.json`. The 52 blendshapes are not standardized.
- **Mirror map:** `FEAT_MIRROR` swaps every `*Left`/`*Right` pair. This includes `jawLeft/jawRight`, `mouthLeft/mouthRight` and `eyeLookIn/Out`. It also swaps the `_left/_right` ratios.
- **`c` (confidence):** FaceLandmarker gives no score. So `c` = BlazeFace short-range score on the same padded image, floored at 0.2 when the landmarker found a face. Undetected: `c = 0`.

### 3.2 When detection fails
**Zero-vector.** Features are all 0, `m = 0`, `c = 0`. No skip, no imputation, no previous-frame copy (images, not video). In the dataset, `geo[:] = 0` whenever `m == 0`, **after** standardization. Overall detection: 93.1% (train 93.2%, test 93.0%). In training, MediaPipe fail rate on the 90% train split is 6.8%.

### 3.3 MLP architecture
Input 66, hidden 256, dropout 0.2.

```python
class GeoMLP(nn.Module):
    inp   = Linear(66, 256)
    block = ResBlock(256)   # x + Linear(256,256)( Dropout( GELU( LayerNorm(x) ) ) )
    out   = Sequential(LayerNorm(256), GELU(), Dropout(0.2))
    forward: out(block(inp(g)))     # (B,66) -> (B,256)
```

Head: `Linear(256,7)` (E2 and E5 aux). **One residual block, not two 256 layers.** If the paper says "66 -> 256 -> 256 -> 7", that is a simplification.

---

## 4. Uncertainty gate (`UGDSF`)

### 4.1 Uncertainty quantity
**A learned head per stream. Not entropy, not max-probability, not MC-dropout.** Each is a log-variance:

```python
self.logvar_rgb = nn.Linear(h, 1)    # input h_rgb
self.logvar_geo = nn.Linear(h, 1)    # input h_geo
s_rgb = clamp(self.logvar_rgb(h_rgb), -3, 3)     # (B,1)
s_geo = clamp(self.logvar_geo(h_geo), -3, 3)     # (B,1)
```

`torch.clamp` has zero gradient outside [-3, 3].

### 4.2 Fusion equations (as coded)

```
alpha_rgb = exp(-s_rgb)
alpha_geo = m * c * exp(-s_geo)
w_rgb = alpha_rgb / (alpha_rgb + alpha_geo + 1e-6)
w_geo = alpha_geo / (alpha_rgb + alpha_geo + 1e-6)
h     = w_rgb * h_rgb + w_geo * h_geo              # (B,256)
z_fused = Linear( Dropout( LayerNorm(h) ) )         # (B,7)
```

- **The fusion is on features, not logits or probabilities.** There is no softmax and no temperature inside the gate.
- `w_rgb + w_geo` is not exactly 1 because of `1e-6`.
- When `m = 0`, `alpha_geo = 0`, so `w_geo = 0` and `w_rgb ~ 1`.
- `m` and `c` are inputs, not learned.
- Classifier: `cls = Sequential(LayerNorm(256), Dropout(0.2), Linear(256,7))`.

### 4.3 Training, parameters, regularization
- **End to end.** The gate is differentiable and trained with the classification loss and the auxiliary terms. It is not fixed or heuristic.
- **Learnable parameters in the gate: only the two `Linear(256,1)` heads (257 each).** There is no gate network, temperature or bias beyond that.
- **Regularization on the weights:** none directly. The `0.5 * s` terms in the loss penalize large `s` (low confidence). `exp(-s)` divides the per-stream CE. The clamp bounds `s`.

### 4.4 Gate behavior I measured (seed 42, test, mean `w_geo`)

| Condition | mean `w_geo` |
|---|---|
| clean | 0.114 (seed 43: 0.105, seed 44: 0.103) |
| gamma 0.4 | 0.114 |
| gamma 2.5 | 0.123 |
| gamma 3.5 | 0.125 |
| eyes occluded | 0.136 |
| mouth occluded | 0.106 |

**`w_geo` rises only from 0.114 to 0.125 under very dark input.** This is a weak adaptive-gating result. Do not claim the gate "strongly shifts to geometry in the dark" without more evidence.

### 4.5 Stream use, measured on val (E5 seed 42, best.pt)

| Input change | Val acc |
|---|---|
| normal | 0.849 |
| geometry zeroed | 0.846 |
| image zeroed | 0.555 |

E5 relies mostly on the RGB stream.

---

## 5. Training setup

### 5.1 Loss
Per sample i, with `p = softmax(z)`, K = 7, `eps = 0.05`:

```
CE_LS_i  = (1 - eps) * ( -log p_{y_i} )  +  eps * ( -mean_k log p_k )     # uniform smoothing over all 7 classes
L_main   = sum_i w_{y_i} * CE_LS_i  /  sum_i w_{y_i}                       # class-weighted mean over the FULL batch
L_rgb    = (1/B) * sum_i [ 0.5 * exp(-s_rgb_i) * CE(z_rgb_i, y_i) + 0.5 * s_rgb_i ]
L_geo    = (1/B) * sum_i m_i * [ 0.5 * exp(-s_geo_i) * CE(z_geo_i, y_i) + 0.5 * s_geo_i ]
L        = L_main + 0.3 * L_rgb + 0.3 * L_geo                              # aux_weight = 0.3, UG-DSF only
```

- **Class weights** (`class_weights`): `w_c = n_c^(-1/2)`, rescaled so `sum_i w_{y_i} = N`. Computed from the train-split labels. For E6 these are the noisy labels.
- `L_rgb` and `L_geo` use no class weights and no label smoothing.
- E1, E2, E3 and E4 use `L_main` only.
- Micro-batch chunks use full-batch denominators, so summed gradients equal the full-batch gradient. BatchNorm statistics are per chunk.

### 5.2 Optimizer and schedule

| Setting | Value |
|---|---|
| Optimizer | AdamW, betas (0.9, 0.999), eps 1e-8, decoupled weight decay |
| Implementation | `DMLSafeAdamW` (hand-written, same math as torch AdamW) because the run used DirectML |
| LR | 3e-4 (E2: 1e-3) |
| Backbone LR | x0.33 = 9.9e-5 for stem and `layer1` to `layer4` only. MSDF, CA, `proj`, heads and the geometry MLP use the full LR |
| Weight decay | 0.05 (E2: 0.01). Applied to all parameters, including norms and biases |
| Schedule | per step. Linear warm-up for 1 epoch (346 steps), then cosine to 0 |
| Grad clip | global norm 5.0 |
| Batch size | 32. 346 steps per epoch (345 of 32, one of 3) |
| Epochs | 30 for all CNN runs; 60 for E2 |
| Precision | FP32, no AMP |

**Caveat:** the resource governor can split a batch into micro-chunks of 16 or 8 (seen in the logs). BatchNorm statistics then come from 8 to 16 samples for that step. The per-epoch `chunk` column in `runs/<run>/metrics.csv` records this. **Unsure** how many epochs of each run were affected. I did not count them.

### 5.3 Data split
`sklearn.model_selection.train_test_split` on the 12,271 official train rows. `test_size=0.10`, **stratified by class**, `random_state = 42` (`data.split_seed`). **The split is the same for all seeds.** The seed changes only init, sampler order, augmentation and dropout. The result is 11,043 train and 1,228 val. Test (3,068) is not touched by training.

### 5.4 Seeds and run status
- **Seeds: 42, 43, 44.** `seed_everything` sets `random`, `numpy` and `torch` seeds. Deterministic kernels are not enforced. **Unsure** about bit-exact reproducibility (DirectML and DataLoader workers).
- **Complete (all 3 seeds): E1, E2, E3, E4, E5.** All seed-44 runs are finished and evaluated.
- **Seed 42 only, by design:** E1b (MobileNetV3), E6 x 4.
- **Not completed: E1c (ConvNeXt-T, seed 42).** Skipped, stopped at epoch 11 of 30 because it took ~36 min per epoch. Do not report it.

### 5.5 Training augmentation
Order, in `RafDataset.__getitem__` and `build_transforms`:
1. Synchronized horizontal flip, p = 0.5 (features mirrored too).
2. UG-DSF only, exclusive: 15% `m = 0`; 15% `degrade_rgb` = gamma in U(2.5, 4.0), then Gaussian blur with kernel in {5, 7, 9}, sigma auto.
3. `Resize(224,224)` (bilinear).
4. `RandomAffine(degrees=10, translate=(0.05,0.05), scale=(0.95,1.05))`.
5. `ColorJitter(0.3, 0.3, 0.3, 0.05)` (brightness, contrast, saturation, hue).
6. `RandomGamma(0.7 to 1.5, p=0.3)`.
7. `ToTensor`, `Normalize(ImageNet mean/std)`.
8. `RandomErasing(p=0.25, scale=(0.02, 0.15))`.

Val and test: Resize, ToTensor, Normalize only.

---

## 6. Calibration
- **Fitted on the validation split** (1,228 photos, clean images and clean features, clean labels). **Never on test.**
- **One scalar `T` per model**, applied to the final fused logits `z_fused`. Not per stream, not per class.
- `fit_temperature`: minimizes NLL = `F.cross_entropy(z / exp(log_T), y)` with L-BFGS on `log T` (lr 0.1, max_iter 200, strong-Wolfe).
- The same `T` is applied to every stress condition.
- Accuracy and macro-F1 do not change under scaling (the argmax is the same). Only ECE, NLL and Brier change.
- The best checkpoint is chosen on val macro-F1, and `T` is fitted on the same val split.

| Model | T (seed 42 / 43 / 44) |
|---|---|
| E1 | 1.013 / 1.041 / 1.000 |
| E2 | 1.024 / 1.050 / 0.964 |
| E3 | 1.130 / 1.128 / 1.147 |
| E4 | 0.938 / 0.920 / 0.925 |
| E5 | 1.171 / 1.184 / 1.199 |

---

## 7. Robustness tests

### 7.1 Low light and over-exposure
**Gamma on the raw 100x100 uint8 image, before resize and normalization** (`src/stress.py::_gamma`): `out = clip(255 * (x/255)^gamma)`.
- gamma = 2.5 and 3.5: darker.
- gamma = 0.4: brighter.
- Not brightness scaling.

MediaPipe is **re-run on the degraded image** for each condition. `m` and `c` therefore change.

### 7.2 Occlusion
Black (value 0) boxes on the 100x100 image, each 20% of the area:
- Eyes: width 0.80, height 0.25, centred at y = 0.42.
- Mouth: width 0.50, height 0.40, centred at y = 0.78.

### 7.3 Label noise (E6)
- **Symmetric.** Each **train-split** label is flipped with probability p (Bernoulli) to a uniformly random **different** class: `(y + randint(1, K)) % K`. p = 0.10 or 0.20.
- Applied only to training labels after the split. Val and test labels are clean.
- The noise RNG is `RandomState(split_seed + 1000)`, so **the same labels are flipped in every seed**.
- Run for E5 (UG-DSF) and E1 (ResNet-18) only, seed 42 only.

### 7.4 Which models
`eval.py` runs all 6 conditions (clean, gamma2.5, gamma3.5, gamma0.4, occl_eyes, occl_mouth) for **every** finished run. So E1 to E5, E1b and all E6 have the full stress results. Label noise is a training condition, not a test one.

---

## 8. E4 (concatenation)

### 8.1 How it concatenates
**Feature-level**, after each stream's projection:

```python
class ConcatFusion(nn.Module):
    rgb  = ModResNet18(...)     # same as E3/E5, outputs h_rgb (B,256) after Linear+LayerNorm+GELU
    geo  = GeoMLP(...)          # outputs h_geo (B,256)
    head = Sequential(Dropout(0.2), Linear(512, 7))
    forward: head( cat([rgb(img), geo(geo)], dim=1) )     # (B,512) -> (B,7)
```

There is no gate, no auxiliary loss and no modality dropout. `m` and `c` are ignored. The code reads correctly. I did not find a coding bug in the concatenation.

### 8.2 The suspected E2/E4 problem
- **E2 and E4 are not duplicate results.** They differ in parameters (0.09M vs 12.39M), final train loss (0.91 vs 1.11), temperature and test numbers (66.35 vs 65.90 acc).
- **E4 does not use the image stream.** Diagnostic on val, E4 seed 42, `best.pt`:

| Input change | Val acc | Val macro-F1 |
|---|---|---|
| normal | 0.640 | 0.538 |
| geometry zeroed | 0.203 | 0.053 |
| image zeroed | 0.631 | 0.525 |

- E4's train loss (1.11) is higher than E2's (0.91), even though E4 contains the same image network that reaches 85% in E3.
- **The cause is unsure.** I have not found it. The code path looks right. Next steps to find it: check `h_rgb` magnitude and gradients into `rgb` in E4, and try E4 with modality dropout.
- Do not publish E4 as a fair "standard concatenation" baseline until this is explained.

---

## 9. Evaluation

### 9.1 Metrics (custom code in `src/metrics.py`, plus scikit-learn)
- **Accuracy:** `mean(argmax(p) == y)`.
- **Macro-F1:** `sklearn.metrics.f1_score(average="macro", labels=0..6, zero_division=0)`.
- **ECE:** custom, **15 equal-width bins** over [0, 1], bins `(lo, hi]`, confidence = max softmax probability: `sum_bins (n_bin/N) * | acc_bin - conf_bin |`. Calibrated ECE uses `softmax(z / T)`.
- **NLL:** `-mean log p_y`. **Brier:** `mean_i sum_k (p_ik - onehot_ik)^2`, so it ranges 0 to 2.
- Per-class recall: `recall_score(average=None)`. Confusion matrix: `sklearn`.
- **Latency:** batch 1, 224x224, DirectML on the RX 6700S, 5 warm-up runs and 30 timed runs, with a CPU sync. It excludes preprocessing and MediaPipe.
- **Reported spread (`+-`):** sample standard deviation, `ddof=1`, n = 3 seeds (`scripts/make_figures.py`). NLL and Brier in the table are plain means.

### 9.2 Model selection
**Best validation macro-F1 epoch** (`best.pt`, saved when val macro-F1 is strictly higher than before). `eval.py` loads `best.pt` by default. It is not the last epoch and not best val accuracy. `ckpt.pt` is the last epoch, kept for resume only.

---

## Open items before writing
1. E4 does not use the image (Section 8.2). Cause unsure.
2. Adaptive-gating evidence is weak (Section 4.4).
3. Dark-image gains for E5 may come partly from its training-time darkening. E1 and E3 were not trained with it, and no control was run.
4. BatchNorm micro-chunk effect is unquantified (Section 5.2).
5. Reproducibility is not bit-exact (Section 5.4).
