# HANDOFF: UG-DSF facial expression recognition (RAF-DB)

Written 2026-11-26 for the next agent (Hermes). It covers what was asked, what was built, what changed from the plan, how training works, results, and where every file lives.

Read with it:
- `.kiro/steering/project-context.md` (schema, venv, DirectML rules, commands)
- `AGENTS.md` (working rules)
- `TASKS.md` (checklist and notes)
- `reports/methodology_facts.md` (layer- and equation-level detail, read from the code)

---

## 1. What Darren first asked for

**Request 1, Phase 1 (build, do not train).** Build a publication-ready FER research repo on Windows 11 for the paper *Uncertainty-Gated Dual-Stream Fusion with Post-Hoc Confidence Calibration for RAF-DB*. A lighter model would run the sweeps afterwards. Required:
- Inspect the environment and dataset.
- Write steering docs: `project-context.md`, `AGENTS.md`, `TASKS.md`.
- Build modular code: MediaPipe extraction, models E1 to E6, trainer, resource governor, play/pause controller, evaluator, plotting.
- Pass a 2-batch smoke test on `torch-directml`.
- Hardware: ASUS Zephyrus G14 2022, Ryzen 9 6900HS, RX 6700S (8 GB VRAM), 40 GB RAM.

**Request 2, Phase 2 (run).**
- Read the docs and do not redesign anything.
- Run full MediaPipe extraction if the cache is missing.
- Train E1 to E6 with `--resume auto`, seed 42 first, then more seeds if time allowed. Darren's message said seeds **123 and 999**. See Section 3, deviation D1.
- Run `eval.py` after each run, with temperature scaling and stress tests.
- Log results in `TASKS.md`.
- Patch only real runtime bugs.
- Run `make_figures.py` at the end.
- **Ask before deleting checkpoints or changing hyperparameters.**

Later requests:
- Raise resource limits.
- Stop the training from stopping randomly.
- Skip the slow ConvNeXt run.
- Recap results.
- Gather methodology facts.
- Write this handoff.

---

## 2. Status (all training is stopped)

| Item | State |
|---|---|
| Clean MediaPipe cache | Done. 15,339 images, 93.1% detected, 5 min 20 s |
| Stress MediaPipe caches (5) | Done |
| E1, E2, E3, E4, E5 for seeds 42, 43, 44 | Done and evaluated (15 runs) |
| E1b MobileNetV3, seed 42 | Done and evaluated |
| E6 x 4 (UG-DSF and ResNet-18, 10% and 20% label noise), seed 42 | Done and evaluated |
| E1c ConvNeXt-T, seed 42 | **Skipped** at epoch 11 of 30 (too slow). Checkpoint kept |
| Figures and tables | Built from 20 runs |
| Windows task `josjis_fer_seed42_rest` | **Disabled** |
| Training processes | None running |

---

## 3. Changes from the original plan

No hyperparameters were changed during Phase 2. Each item below is either a Phase 1 build decision or a Phase 2 run-ops change.

| # | What | Planned | Actually done | Why |
|---|---|---|---|---|
| D1 | Extra seeds | 123 and 999 (Darren's Phase 2 message) | **43 and 44** | `TASKS.md` from Phase 1 listed 43 and 44, and Phase 2 followed it. Nobody flagged the mismatch until now. If 123 and 999 are required, run them. |
| D2 | Python | "3.10 recommended" | Python 3.10.20 venv made with `uv` | `torch-directml` needs 3.10 |
| D3 | `det_conf` (c) | Detection confidence from FaceLandmarker | BlazeFace short-range score on the same padded image, floored at 0.2 when a face is found | FaceLandmarker gives no score |
| D4 | MediaPipe input | 20% border pad | 20% reflect pad, **plus bicubic upscale to 256x256** | Better detection on 100x100 crops (93.8% on 192 test images) |
| D5 | Optimizer | AdamW | `DMLSafeAdamW` (`src/optim.py`), same math, hand-written | torch AdamW falls back to CPU on DirectML |
| D6 | Geometry MLP | "66 -> 256 -> 256 -> 7" | `Linear(66,256)` -> one residual block (LN, GELU, Dropout, Linear 256->256) -> LN, GELU, Dropout -> `Linear(256,7)` | Phase 1 build choice |
| D7 | E2 settings | Not specified | 60 epochs, lr 1e-3, weight decay 0.01 | Phase 1 build choice for a tiny MLP |
| D8 | Extra baselines | E1 to E6 | Also E1b (MobileNetV3), E1c (ConvNeXt-T), and E6 for ResNet-18 as well as UG-DSF | The spec's optional backbone flag and the noise comparison |
| D9 | Modality dropout | 15% geometry drop, 15% RGB degrade | Same rates, **mutually exclusive** (one draw per sample) | Phase 1 build choice |
| D10 | Label noise | 10% and 20% symmetric | Symmetric. RNG is `split_seed + 1000`, so **the same labels flip in every seed** | Phase 1 build choice |
| D11 | Resource limits | cpu 70/85, ram 75/85, vram 5.5/6.5 GB | **cpu 90/95, ram 85/92, vram 7.0/7.8 GB** in `configs/resources.yaml` | Darren asked for more GPU and CPU use |
| D12 | Run orchestration | One `train.py` at a time | PowerShell chain scripts plus a Windows Task Scheduler task | Kiro-launched processes die when Kiro restarts. A Windows restart at 3:15 AM on 2026-11-22 also stopped a run |
| D13 | E1c | 1 run | Skipped at epoch 11 | About 5 img/s and 26 to 36 min per epoch, about 13 h in total. Darren chose to drop it |
| D14 | Smoke run | Ignore in results | `runs/smoke_ug_dsf_s42/eval.json` renamed to `eval.json.bak` | Keeps it out of the tables. The PNGs named `*_smoke_*` in `reports/figures` are stale |
| D15 | Checkpoints | Keep all | Nothing deleted | Darren's rule |

---

## 4. Dataset and split

| Item | Value |
|---|---|
| Root | `C:\Users\darre\Documents\josjis\dataset` |
| CSVs | `train_labels.csv` (12,271 rows), `test_labels.csv` (3,068 rows), columns `image,label` |
| Labels | 1 to 7 in the CSV. Internal `y = label - 1` |
| Classes (1 to 7) | Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral |
| Images | `DATASET/<train|test>/<label>/<image>`, 100x100 RGB aligned crops |
| Train counts | 1290, 281, 717, 4772, 1982, 705, 2524 |
| Test counts | 329, 74, 160, 1185, 478, 162, 680 |
| Split | sklearn `train_test_split`, 10% val, stratified, `random_state=42`. **Same split for every seed.** Train 11,043, val 1,228 |
| Test | Used only by `eval.py` |

---

## 5. Preprocessing and normalization

### 5.1 Geometry features (offline, once)
`scripts/extract_mediapipe.py` -> `src/mp_features.py::MediaPipeExtractor` -> `cache/rafdb_mediapipe.parquet`.

1. Reflect-pad the RGB image by 20% (`BORDER_REFLECT_101`), giving 140x140. Upscale it bicubic to 256x256. This is for MediaPipe only. The CNN never sees it.
2. Run FaceLandmarker (IMAGE mode, 1 face, min detection and presence confidence 0.2, blendshapes on).
3. Keep 52 blendshape scores, clipped to [0,1], with no other scaling.
4. Compute 14 ratios from 478 landmarks, mostly divided by inter-ocular distance (landmarks 33 and 263). They cover EAR for both eyes, MAR, brow-to-eye heights, inner brow heights, mouth corner elevation, mouth width, nose to chin, brow gap, outer lip opening, and nose to upper lip.
5. Set `m` (found or not) and `c` (BlazeFace score, floored at 0.2).
6. No face: all 66 values 0, `m = 0`, `c = 0`.

Stress caches are re-extracted from the degraded test images: `cache/stress/rafdb_mediapipe_<cond>.parquet`.

### 5.2 Standardization
- **Ratios only:** z-score of the 14 ratios, `(x - mean) / (std + 1e-6)`. Fitted on **detected train-split rows only**. Saved per run in `runs/<run>/scaler.json`.
- **Blendshapes:** not standardized.
- **Order:** the vector is zeroed when `m = 0`, after scaling.

### 5.3 Image normalization
ToTensor ([0,1]), then ImageNet mean `[0.485,0.456,0.406]` and std `[0.229,0.224,0.225]`.

### 5.4 Training augmentation (in order)
1. Synchronized horizontal flip, p 0.5. The image flips, and the features flip too through `FEAT_MIRROR`, which swaps every Left/Right pair.
2. UG-DSF only, one draw: 15% set `m = 0` (geometry zeroed). Another 15% `degrade_rgb`: gamma in U(2.5, 4.0), then Gaussian blur with kernel 5, 7 or 9.
3. Resize to 224x224.
4. RandomAffine: ±10°, translate 5%, scale 0.95 to 1.05.
5. ColorJitter(0.3, 0.3, 0.3, 0.05).
6. RandomGamma 0.7 to 1.5, p 0.3.
7. ToTensor and Normalize.
8. RandomErasing p 0.25, scale 0.02 to 0.15.

Val and test use only Resize, ToTensor and Normalize.

---

## 6. Models (training types)

| Run | Config | Model | Inputs | Params |
|---|---|---|---|---|
| E1 | `e1_resnet18_rgb.yaml` | ResNet-18 ImageNet, pool -> Dropout 0.2 -> Linear(512,7) | Image | 11.18M |
| E1b | `e1_mobilenetv3_rgb.yaml` | MobileNetV3-Large ImageNet | Image | 2.98M |
| E1c | `e1_convnext_tiny_rgb.yaml` | ConvNeXt-Tiny ImageNet (skipped) | Image | n/a |
| E2 | `e2_mp_mlp.yaml` | GeoMLP -> Linear(256,7), no pretraining | 66 features | 0.09M |
| E3 | `e3_mod_resnet18_rgb.yaml` | ResNet-18 + MSDF+CA after layer3 and layer4 -> Dropout -> Linear(512,256) -> LN -> GELU -> Linear(256,7) | Image | 12.31M |
| E4 | `e4_concat_fusion.yaml` | E3 stream + GeoMLP, `cat` to 512 -> Dropout -> Linear(512,7) | Both | 12.39M |
| E5 | `e5_ug_dsf.yaml` | UG-DSF (below) + modality dropout | Both | 12.40M |
| E6 | `e6_ug_dsf_noise10/20.yaml`, `e6_resnet18_noise10/20.yaml` | E5 or E1 with 10% or 20% symmetric train-label noise | | |

**MSDF block:** 1x1 reduce to c/4 -> three parallel 3x3 dilated convolutions (d = 1, 2, 3) -> concatenate 4 x c/4 -> 1x1 back to c -> residual with a zero-initialized `gamma` -> Coordinate Attention (reduction 32).

**UG-DSF:**

```
h_rgb = ModResNet18(img)              (B,256)
h_geo = GeoMLP(geo)                   (B,256)
s_rgb = clamp(Linear(256,1)(h_rgb), -3, 3)
s_geo = clamp(Linear(256,1)(h_geo), -3, 3)
a_rgb = exp(-s_rgb)
a_geo = m * c * exp(-s_geo)
w_rgb = a_rgb / (a_rgb + a_geo + 1e-6)
w_geo = a_geo / (a_rgb + a_geo + 1e-6)
h = w_rgb*h_rgb + w_geo*h_geo
z_fused = Linear(Dropout(LN(h)))
z_rgb = Linear(256,7)(h_rgb)
z_geo = Linear(256,7)(h_geo)
```

---

## 7. Training method

| Setting | Value |
|---|---|
| Loss (all) | Cross-entropy with label smoothing 0.05, inverse-sqrt class weights (`w_c ∝ n_c^-0.5`, sample-weighted mean = 1) |
| Extra UG-DSF loss | `+0.3 * mean[0.5 e^{-s_rgb} CE(z_rgb) + 0.5 s_rgb] + 0.3 * mean[m (0.5 e^{-s_geo} CE(z_geo) + 0.5 s_geo)]` |
| Optimizer | AdamW (`DMLSafeAdamW`), betas 0.9 and 0.999, eps 1e-8 |
| LR | 3e-4 for heads and new blocks. Pretrained backbone (stem, layer1 to layer4) x0.33. E2: 1e-3 |
| Weight decay | 0.05 (E2: 0.01), applied to all parameters |
| Schedule | Per step: 1 epoch linear warm-up, then cosine to 0 |
| Grad clip | Global norm 5.0 |
| Batch | 32 |
| Steps per epoch | 346 (345 of 32 plus one of 3) |
| Epochs | 30 (E2: 60) |
| Steps per run | 10,380 (E2: 20,760) |
| Precision | FP32. No AMP. `pin_memory=False` |
| Device | DirectML `privateuseone:0`, RX 6700S (the iGPU is never used) |
| DataLoader | 4 workers, persistent. Falls back to 0 if spawn fails |
| Checkpoints | `ckpt.pt` (atomic, every epoch end, pause and stop, CPU tensors) for resume. `best.pt` saved on best **val macro-F1** |
| Evaluation | `eval.py` loads `best.pt`. Fits one temperature T on val (L-BFGS on log T, NLL). Reports test: acc, macro-F1, per-class recall, 15-bin ECE, NLL, Brier, latency, MediaPipe fail rate. Covers clean plus 5 stress conditions |
| Stress | Gamma 2.5, 3.5 and 0.4 on the raw uint8 image. Black box over the eyes (0.80 x 0.25, center y 0.42). Black box over the mouth (0.50 x 0.40, center y 0.78). Each box covers 20% of the area |
| Table spread | `±` = sample std (ddof 1) over 3 seeds |

**Resource governor** (`src/governor.py`, `configs/resources.yaml`):
- Polls every 2 s.
- **TURBO:** below the soft limits. No sleep, full batch.
- **BALANCED / THROTTLED:** sleeps 0.03 to 0.30 s between batches and may split a batch into chunks of 16 or 8.
- **COOLDOWN:** triggered by going over a hard limit or by an out-of-memory error. It waits 5 s and halves the chunk size.
- Loss and gradients match the full batch. **BatchNorm statistics do not:** they are per chunk.
- The `chunk` column in `metrics.csv` shows when this happened.

---

## 8. Training speed (RX 6700S, DirectML)

| Run | Speed | Time per run |
|---|---|---|
| E1 ResNet-18 | 110 to 170 img/s | 30 to 43 min |
| E2 Geo MLP (60 epochs) | about 260 img/s | 32 to 41 min |
| E3 Mod ResNet | | 37 min (115 min on the run with a long pause) |
| E4 Concat | | 38 to 50 min |
| E5 UG-DSF | 78 to 111 img/s | 44 to 61 min |
| E6 (each) | | 34 to 51 min |
| E1b MobileNetV3 | | 53 min |
| E1c ConvNeXt-T | about 5 to 7 img/s | 26 to 36 min **per epoch**, about 13 h for 30 epochs |

Run time is the sum of `epoch_time_s`. Add about 1 to 1.5 min of eval per run. The CPU is busy at 60 to 85% because the CPU workers do the image augmentation. The GPU does run the model. VRAM use is about 3.3 GB for ResNet runs and about 5.5 GB for ConvNeXt.

---

## 9. Results (test, after temperature scaling)

| Run | Seeds | Acc % | Macro-F1 % | ECE post % |
|---|---|---|---|---|
| E1 ResNet-18 | 3 | 86.00 ± 0.24 | 78.67 ± 0.08 | 1.82 |
| E1b MobileNetV3 | 1 | 81.98 | 74.10 | 1.63 |
| E2 Geo MLP | 3 | 66.35 ± 0.24 | 56.47 ± 0.41 | 2.42 |
| E3 Mod ResNet | 3 | 84.98 ± 0.15 | 77.46 ± 0.49 | 4.09 |
| E4 Concat | 3 | 65.90 ± 0.80 | 55.49 ± 1.37 | 2.61 |
| **E5 UG-DSF** | 3 | 85.14 ± 0.30 | 77.38 ± 0.84 | 5.00 |
| E6 ResNet 10% noise | 1 | 80.57 | 72.00 | 2.25 |
| E6 ResNet 20% noise | 1 | 74.19 | 65.37 | 3.16 |
| E6 UG-DSF 10% noise | 1 | 81.39 | 71.88 | 3.87 |
| E6 UG-DSF 20% noise | 1 | 79.69 | 70.81 | 2.94 |

Stress macro-F1 (3-seed mean):

| Condition | E1 | E3 | E5 |
|---|---|---|---|
| gamma 3.5 | 69.77 | 68.66 | **73.26** |
| gamma 2.5 | 74.73 | 73.40 | 75.25 |
| gamma 0.4 | 76.69 | 76.53 | 76.62 |
| Eyes occluded | 60.00 | 61.40 | 59.16 |
| Mouth occluded | 59.98 | 60.70 | 59.94 |

Full tables: `reports/results_table.md` and `reports/stress_table.md`.

---

## 10. Known problems to work on next

1. **E4 ignores the image.**
   - On E4 s42 val: normal 64.0%, geometry zeroed 20.3%, image zeroed 63.1%.
   - The code concatenates correctly, so the cause is unknown.
   - Suspects: the image stream gets no useful gradient in E4, or the geometry branch learns faster and takes over.
   - Test it by checking gradient norms into `rgb`, or by adding modality dropout to E4.
2. **E5 also leans on the image, and the gate barely adapts.**
   - On E5 s42 val: geometry zeroed 84.6% (normal 84.9%), image zeroed 55.5%.
   - Mean `w_geo` is 0.114 on clean test and 0.125 at gamma 3.5.
3. **The dark-image gain may be unfair.** E5 trained with darkened images, but E1 and E3 did not. A control is needed: E1 and E3 with the same `degrade_rgb` augmentation.
4. **Overfitting.**
   - E5 ends with train loss about 0.10 and val NLL about 0.53. Val NLL is lowest at epoch 9 to 16.
   - The E6 runs peak at epoch 5 to 9. `best.pt` (best val macro-F1) limits the damage.
5. **E5 calibration is the worst.** Post-TS ECE is 5.0%, against 1.8% for E1.
6. **Rare classes are weak.** Fear recall is about 55% and Disgust about 61% in all models.
7. **Single seed** for E1b and E6. Seeds 123 and 999 were never run (D1).
8. Do not report E1c.

Ideas not yet done: ablations (no gate, no modality dropout, no auxiliary loss), per-class temperature, early stopping or weight averaging, mixup, larger input, a face-pretrained backbone. **Ask Darren before changing hyperparameters or deleting checkpoints.**

---

## 11. Folder map

| What | Path |
|---|---|
| Repo root | `C:\Users\darre\.kiro\crew\workspace\josjis_fer` |
| Dataset | `C:\Users\darre\Documents\josjis\dataset` |
| Python | `C:\Users\darre\.kiro\crew\workspace\josjis_fer\.venv\Scripts\python.exe` (3.10.20) |
| Configs | `...\josjis_fer\configs\` (`base.yaml`, `resources.yaml`, one YAML per run) |
| Code | `...\josjis_fer\src\` (data, models, losses, optim, metrics, trainer, governor, controller, mp_features, stress, device, checkpoint) |
| Entry points | `train.py`, `eval.py`, `control.py`, `scripts\extract_mediapipe.py`, `scripts\make_figures.py`, `scripts\smoke_test.py` |
| Chain scripts | `scripts\run_seed42.ps1`, `scripts\run_seed42_rest.ps1`, `scripts\run_seeds_43_44.ps1` |
| Feature caches | `...\josjis_fer\cache\rafdb_mediapipe.parquet`, `...\cache\stress\rafdb_mediapipe_<cond>.parquet` |
| Model assets | `...\josjis_fer\assets\` (`face_landmarker.task`, `blaze_face_short_range.tflite`) |
| **Training runs** | `...\josjis_fer\runs\<exp>_s<seed>\` |
| Inside each run | `best.pt`, `ckpt.pt`, `metrics.csv`, `metrics.jsonl`, `eval.json`, `preds_<cond>.npz`, `scaler.json`, `config.json`, `split_keys.json`, `DONE` |
| Run logs | `...\josjis_fer\runs\logs\<exp>_s<seed>.log` and `_eval.log` |
| Chain logs | `runs\chain_seed42.log`, `runs\chain_seed42_rest.log`, `runs\chain_seeds.log` |
| Live control and status | `...\josjis_fer\runtime\control.json`, `runtime\status.json` |
| Reports | `...\josjis_fer\reports\results_table.md/.tex`, `stress_table.md`, `figures\*.png`, `methodology_facts.md` |
| Windows task | `josjis_fer_seed42_rest` (disabled, runs `scripts\run_seeds_43_44.ps1` at logon) |

Run folders:
- `e1_resnet18_rgb_s42/43/44`
- `e2_mp_mlp_s42/43/44`
- `e3_mod_resnet18_rgb_s42/43/44`
- `e4_concat_fusion_s42/43/44`
- `e5_ug_dsf_s42/43/44`
- `e1_mobilenetv3_rgb_s42`
- `e1_convnext_tiny_rgb_s42` (incomplete)
- `e6_ug_dsf_noise10_s42`, `e6_ug_dsf_noise20_s42`
- `e6_resnet18_noise10_s42`, `e6_resnet18_noise20_s42`
- `smoke_ug_dsf_s42` (test only)

---

## 12. How to add and run a new experiment

```powershell
cd C:\Users\darre\.kiro\crew\workspace\josjis_fer
$py = ".\.venv\Scripts\python.exe"
# 1. new config that inherits (never edit base.yaml for one run)
#    configs\e7_my_idea.yaml:
#      inherit: e5_ug_dsf.yaml
#      exp_name: e7_my_idea
#      train: { epochs: 20 }
# 2. train (exit 0 = done, 3 = stopped -> rerun with --resume auto)
& $py train.py --config configs\e7_my_idea.yaml --seed 42 --plain --resume auto
# 3. evaluate (clean + 5 stress conditions)
& $py eval.py --run runs\e7_my_idea_s42
# 4. rebuild tables and figures (averages all seeds per exp_name)
& $py scripts\make_figures.py
# one-off overrides without a new file
& $py train.py --config configs\e5_ug_dsf.yaml --seed 123 --plain --set train.epochs=20
# after any code change: must end with "=== 0 failure(s) ==="
& $py scripts\smoke_test.py
# live control from another terminal
& $py control.py pause ; & $py control.py resume ; & $py control.py status
```

Rules:
- One training run at a time (one 8 GB GPU).
- Never `pip install` into another Python. Never upgrade torch, torch-directml or sympy.
- Do not change `data.split_seed` or `data.val_fraction`.
- For long chains, use Windows Task Scheduler (copy `scripts\run_seeds_43_44.ps1`). A process started from an agent's shell can die when the agent restarts.
- `control.py stop` inside a chain is counted as a failure and retried. To end a chain, stop the scheduled task and the `train.py` process instead.
- Turn off Windows sleep while training.
- Ask Darren before deleting checkpoints or changing hyperparameters.
