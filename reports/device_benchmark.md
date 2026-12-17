# Device benchmark — UG-DSF bundles

_2026-12-17T19:13:57+07:00 · Windows-10-10.0.26300-SP0 · Python 3.10.20 · torch 2.4.1+cpu_

Inputs: 40 RAF-DB test images (100×100 aligned) and 20 synthetic 640×480 frames with a 260 px face for the live-loop column. One image per call (batch 1), as in the live app. Median over all timed calls; p95 in the JSON.

| device | model | params (M) | forward ms | predict_image ms | live loop (crop) ms | images/s |
|---|---|---:|---:|---:|---:|---:|
| AMD Radeon RX 6700S · DirectML (`dml:0`, discrete) | E1 | 11.18 | 5.5 | 7.4 | 10.1 † | 134 |
| AMD Radeon RX 6700S · DirectML (`dml:0`, discrete) | E5 | 12.59 | 14.3 | 36.9 | 42.5 | 27 |
| AMD Radeon(TM) Graphics · DirectML (`dml:1`, integrated) | E1 | 11.18 | 7.1 | 8.9 | 11.8 † | 113 |
| AMD Radeon(TM) Graphics · DirectML (`dml:1`, integrated) | E5 | 12.59 | 15.6 | 38.0 | 43.6 | 26 |
| CPU (8 threads) (`cpu`, cpu) | E1 | 11.18 | 27.1 | 28.7 | 30.8 † | 35 |
| CPU (8 threads) (`cpu`, cpu) | E5 | 12.59 | 36.7 | 60.1 | 66.5 | 17 |

- **MediaPipe geometry alone (CPU)**: median **21.3 ms/img** (mean 21.0, p95 25.2). It is included in `predict_image` and `live loop` for gated models (E5, E3, E1_darkaug, E4_balanced, E6_*) and skipped for RGB-only models (E1).
- `forward` is the model only on a prepared 224×224 tensor — the number that says how much GPU work a frame really is (~5 ms for ResNet-18 on the RX 6700S).
- `live loop` = BlazeFace detection on the 640×480 frame → square crop → MediaPipe geometry + model → whatever the device does with the CNN. † RGB-only models (E1) have no crop step (crop uses the geometric extractor) → whole frame is fed directly, so the number is just transform + CNN on a 640×480 input.
