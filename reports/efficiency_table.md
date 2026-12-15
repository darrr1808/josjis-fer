| Model | Params (M) | Train Speed (sps) | Train Time (min) | GPU Fwd (ms/img) | MP CPU (ms/img) | End-to-End (ms/img) | % Micro-Chunked |
|---|---|---|---|---|---|---|---|
| E1: ResNet-18 (RGB) | 11.18 | 149.1 ± 31.7 | 38.0 ± 7.2 | 4.65 | — | 4.65 | 2.22% |
| E1-darkaug: ResNet-18 (+15% dark/blur) | 11.18 | 145.4 ± 37.1 | 39.6 ± 9.6 | 4.24 | — | 4.24 | 4.61% |
| E1b: MobileNetV3-L (RGB) | 2.98 | 104.7 | 52.8 | 9.80 | — | 9.80 | 0.00% |
| E2: MediaPipe GeoMLP | 0.09 | 271.9 ± 70.0 | 42.5 ± 11.1 | 0.83 | 12.45 | 13.28 | 11.11% |
| E3: ModResNet-18 (RGB) | 12.31 | 106.1 ± 52.1 | 65.8 ± 42.6 | 7.81 | — | 7.81 | 2.22% |
| E4: Concat (naive, collapsed) | 12.39 | 126.3 ± 17.6 | 44.3 ± 6.1 | 9.39 | 12.45 | 21.84 | 0.00% |
| E4-bal: Concat (aux-supervised) | 12.40 | 117.4 ± 13.1 | 47.4 ± 5.1 | 9.50 | 12.45 | 21.95 | 3.68% |
| E5: UG-DSF v1 | 12.40 | 112.0 ± 18.8 | 50.3 ± 9.2 | 9.51 | 12.45 | 21.96 | 3.33% |
| E5-v2: UG-DSF v2 | 12.59 | 122.5 ± 5.3 | 45.1 ± 2.0 | 9.64 | 12.45 | 22.09 | 0.79% |
| E6: ResNet-18 (10% noise) | 11.18 | 160.4 | 34.4 | 4.27 | — | 4.27 | 0.00% |
| E6: UG-DSF v1 (10% noise) | 12.40 | 107.8 | 51.2 | 10.69 | 12.45 | 23.14 | 3.33% |
| E6: ResNet-18 (20% noise) | 11.18 | 173.7 ± 17.5 | 32.0 ± 3.4 | 3.87 | — | 3.87 | 0.84% |
| E6: UG-DSF v1 (20% noise) | 12.40 | 133.9 ± 11.8 | 41.4 ± 3.8 | 8.92 | 12.45 | 21.37 | 1.30% |
| E6: UG-DSF v2 (20% noise) | 12.59 | 124.2 ± 3.3 | 44.5 ± 1.2 | 9.43 | 12.45 | 21.88 | 0.53% |

Train speed/time from `run_summary.json` (new runs) or `metrics.csv` (existing runs). MediaPipe CPU latency (12.45 ms/img) measured on 200 random RAF-DB test images.
