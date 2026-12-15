# Compression gate report — INT8 (per-channel) vs FP16

Gate: argmax agreement >= 99.8% and ECE drift < 0.002 on the full 3,068-image clean test set. INT8 is used when it passes, else FP16.

| model | chosen | fp32 MB | int8 MB | int8 agree | int8 ECE drift (pre / TS) | fp16 agree | fp16 ECE drift (pre / TS) |
|---|---|---:|---:|---:|---|---:|---|
| E1 | fp16 | 44.8 | 11.3 | 98.990% | 0.383% / 0.183% | 99.967% | 0.025% / 0.054% |
| E1_darkaug | fp16 | 44.8 | 11.3 | 99.316% | 0.437% / 0.094% | 100.000% | 0.101% / 0.159% |
| E3 | fp16 | 49.3 | 12.4 | 98.924% | 0.056% / 0.003% | 99.967% | 0.019% / 0.023% |
| E4_balanced | fp16 | 49.6 | 12.5 | 98.827% | 0.262% / 0.123% | 100.000% | 0.002% / 0.000% |
| E5 | fp16 | 50.4 | 12.7 | 99.087% | 0.060% / 0.590% | 99.935% | 0.030% / 0.075% |
| E6_UG-DSF_noise20 | fp16 | 50.4 | 12.7 | 99.348% | 0.129% / 0.196% | 99.967% | 0.034% / 0.006% |
| E6_ResNet18_noise20 | fp16 | 44.8 | 11.3 | 98.696% | 0.077% / 0.009% | 100.000% | 0.009% / 0.153% |

Totals on disk: fp32 334.1 MB -> shipped 167.4 MB (bundles incl. cfg/scaler/calibration metadata).
