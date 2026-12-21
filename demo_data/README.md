# Bundled RAF-DB test sample

- Source: RAF-DB single-label **test split** — 3,068 aligned 100x100 RGB face images, labels 1..7 (`Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral`).
- `DATASET/test/{1..7}/` and `test_labels.csv` are unmodified byte-for-byte copies from a local RAF-DB dataset.
- `test_features.parquet` holds the MediaPipe blendshape (52) + geometric-ratio (14) feature cache rows for exactly those 3,068 test images (`key = test/<image>`, same schema as `cache/rafdb_mediapipe.parquet`).
- Included **only** so the public demo runs on dataset-less hosts (Predict "Random test face", Stress sweep, Batch benchmark, Live "Test images (RAF-DB)").
- Not for redistribution; obtain RAF-DB from its official source for any other use.
