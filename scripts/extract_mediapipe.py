"""Stage A: offline MediaPipe feature extraction -> parquet (resumable).

  python scripts/extract_mediapipe.py                       # full train+test -> cache/rafdb_mediapipe.parquet
  python scripts/extract_mediapipe.py --sample 20 --out cache/mp_check20.parquet   # quick check
  python scripts/extract_mediapipe.py --stress gamma2.5     # test set under a stress condition
                                                            #  -> cache/stress/rafdb_mediapipe_gamma2.5.parquet
Columns: key, split, image, label, blendshapes(52), geo_ratios(14), detected_mask, det_conf.
Resume: rows are written in part files under <out>.parts/; rerunning skips finished keys.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.config import load_config, repo_path  # noqa: E402
from src.data import read_split_table  # noqa: E402
from src.mp_features import MediaPipeExtractor  # noqa: E402
from src.stress import CONDITIONS, apply_condition  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--sample", type=int, default=0, help="random sample of N train images (quick checks)")
    ap.add_argument("--stress", default="clean", choices=CONDITIONS)
    ap.add_argument("--flush_every", type=int, default=500)
    a = ap.parse_args()
    cfg = load_config(a.config)
    splits = a.splits.split(",")
    if a.stress != "clean":
        splits = ["test"]
        out = Path(a.out) if a.out else repo_path(cfg["paths"]["stress_features_dir"]) / f"rafdb_mediapipe_{a.stress}.parquet"
    else:
        out = Path(a.out) if a.out else repo_path(cfg["paths"]["features"])
    out = repo_path(out)
    df = pd.concat([read_split_table(cfg, s) for s in splits], ignore_index=True)
    if a.sample:
        df = df[df["split"] == "train"].sample(n=a.sample, random_state=cfg["seed"]).reset_index(drop=True)

    parts = out.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in parts.glob("part_*.parquet"):
        done |= set(pd.read_parquet(p, columns=["key"])["key"])
    todo = df[~df["key"].isin(done)]
    print(f"[extract] {len(df)} images, {len(done & set(df['key']))} done, {len(todo)} to go -> {out}  (stress={a.stress})")

    ex = MediaPipeExtractor(repo_path(cfg["paths"]["assets_dir"]))
    buf, n_part = [], len(list(parts.glob("part_*.parquet")))

    def flush():
        nonlocal buf, n_part
        if buf:
            pd.DataFrame(buf).to_parquet(parts / f"part_{n_part:05d}.parquet", index=False)
            n_part += 1
            buf = []

    try:
        for r in tqdm(todo.itertuples(index=False), total=len(todo), unit="img"):
            img = cv2.cvtColor(cv2.imread(r.path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            img = apply_condition(img, a.stress)
            f = ex(img)
            buf.append({"key": r.key, "split": r.split, "image": r.image, "label": int(r.label),
                        "blendshapes": f["blendshapes"].tolist(), "geo_ratios": f["geo"].tolist(),
                        "detected_mask": int(f["detected"]), "det_conf": float(f["det_conf"])})
            if len(buf) >= a.flush_every:
                flush()
    finally:
        flush()
        ex.close()

    allp = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("part_*.parquet"))], ignore_index=True)
    allp = allp[allp["key"].isin(set(df["key"]))].drop_duplicates("key", keep="last")
    tmp = out.with_suffix(".tmp.parquet")
    allp.to_parquet(tmp, index=False)
    tmp.replace(out)
    rate = allp["detected_mask"].mean()
    print(f"[extract] wrote {len(allp)} rows to {out}")
    for s, g in allp.groupby("split"):
        print(f"[extract] {s}: detection rate {g['detected_mask'].mean() * 100:.1f}% "
              f"({int(g['detected_mask'].sum())}/{len(g)}), mean det_conf {g['det_conf'].mean():.3f}")
    print(f"[extract] overall detection rate {rate * 100:.1f}%  (MediaPipe fail rate {(1 - rate) * 100:.1f}%)")


if __name__ == "__main__":
    main()
