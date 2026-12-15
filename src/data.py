"""RAF-DB data pipeline: verified schema, stratified 90/10 split, train-only scaler,
synchronized flip (image + mirrored features), modality dropout, label noise.

Verified layout (C:\\Users\\darre\\Documents\\josjis\\dataset):
  train_labels.csv / test_labels.csv   columns: image,label   label in 1..7 (1-indexed)
  DATASET/train/<label>/<image>   12,271 images 100x100 RGB
  DATASET/test/<label>/<image>     3,068 images
"""
from __future__ import annotations

import json
import random
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from .config import repo_path
from .mp_features import FEAT_MIRROR
from .stress import apply_condition

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------- tables
def read_split_table(cfg: dict, split: str) -> pd.DataFrame:
    p = cfg["paths"]
    root = Path(p["dataset_root"])
    df = pd.read_csv(root / p[f"{split}_csv"])
    assert list(df.columns[:2]) == ["image", "label"], f"unexpected columns {df.columns}"
    off = cfg["data"]["label_offset"]
    df["y"] = df["label"].astype(int) - off
    assert df["y"].between(0, cfg["model"]["num_classes"] - 1).all(), "label range mismatch"
    df["path"] = [str(root / p["image_root_subdir"] / split / str(l) / im)
                  for im, l in zip(df["image"], df["label"])]
    df["key"] = split + "/" + df["image"]
    df["split"] = split
    return df


def load_features(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    f = pd.read_parquet(path)
    return f.set_index("key")


def make_splits(cfg: dict) -> dict[str, pd.DataFrame]:
    """Official train -> 90% train / 10% val (stratified, split_seed). Test untouched."""
    tr = read_split_table(cfg, "train")
    te = read_split_table(cfg, "test")
    if cfg["data"].get("subset_from_cache"):
        feats = load_features(repo_path(cfg["paths"]["features"]))
        keep = set(feats.index) if feats is not None else set()
        tr = tr[tr["key"].isin(keep)].reset_index(drop=True)
        te = te.head(64).reset_index(drop=True)
    counts = tr["y"].value_counts()
    strat = tr["y"] if counts.min() >= 2 and len(tr) * cfg["data"]["val_fraction"] >= len(counts) else None
    tr_idx, va_idx = train_test_split(np.arange(len(tr)), test_size=cfg["data"]["val_fraction"],
                                      random_state=cfg["data"]["split_seed"], stratify=strat)
    train, val = tr.iloc[np.sort(tr_idx)].reset_index(drop=True), tr.iloc[np.sort(va_idx)].reset_index(drop=True)

    noise = float(cfg["data"].get("label_noise", 0.0))
    train["y_clean"] = train["y"]
    if noise > 0:  # symmetric noise: flip to a uniformly random DIFFERENT class
        rng = np.random.RandomState(cfg["data"]["split_seed"] + 1000)
        k = cfg["model"]["num_classes"]
        flip = rng.rand(len(train)) < noise
        shift = rng.randint(1, k, size=len(train))
        train.loc[flip, "y"] = (train.loc[flip, "y"] + shift[flip]) % k
    return {"train": train, "val": val, "test": te}


def save_split_manifest(splits: dict, out: Path) -> None:
    man = {k: v["key"].tolist() for k, v in splits.items()}
    out.write_text(json.dumps({k: len(v) for k, v in man.items()}, indent=1) + "\n", encoding="utf-8")
    (out.parent / "split_keys.json").write_text(json.dumps(man), encoding="utf-8")


# ----------------------------------------------------------------------------- features
class GeoScaler:
    """StandardScaler on the 14 geometric ratios, fitted on DETECTED train rows only."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, geo: np.ndarray, det: np.ndarray) -> "GeoScaler":
        x = geo[det > 0]
        if len(x) < 2:
            x = np.zeros((2, geo.shape[1]), np.float32)
        self.mean = x.mean(0).astype(np.float32)
        self.std = (x.std(0) + 1e-6).astype(np.float32)
        return self

    def transform(self, geo: np.ndarray) -> np.ndarray:
        return (geo - self.mean) / self.std

    def state_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, s):
        return cls(np.array(s["mean"], np.float32), np.array(s["std"], np.float32))


def attach_features(df: pd.DataFrame, feats: pd.DataFrame | None) -> dict[str, np.ndarray]:
    n = len(df)
    bs, geo = np.zeros((n, 52), np.float32), np.zeros((n, 14), np.float32)
    det, conf = np.zeros(n, np.float32), np.zeros(n, np.float32)
    if feats is None:
        warnings.warn("MediaPipe features missing: all samples treated as undetected (m=0)")
        return {"bs": bs, "geo": geo, "det": det, "conf": conf}
    hit = df["key"].isin(feats.index).to_numpy()
    if not hit.all():
        warnings.warn(f"{(~hit).sum()} samples have no MediaPipe row -> treated as undetected")
    if not hit.any():
        return {"bs": bs, "geo": geo, "det": det, "conf": conf}
    sub = feats.loc[df.loc[hit, "key"]]
    bs[hit] = np.stack(sub["blendshapes"].to_numpy()).astype(np.float32)
    geo[hit] = np.stack(sub["geo_ratios"].to_numpy()).astype(np.float32)
    det[hit] = sub["detected_mask"].to_numpy(np.float32)
    conf[hit] = sub["det_conf"].to_numpy(np.float32)
    return {"bs": bs, "geo": geo, "det": det, "conf": conf}


# ----------------------------------------------------------------------------- transforms
class RandomGamma:
    def __init__(self, lo, hi, p):
        self.lo, self.hi, self.p = lo, hi, p

    def __call__(self, img):
        if random.random() < self.p:
            return TF.adjust_gamma(img, random.uniform(self.lo, self.hi))
        return img


def build_transforms(cfg: dict, train: bool):
    s = cfg["data"]["image_size"]
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return T.Compose([T.ToPILImage(), T.Resize((s, s)), T.ToTensor(), norm])
    a = cfg["data"]["augment"]
    return T.Compose([
        T.ToPILImage(), T.Resize((s, s)),
        T.RandomAffine(degrees=a["affine_degrees"], translate=(0.05, 0.05), scale=(0.95, 1.05)),
        T.ColorJitter(*a["color_jitter"]),
        RandomGamma(*a["gamma_range"], a["gamma_p"]),
        T.ToTensor(), norm,
        T.RandomErasing(p=a["erasing_p"], scale=(0.02, 0.15)),
    ])


def degrade_rgb(img: np.ndarray) -> np.ndarray:
    """Heavy synthetic darkening + blur (modality dropout on the RGB stream)."""
    g = random.uniform(2.5, 4.0)
    out = (255.0 * np.power(img.astype(np.float32) / 255.0, g)).astype(np.uint8)
    k = random.choice([5, 7, 9])
    return cv2.GaussianBlur(out, (k, k), 0)


# ----------------------------------------------------------------------------- dataset
class RafDataset(Dataset):
    def __init__(self, df, feats, scaler: GeoScaler, cfg, train: bool, condition: str = "clean"):
        self.paths = df["path"].tolist()
        self.y = df["y"].to_numpy(np.int64)
        self.f = feats
        self.scaler = scaler
        self.train = train
        self.condition = condition
        self.tf = build_transforms(cfg, train)
        self.hflip_p = cfg["data"]["augment"]["hflip_p"] if train else 0.0
        md = cfg["data"]["modality_dropout"]
        self.md = md if (train and md.get("enabled")) else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if self.condition != "clean":
            img = apply_condition(img, self.condition)
        raw = np.concatenate([self.f["bs"][i], self.f["geo"][i]])
        m, c = float(self.f["det"][i]), float(self.f["conf"][i])
        if self.hflip_p and random.random() < self.hflip_p:  # synchronized flip
            img = np.ascontiguousarray(img[:, ::-1])
            raw = raw[FEAT_MIRROR]
        degraded = 0.0
        if self.md is not None:
            r = random.random()
            if r < self.md["geo_drop_p"]:
                m = 0.0
            elif r < self.md["geo_drop_p"] + self.md["rgb_degrade_p"]:
                img = degrade_rgb(img)
                degraded = 1.0
        geo = np.concatenate([raw[:52], self.scaler.transform(raw[52:])]).astype(np.float32)
        if m == 0.0:
            geo[:] = 0.0
        x = self.tf(img)
        return {"img": x, "geo": torch.from_numpy(geo), "m": torch.tensor(m), "c": torch.tensor(c),
                "y": torch.tensor(self.y[i]), "idx": torch.tensor(i), "degraded": torch.tensor(degraded)}


class ResumableSampler(Sampler):
    """Deterministic per-epoch permutation (seed + epoch) with a start offset for mid-epoch resume."""

    def __init__(self, n: int, seed: int, shuffle: bool = True):
        self.n, self.seed, self.shuffle = n, seed, shuffle
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch: int, start_sample: int = 0):
        self.epoch, self.start = epoch, start_sample

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.n, generator=g).tolist()
        else:
            order = list(range(self.n))
        return iter(order[self.start:])

    def __len__(self):
        return self.n - self.start


def class_weights(y: np.ndarray, k: int, mode: str) -> torch.Tensor:
    if mode == "none":
        return torch.ones(k)
    n = np.bincount(y, minlength=k).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(n, 1))
    w = w / (w * n).sum() * n.sum()  # sample-weighted mean = 1
    return torch.tensor(w, dtype=torch.float32)


def make_loader(ds, batch_size, sampler=None, shuffle=False, num_workers=0, pin_memory=False):
    kw = dict(batch_size=batch_size, sampler=sampler, shuffle=False if sampler else shuffle,
              num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    if num_workers > 0:
        kw["persistent_workers"] = True
    try:
        dl = DataLoader(ds, **kw)
        if num_workers > 0:  # probe: Windows spawn failures surface on first iter
            it = iter(dl)
            next(it)
            del it
        return dl
    except Exception as e:  # noqa: BLE001
        print(f"[data] num_workers={num_workers} failed ({type(e).__name__}: {e}); falling back to 0")
        kw.update(num_workers=0)
        kw.pop("persistent_workers", None)
        return DataLoader(ds, **kw)
