"""Train one experiment.

  python train.py --config configs/e5_ug_dsf.yaml --seed 42
  python train.py --config configs/e5_ug_dsf.yaml --seed 42 --resume auto
  python train.py --config configs/e1_resnet18_rgb.yaml --set train.epochs=1 --plain
Outputs: runs/<exp_name>_s<seed>/{ckpt.pt, best.pt, metrics.jsonl, metrics.csv, scaler.json, config.json, DONE}
Exit code: 0 done, 3 stopped/paused-exit (resume later), 1 error.
"""
from __future__ import annotations

import argparse
import sys

from src.config import load_config, load_yaml
from src.trainer import Trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resources", default="resources.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None, choices=[None, "auto", "dml", "cuda", "cpu"])
    ap.add_argument("--resume", default=None, help="'auto' = runs/<exp>/ckpt.pt, or a path")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.epochs=5")
    ap.add_argument("--plain", action="store_true", help="plain-text progress (no rich live panel)")
    ap.add_argument("--no-keys", action="store_true", help="disable msvcrt keyboard controls")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.resume == "auto":
        from src.config import run_dir
        out_dir = run_dir(cfg)
        if (out_dir / "DONE").exists() and (out_dir / "eval.json").exists():
            print(f"[resume] {out_dir} already has DONE and eval.json; skipping completed run.")
            sys.exit(0)
    tr = Trainer(cfg, load_yaml(a.resources), device=a.device, plain=a.plain, keyboard=not a.no_keys)
    print(f"[train] {cfg['exp_name']} seed {cfg['seed']} on {tr.dev.kind}:{tr.dev.name} -> {tr.out}")
    print(f"[train] split sizes: " + ", ".join(f"{k}={len(v)}" for k, v in tr.splits.items())
          + f" | MediaPipe fail rate train {tr.mp_fail['train'] * 100:.1f}%")
    tr.maybe_resume(a.resume)
    status = tr.fit()
    print(f"[train] {status}. best val macro-F1 {tr.best_f1:.4f}")
    sys.exit(0 if status == "done" else 3)


if __name__ == "__main__":
    main()
