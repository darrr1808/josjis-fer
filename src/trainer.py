"""Trainer: governed, pausable, crash-safe resumable training loop shared by train.py and smoke tests.

Micro-batching: each loader batch (batch_size) is split into chunks of governor.chunk_size.
Loss terms use full-batch denominators (src/losses.py), so the summed gradient equals the
full-batch gradient for every loss term. BatchNorm statistics are per-chunk (standard
gradient-accumulation caveat), so this is exact for the loss, not for BN running stats.
"""
from __future__ import annotations

import collections
import contextlib
import csv
import datetime as dt
import json
import os
import platform
import signal
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import torch

from . import checkpoint as ck
from .config import repo_path, run_dir, seed_everything
from .controller import RunController
from .dashboard import Dashboard, fmt_hms, fmt_ms
from .data import (GeoScaler, RafDataset, ResumableSampler, attach_features, class_weights,
                   load_features, make_loader, make_splits, save_split_manifest)
from .device import get_device, is_dml
from .governor import ResourceGovernor
from .losses import FERLoss
from .metrics import classification_metrics
from .models import build_model, count_params
from .optim import build_optimizer, build_scheduler

STEP_TELEMETRY_FIELDS = [
    "timestamp", "epoch", "batch_idx", "global_step", "loss",
    "sps_inst", "sps_roll20", "step_ms", "data_ms", "chunk_size",
    "cpu_pct", "ram_gb", "sleep_ms", "gov_mode",
]


def is_oom(e: BaseException) -> bool:
    s = str(e).lower()
    return any(k in s for k in ("out of memory", "not enough memory", "allocat", "e_outofmemory", "887a0005"))


def _pkg_ver(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except Exception:  # noqa: BLE001
        return "n/a"


class ModelEMA:
    """DirectML-safe Exponential Moving Average of model parameters (buffers copied verbatim)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        one_m = 1.0 - d
        for k, p in model.named_parameters():
            if k in self.shadow:
                if p.is_floating_point():
                    self.shadow[k].mul_(d).add_(p.detach(), alpha=one_m)
                else:
                    self.shadow[k].copy_(p.detach())
        for k, b in model.named_buffers():
            if k in self.shadow:
                self.shadow[k].copy_(b.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict[str, torch.Tensor], device) -> None:
        for k in list(self.shadow.keys()):
            if k in sd:
                self.shadow[k] = sd[k].detach().to(device).clone()

    @contextlib.contextmanager
    def apply_to(self, model: torch.nn.Module):
        """Temporarily swap EMA weights into `model` (e.g. for validation / best.pt save)."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        try:
            yield model
        finally:
            model.load_state_dict(backup, strict=True)


class Trainer:
    def __init__(self, cfg: dict, rcfg: dict, device: str | None = None, plain: bool = False,
                 keyboard: bool = True):
        self.cfg, self.rcfg = cfg, rcfg
        seed_everything(cfg["seed"])
        self.dev = get_device(device or cfg.get("device", "auto"), cfg.get("dml_device_name"))
        self.device = self.dev.device
        self.out = run_dir(cfg)
        (self.out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        self.k = cfg["model"]["num_classes"]
        self.plain, self.keyboard = plain, keyboard
        self._build_data()
        self.model = build_model(cfg).to(self.device)
        ema_decay = float(cfg["train"].get("ema_decay", 0.0) or cfg.get("optim", {}).get("ema_decay", 0.0) or 0.0)
        self.ema = ModelEMA(self.model, ema_decay) if ema_decay > 0.0 else None
        self.opt = build_optimizer(self.model, cfg, is_dml(self.device))
        self.steps_per_epoch = self._batches_per_epoch()
        self.sched = build_scheduler(self.opt, cfg, self.steps_per_epoch)
        self.loss_fn = FERLoss(cfg, self.cw, self.device)
        self.epoch, self.batch_idx, self.global_step = 0, 0, 0
        self.best_f1, self.best_val_loss, self.best_epoch_f1 = -1.0, float("inf"), 0
        self.elapsed_train_sec = 0.0
        self.total_samples_seen = 0
        self.history = []
        self.interrupted = False
        self.batch_callback = None  # optional hook(trainer) after each batch (used by smoke test)
        self._step_buf: list[dict] = []
        raw_ce = cfg["train"].get("checkpoint_every_batches", 0)
        self.ckpt_every = 100 if (raw_ce is None or int(raw_ce) == 0) else int(raw_ce)

    # ------------------------------------------------------------------ setup
    def _build_data(self):
        cfg = self.cfg
        self.splits = make_splits(cfg)
        save_split_manifest(self.splits, self.out / "split_sizes.json")
        feats = load_features(repo_path(cfg["paths"]["features"]))
        self.F = {k: attach_features(v, feats) for k, v in self.splits.items()}
        ftr = self.F["train"]
        self.scaler = GeoScaler().fit(ftr["geo"], ftr["det"])  # train split ONLY
        (self.out / "scaler.json").write_text(json.dumps(self.scaler.state_dict()), encoding="utf-8")
        self.cw = class_weights(self.splits["train"]["y"].to_numpy(), self.k, cfg["loss"]["class_weights"])
        self.mp_fail = {k: float(1 - v["det"].mean()) if len(v["det"]) else 0.0 for k, v in self.F.items()}
        self.ds_train = RafDataset(self.splits["train"], ftr, self.scaler, cfg, train=True)
        self.ds_val = RafDataset(self.splits["val"], self.F["val"], self.scaler, cfg, train=False)
        self.sampler = ResumableSampler(len(self.ds_train), cfg["seed"], shuffle=True)
        nw = int(cfg["data"]["num_workers"])
        bs = cfg["data"]["batch_size"]
        self.bs = bs
        self.dl_train = make_loader(self.ds_train, bs, sampler=self.sampler, num_workers=nw,
                                    pin_memory=self.dev.pin_memory)
        self.dl_val = make_loader(self.ds_val, bs * 2, num_workers=nw, pin_memory=self.dev.pin_memory)

    def _batches_per_epoch(self):
        n = (len(self.ds_train) + self.bs - 1) // self.bs
        mx = self.cfg["train"].get("max_train_batches", 0)
        return min(n, mx) if mx else n

    # ------------------------------------------------------------------ checkpoints
    def state(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "ema_state": self.ema.state_dict() if self.ema is not None else None,
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(),
            "epoch": self.epoch,
            "batch_idx": self.batch_idx,
            "global_step": self.global_step,
            "best_f1": self.best_f1,
            "best_val_loss": self.best_val_loss,
            "best_epoch_f1": self.best_epoch_f1,
            "elapsed_train_sec": self.elapsed_train_sec,
            "total_samples_seen": self.total_samples_seen,
            "history": self.history,
            "rng": ck.rng_state(),
            "scaler": self.scaler.state_dict(),
            "cfg": self.cfg,
            "chunk_size": self.gov.chunk_size if hasattr(self, "gov") else self.bs,
        }

    def save(self, name="ckpt.pt"):
        self._flush_step_telemetry()
        ck.save_atomic(self.state(), self.out / name)

    def load(self, path: Path):
        s = ck.load(path)
        self.model.load_state_dict(s["model"])
        if self.ema is not None and s.get("ema_state") is not None:
            self.ema.load_state_dict(s["ema_state"], self.device)
        self.opt.load_state_dict(s["optimizer"])  # load_state_dict casts state to param device
        self.sched.load_state_dict(s["scheduler"])
        self.epoch, self.batch_idx, self.global_step = s["epoch"], s["batch_idx"], s["global_step"]
        self.best_f1 = float(s.get("best_f1", -1.0))
        self.best_val_loss = float(s.get("best_val_loss", float("inf")))
        self.best_epoch_f1 = int(s.get("best_epoch_f1", 0))
        self.elapsed_train_sec = float(s.get("elapsed_train_sec", 0.0))
        self.total_samples_seen = int(s.get("total_samples_seen", 0))
        self.history = s.get("history", [])
        ck.set_rng_state(s["rng"])
        return s

    def maybe_resume(self, resume: str | None):
        if not resume:
            return False
        p = self.out / "ckpt.pt" if resume == "auto" else Path(resume)
        if not p.exists():
            print(f"[resume] no checkpoint at {p}; starting fresh")
            return False
        self.load(p)
        print(f"[resume] {p}: epoch {self.epoch} batch {self.batch_idx} step {self.global_step} "
              f"elapsed {fmt_hms(self.elapsed_train_sec)}")
        return True

    # ------------------------------------------------------------------ steps
    def _to(self, b):
        return {k: v.to(self.device) for k, v in b.items() if torch.is_tensor(v)}

    def _train_batch(self, b) -> dict:
        y_full = b["y"].to(self.device)
        den = self.loss_fn.denominators(y_full)
        n = y_full.numel()
        while True:
            chunk = max(1, min(n, self.gov.chunk_size))
            try:
                self.opt.zero_grad(set_to_none=True)
                tot, wr, wg = 0.0, 0.0, 0.0
                has_gate = False
                for s in range(0, n, chunk):
                    sl = slice(s, s + chunk)
                    x = self._to({k: v[sl] for k, v in b.items()})
                    out = self.model(x["img"], x["geo"], x["m"], x["c"])
                    loss, _ = self.loss_fn(out, x["y"], x["m"], den)
                    loss.backward()
                    tot += float(loss.detach().cpu())
                    if "w_geo" in out:
                        has_gate = True
                        wg += float(out["w_geo"].detach().sum().cpu())
                        if "w_rgb" in out:
                            wr += float(out["w_rgb"].detach().sum().cpu())
                        else:
                            wr += float((1.0 - out["w_geo"].detach()).sum().cpu())
                if not np.isfinite(tot):
                    self.opt.zero_grad(set_to_none=True)
                    raise FloatingPointError(f"non-finite loss at step {self.global_step}")
                gc_ = self.cfg["train"].get("grad_clip", 0)
                if gc_:
                    gn_t = torch.nn.utils.clip_grad_norm_(self.model.parameters(), gc_)
                    grad_norm = float(gn_t.detach().cpu()) if torch.is_tensor(gn_t) else float(gn_t)
                else:
                    sq = sum(float(p.grad.detach().pow(2).sum().cpu())
                             for p in self.model.parameters() if p.grad is not None)
                    grad_norm = float(np.sqrt(sq))
                self.opt.step()
                if self.ema is not None:
                    self.ema.update(self.model)
                self.sched.step()
                return {
                    "loss": tot,
                    "w_rgb": wr / n if has_gate else None,
                    "w_geo": wg / n if has_gate else None,
                    "chunk": chunk,
                    "grad_norm": grad_norm,
                }
            except RuntimeError as e:
                if not is_oom(e) or chunk <= self.rcfg["min_chunk"]:
                    raise  # real error, or already at the smallest chunk
                print(f"[governor] OOM at chunk {chunk}: cooling down")
                self.opt.zero_grad(set_to_none=True)
                self.gov.on_oom()

    @torch.no_grad()
    def predict(self, loader, max_batches: int = 0) -> dict:
        self.model.eval()
        L, Y, WG, M = [], [], [], []
        for i, b in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x = self._to(b)
            out = self.model(x["img"], x["geo"], x["m"], x["c"])
            L.append(out["logits"].float().cpu().numpy())
            Y.append(b["y"].numpy())
            M.append(b["m"].numpy())
            WG.append(out["w_geo"].cpu().numpy() if "w_geo" in out else np.full(len(b["y"]), np.nan))
        self.model.train()
        return {"logits": np.concatenate(L), "y": np.concatenate(Y), "w_geo": np.concatenate(WG),
                "m": np.concatenate(M)}

    def validate(self) -> dict:
        ctx = self.ema.apply_to(self.model) if self.ema is not None else contextlib.nullcontext()
        with ctx:
            p = self.predict(self.dl_val, self.cfg["train"].get("max_val_batches", 0))
        mt = classification_metrics(p["logits"], p["y"], self.k)
        return {"val_acc": mt["acc"], "val_macro_f1": mt["macro_f1"], "val_ece": mt["ece"], "val_nll": mt["nll"],
                "val_w_geo": float(np.nanmean(p["w_geo"])) if np.isfinite(p["w_geo"]).any() else None}

    # ------------------------------------------------------------------ logging
    def _flush_step_telemetry(self):
        if not self._step_buf:
            return
        path = self.out / "step_telemetry.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=STEP_TELEMETRY_FIELDS)
            if new:
                w.writeheader()
            w.writerows(self._step_buf)
        self._step_buf.clear()

    def _log_epoch(self, row: dict):
        with open(self.out / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        path = self.out / "metrics.csv"
        new = not path.exists()
        if new:
            fieldnames = list(row.keys())
        else:
            with open(path, "r", encoding="utf-8", newline="") as f:
                header = next(csv.reader(f), None)
            fieldnames = header if header else list(row.keys())
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def _write_run_summary(self):
        step_path = self.out / "step_telemetry.csv"
        sps_vals, step_ms_vals, chunks = [], [], []
        if step_path.exists():
            with open(step_path, "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        sps_vals.append(float(r["sps_inst"]))
                        step_ms_vals.append(float(r["step_ms"]))
                        chunks.append(int(float(r["chunk_size"])))
                    except Exception:  # noqa: BLE001
                        pass
        mean_sps = float(self.total_samples_seen / max(self.elapsed_train_sec, 1e-6))
        p50_sps = float(np.median(sps_vals)) if sps_vals else mean_sps
        p95_step_ms = float(np.percentile(step_ms_vals, 95)) if step_ms_vals else 0.0
        pct_micro = float(100.0 * sum(1 for c in chunks if c < self.bs) / max(len(chunks), 1)) if chunks else 0.0
        summary = {
            "run_name": f"{self.cfg['exp_name']}_s{self.cfg['seed']}",
            "model": self.cfg["model"]["name"],
            "seed": int(self.cfg["seed"]),
            "device": f"{self.dev.kind}:{self.dev.name}",
            "python_ver": platform.python_version(),
            "torch_ver": torch.__version__,
            "dml_ver": _pkg_ver("torch-directml"),
            "mediapipe_ver": _pkg_ver("mediapipe"),
            "params_m": float(count_params(self.model)),
            "total_train_sec": float(self.elapsed_train_sec),
            "total_samples_seen": int(self.total_samples_seen),
            "mean_sps": mean_sps,
            "p50_sps": p50_sps,
            "p95_step_ms": p95_step_ms,
            "pct_steps_microchunked": pct_micro,
            "best_epoch_f1": int(self.best_epoch_f1),
            "best_val_f1": float(self.best_f1),
            "best_val_loss": float(self.best_val_loss) if np.isfinite(self.best_val_loss) else None,
        }
        (self.out / "run_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ main loop
    def fit(self, max_epochs: int | None = None) -> str:
        """Returns 'done' | 'stopped'. Stopped runs leave runs/<exp>/ckpt.pt for --resume auto."""
        cfg = self.cfg
        E = max_epochs or cfg["train"]["epochs"]
        self.gov = ResourceGovernor(self.rcfg, self.bs).start()
        self.ctl = RunController(repo_path(cfg["paths"]["runtime_dir"]), self.gov, keyboard=self.keyboard)

        q_idx = int(os.environ["HERMES_QUEUE_INDEX"]) if os.environ.get("HERMES_QUEUE_INDEX") else None
        q_tot = int(os.environ["HERMES_QUEUE_TOTAL"]) if os.environ.get("HERMES_QUEUE_TOTAL") else None
        q_start_ts = float(os.environ["HERMES_QUEUE_START_TS"]) if os.environ.get("HERMES_QUEUE_START_TS") else None
        q_rem_est = float(os.environ["HERMES_QUEUE_REMAINING_EST_SEC"]) if os.environ.get("HERMES_QUEUE_REMAINING_EST_SEC") else None

        dash = Dashboard(
            {
                "exp": cfg["exp_name"],
                "seed": cfg["seed"],
                "epochs": E,
                "device": f"{self.dev.kind}:{self.dev.name}",
                "queue_idx": q_idx,
                "queue_total": q_tot,
            },
            self.steps_per_epoch,
            force_plain=self.plain,
            plain_every_batches=25,
        )
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None

        def _sig_handler(sig, frm):
            self.interrupted = True

        signal.signal(signal.SIGINT, _sig_handler)
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, _sig_handler)
            except Exception:  # noqa: BLE001
                prev_sigterm = None

        status = "done"
        roll_win: collections.deque[tuple[int, float]] = collections.deque(maxlen=20)
        total_steps_all = E * self.steps_per_epoch

        try:
            while self.epoch < E:
                self.sampler.set_epoch(self.epoch, self.batch_idx * self.bs)
                t_ep = time.perf_counter()
                seen_ep = 0
                losses: list[float] = []
                ep_step_ms: list[float] = []
                ep_chunks: list[int] = []
                ep_peak_ram = 0.0

                dl_iter = iter(self.dl_train)
                while True:
                    if self.batch_idx >= self.steps_per_epoch:
                        break
                    t_data0 = time.perf_counter()
                    try:
                        b = next(dl_iter)
                    except StopIteration:
                        break
                    data_wait_ms = (time.perf_counter() - t_data0) * 1000.0

                    self.ctl.poll()
                    if self.ctl.take_save_request():
                        self.save()
                        dash.update(state={"force_print": True}, res=self.gov.snapshot())
                    self.ctl.wait_while_paused(lambda: dash.update(res=self.gov.snapshot()))
                    if self.ctl.stop_requested or self.interrupted:
                        raise KeyboardInterrupt
                    if self.gov.take_cooldown():
                        self.gov.do_cooldown()

                    t0 = time.perf_counter()
                    r = self._train_batch(b)
                    step_dt = time.perf_counter() - t0
                    self.gov.step_time_s = step_dt

                    sleep_s = self.gov.sleep_s
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    wall_dt = max(time.perf_counter() - t_data0, 1e-6)

                    bs_n = int(len(b["y"]))
                    self.batch_idx += 1
                    self.global_step += 1
                    seen_ep += bs_n
                    self.total_samples_seen += bs_n
                    self.elapsed_train_sec += wall_dt
                    losses.append(r["loss"])
                    step_ms = step_dt * 1000.0
                    ms_per_sample = step_ms / max(bs_n, 1)
                    ep_step_ms.append(step_ms)
                    ep_chunks.append(int(r["chunk"]))
                    roll_win.append((bs_n, wall_dt))

                    sps_inst = bs_n / max(step_dt, 1e-6)
                    sps_roll20 = sum(x[0] for x in roll_win) / max(sum(x[1] for x in roll_win), 1e-6)
                    avg_step_wall = sum(x[1] for x in roll_win) / max(len(roll_win), 1)
                    rem_ep_batches = max(0, self.steps_per_epoch - self.batch_idx)
                    rem_run_batches = max(0, total_steps_all - self.global_step)
                    ep_eta_s = rem_ep_batches * avg_step_wall
                    run_eta_s = rem_run_batches * avg_step_wall

                    snap = self.gov.snapshot()
                    ep_peak_ram = max(ep_peak_ram, float(snap.get("ram_gb", 0.0)))
                    cur_lr = float(self.sched.get_last_lr()[-1])

                    q_elapsed = (time.time() - q_start_ts) if q_start_ts is not None else None
                    q_eta = (run_eta_s + q_rem_est) if q_rem_est is not None else None

                    st = {
                        "epoch": self.epoch + 1,
                        "epochs": E,
                        "batch": self.batch_idx,
                        "total_batches": self.steps_per_epoch,
                        "global_step": self.global_step,
                        "loss": float(np.mean(losses[-50:])),
                        "lr": cur_lr,
                        "grad_norm": r["grad_norm"],
                        "sps": sps_roll20,
                        "sps_inst": sps_inst,
                        "sps_roll20": sps_roll20,
                        "step_ms": step_ms,
                        "ms_per_sample": ms_per_sample,
                        "data_wait_ms": data_wait_ms,
                        "ep_eta": fmt_ms(ep_eta_s),
                        "run_eta": fmt_hms(run_eta_s),
                        "epoch_elapsed": time.perf_counter() - t_ep,
                        "best_val_f1": self.best_f1,
                        "w_rgb": r["w_rgb"],
                        "w_geo": r["w_geo"],
                        "queue_elapsed_s": q_elapsed,
                        "queue_eta_s": q_eta,
                    }
                    dash.update(state=st, res=snap)

                    if self.batch_idx == 1 or self.batch_idx % 5 == 0 or self.batch_idx == self.steps_per_epoch:
                        self.ctl.write_status({"exp": cfg["exp_name"], "seed": cfg["seed"], **st, "governor": snap})

                    self._step_buf.append({
                        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                        "epoch": self.epoch + 1,
                        "batch_idx": self.batch_idx,
                        "global_step": self.global_step,
                        "loss": round(r["loss"], 6),
                        "sps_inst": round(sps_inst, 3),
                        "sps_roll20": round(sps_roll20, 3),
                        "step_ms": round(step_ms, 2),
                        "data_ms": round(data_wait_ms, 2),
                        "chunk_size": int(r["chunk"]),
                        "cpu_pct": round(float(snap.get("cpu", 0.0)), 1),
                        "ram_gb": round(float(snap.get("ram_gb", 0.0)), 3),
                        "sleep_ms": round(float(snap.get("sleep_s", 0.0)) * 1000.0, 1),
                        "gov_mode": snap.get("mode", "-"),
                    })
                    if len(self._step_buf) >= 20:
                        self._flush_step_telemetry()

                    if self.ckpt_every > 0 and self.batch_idx % self.ckpt_every == 0:
                        self.save()
                    if self.batch_callback:
                        self.batch_callback(self)

                # ---- epoch end
                self._flush_step_telemetry()
                vm = self.validate()
                ep_sec = time.perf_counter() - t_ep
                mean_sps_ep = float(seen_ep / max(ep_sec, 1e-6))
                med_step_ms = float(np.median(ep_step_ms)) if ep_step_ms else 0.0
                p95_step_ms = float(np.percentile(ep_step_ms, 95)) if ep_step_ms else 0.0
                pct_micro = float(100.0 * sum(1 for c in ep_chunks if c < self.bs) / max(len(ep_chunks), 1)) if ep_chunks else 0.0

                row = {
                    "epoch": self.epoch + 1,
                    "step": self.global_step,
                    "train_loss": float(np.mean(losses)) if losses else None,
                    **vm,
                    "lr": float(self.sched.get_last_lr()[-1]),
                    "epoch_time_s": ep_sec,
                    "mode": self.gov.mode,
                    "chunk": self.gov.chunk_size,
                    "epoch_sec": ep_sec,
                    "mean_sps": mean_sps_ep,
                    "median_step_ms": med_step_ms,
                    "p95_step_ms": p95_step_ms,
                    "pct_microchunked": pct_micro,
                    "peak_ram_gb": ep_peak_ram,
                    "val_ece_pre": vm["val_ece"],
                }
                self.history.append(row)
                self._log_epoch(row)

                if vm["val_nll"] < self.best_val_loss:
                    self.best_val_loss = float(vm["val_nll"])
                if vm["val_macro_f1"] > self.best_f1:
                    self.best_f1 = float(vm["val_macro_f1"])
                    self.best_epoch_f1 = self.epoch + 1
                    best_weights = self.ema.state_dict() if self.ema is not None else self.model.state_dict()
                    ck.save_atomic({
                        "model": best_weights,
                        "epoch": self.epoch + 1,
                        "best_f1": self.best_f1,
                        "cfg": cfg,
                        "scaler": self.scaler.state_dict(),
                        "used_ema": self.ema is not None,
                    }, self.out / "best.pt")

                dash.update(metrics=vm, state={"best_val_f1": self.best_f1, "force_print": True},
                            res=self.gov.snapshot())
                self.ctl.write_status({
                    "exp": cfg["exp_name"], "seed": cfg["seed"],
                    "epoch": self.epoch + 1, "epochs": E,
                    "batch": self.batch_idx, "total_batches": self.steps_per_epoch,
                    "best_val_f1": self.best_f1, **vm, "governor": self.gov.snapshot(),
                })
                self.epoch += 1
                self.batch_idx = 0
                self.save()
        except KeyboardInterrupt:
            self.save()
            status = "stopped"
            print(f"\n[train] stopped: checkpoint saved to {self.out / 'ckpt.pt'} "
                  f"(epoch {self.epoch}, batch {self.batch_idx}). Resume with --resume auto", flush=True)
        except (RuntimeError, Exception) as exc:
            try:
                self.save()
                print(f"\n[train] crash-recovery checkpoint saved to {self.out / 'ckpt.pt'} "
                      f"(epoch {self.epoch}, batch {self.batch_idx}) before raising {type(exc).__name__}: {exc}",
                      flush=True)
            except Exception as save_exc:  # noqa: BLE001
                print(f"\n[train] failed to save crash-recovery checkpoint: {save_exc}", flush=True)
            raise
        finally:
            self._flush_step_telemetry()
            signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except Exception:  # noqa: BLE001
                    pass
            dash.close()
            self.gov.stop()

        if status == "done":
            self._write_run_summary()
            (self.out / "DONE").write_text(json.dumps({
                "best_val_macro_f1": self.best_f1,
                "best_epoch_f1": self.best_epoch_f1,
                "best_val_loss": self.best_val_loss if np.isfinite(self.best_val_loss) else None,
                "params_m": count_params(self.model),
                "total_train_sec": self.elapsed_train_sec,
            }), encoding="utf-8")
        return status
