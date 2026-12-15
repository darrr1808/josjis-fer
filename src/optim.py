"""Optimizer + schedule. On DirectML a hand-written AdamW is used (torch's AdamW uses
lerp/foreach kernels that can fall back to CPU on DML); scripts/smoke_test.py checks for
CPU-fallback warnings."""
from __future__ import annotations

import math

import torch


def build_optimizer(model, cfg: dict, dml: bool):
    tc = cfg["train"]
    oc = cfg.get("optim", {})
    no_decay_1d = bool(oc.get("no_decay_1d", False) or tc.get("no_decay_1d", False))
    wd = float(tc["weight_decay"])
    bb = {id(p) for p in model.backbone_params()}
    bb_lr = tc["lr"] * tc["backbone_lr_mult"]
    head_lr = tc["lr"]
    if no_decay_1d:
        bb_dec, bb_nd, hd_dec, hd_nd = [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_nd = (p.ndim <= 1) or name.endswith(".bias")
            if id(p) in bb:
                (bb_nd if is_nd else bb_dec).append(p)
            else:
                (hd_nd if is_nd else hd_dec).append(p)
        groups = [
            {"params": bb_dec, "lr": bb_lr, "weight_decay": wd},
            {"params": bb_nd, "lr": bb_lr, "weight_decay": 0.0},
            {"params": hd_dec, "lr": head_lr, "weight_decay": wd},
            {"params": hd_nd, "lr": head_lr, "weight_decay": 0.0},
        ]
    else:
        groups = [
            {"params": [p for p in model.parameters() if id(p) in bb], "lr": bb_lr, "weight_decay": wd},
            {"params": [p for p in model.parameters() if id(p) not in bb], "lr": head_lr, "weight_decay": wd},
        ]
    groups = [g for g in groups if g["params"]]
    return DMLSafeAdamW(groups, weight_decay=wd) if dml else \
        torch.optim.AdamW(groups, weight_decay=wd)


class DMLSafeAdamW(torch.optim.Optimizer):
    """Decoupled AdamW using only mul_/add_/addcmul_/addcdiv_/sqrt (all native on DirectML).
    Same math as torch.optim.AdamW(amsgrad=False)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0  # python int: no device sync per step
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                t = st["step"]
                if g["weight_decay"] != 0.0:
                    p.mul_(1.0 - g["lr"] * g["weight_decay"])
                st["exp_avg"].mul_(b1).add_(p.grad, alpha=1.0 - b1)
                st["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
                denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(g["eps"])
                p.addcdiv_(st["exp_avg"], denom, value=-g["lr"] / bc1)
        return loss


def build_scheduler(opt, cfg: dict, steps_per_epoch: int):
    tc = cfg["train"]
    total = max(1, tc["epochs"] * steps_per_epoch)
    warm = max(1, int(tc["warmup_epochs"] * steps_per_epoch))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)
