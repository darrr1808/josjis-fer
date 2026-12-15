"""Losses written so a batch split into micro-chunks gives the EXACT same total loss/gradient:
every term is a per-sample sum divided by a denominator computed on the FULL batch.

UG-DSF:
  L = CE_LS_w(z_fused, y, eps) + a * mean_i[0.5 exp(-s_rgb) CE(z_rgb) + 0.5 s_rgb]
                               + a * mean_i[m (0.5 exp(-s_geo) CE(z_geo) + 0.5 s_geo)]
CE_LS_w uses inverse-sqrt class weights (weighted mean over the batch).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _ce_ls_per_sample(logits, y, eps):
    logp = F.log_softmax(logits, dim=1)
    nll = -logp.gather(1, y.view(-1, 1)).view(-1)
    return (1.0 - eps) * nll + eps * (-logp.mean(dim=1))


def _ce_per_sample(logits, y):
    return -F.log_softmax(logits, dim=1).gather(1, y.view(-1, 1)).view(-1)


class FERLoss:
    def __init__(self, cfg: dict, class_w: torch.Tensor, device):
        self.eps = float(cfg["loss"]["label_smoothing"])
        self.aux = float(cfg["loss"]["aux_weight"])
        self.w = class_w.to(device)
        mname = cfg["model"]["name"]
        self.is_ugdsf = mname in ("ug_dsf", "ug_dsf_v2")
        self.is_concat_balanced = mname == "concat_balanced"

    def denominators(self, y_full: torch.Tensor) -> dict:
        return {"w_sum": self.w[y_full].sum(), "n": float(y_full.numel())}

    def __call__(self, out: dict, y, m, den: dict) -> tuple[torch.Tensor, dict]:
        wy = self.w[y]
        main = (wy * _ce_ls_per_sample(out["logits"], y, self.eps)).sum() / den["w_sum"]
        parts = {"main": main.detach()}
        loss = main
        if self.is_ugdsf:
            s_rgb, s_geo = out["s_rgb"], out["s_geo"]
            t_rgb = 0.5 * torch.exp(-s_rgb) * _ce_per_sample(out["z_rgb"], y) + 0.5 * s_rgb
            t_geo = m * (0.5 * torch.exp(-s_geo) * _ce_per_sample(out["z_geo"], y) + 0.5 * s_geo)
            l_rgb = t_rgb.sum() / den["n"]
            l_geo = t_geo.sum() / den["n"]
            loss = loss + self.aux * l_rgb + self.aux * l_geo
            parts.update(rgb=l_rgb.detach(), geo=l_geo.detach())
        elif self.is_concat_balanced:
            l_rgb = _ce_per_sample(out["z_rgb"], y).sum() / den["n"]
            l_geo = _ce_per_sample(out["z_geo"], y).sum() / den["n"]
            loss = loss + self.aux * (l_rgb + l_geo)
            parts.update(rgb=l_rgb.detach(), geo=l_geo.detach())
        return loss, parts
