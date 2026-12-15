"""Model zoo for E1-E6. All forward() calls take (img, geo, m, c) and return a dict with
at least `logits`; UG-DSF adds z_rgb, z_geo, s_rgb, s_geo, w_rgb, w_geo.

DirectML notes: no in-place ops on views, no fused/AMP ops; activations are plain modules.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm


# ----------------------------------------------------------------------------- blocks
class CoordAttention(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021)."""

    def __init__(self, c: int, reduction: int = 32):
        super().__init__()
        mid = max(8, c // reduction)
        self.conv1 = nn.Conv2d(c, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mid, c, 1)
        self.conv_w = nn.Conv2d(mid, c, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        xh = x.mean(dim=3, keepdim=True)                      # n,c,h,1
        xw = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # n,c,w,1
        y = self.act(self.bn1(self.conv1(torch.cat([xh, xw], dim=2))))
        yh, yw = torch.split(y, [h, w], dim=2)
        ah = torch.sigmoid(self.conv_h(yh))
        aw = torch.sigmoid(self.conv_w(yw.permute(0, 1, 3, 2)))
        return x * ah * aw


class MSDFusion(nn.Module):
    """Multi-Scale Dilated Fusion: 1x1 reduce -> dilated 3x3 (d=1,2,3) -> concat -> 1x1,
    residual with zero-initialised scale (starts as identity, preserves pretrained features),
    followed by Coordinate Attention."""

    def __init__(self, c: int):
        super().__init__()
        r = c // 4
        self.reduce = nn.Sequential(nn.Conv2d(c, r, 1, bias=False), nn.BatchNorm2d(r), nn.ReLU())
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(r, r, 3, padding=d, dilation=d, bias=False), nn.BatchNorm2d(r), nn.ReLU())
            for d in (1, 2, 3)])
        self.fuse = nn.Sequential(nn.Conv2d(4 * r, c, 1, bias=False), nn.BatchNorm2d(c))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.ca = CoordAttention(c)

    def forward(self, x):
        z = self.reduce(x)
        z = torch.cat([z] + [b(z) for b in self.branches], dim=1)
        return self.ca(x + self.gamma * self.fuse(z))


class MSDFusionV2(nn.Module):
    """True zero-init Multi-Scale Dilated Fusion: Coordinate Attention sits INSIDE the
    zero-initialised residual branch so pretrained stage activations pass untouched at step 0."""

    def __init__(self, c: int):
        super().__init__()
        r = c // 4
        self.reduce = nn.Sequential(nn.Conv2d(c, r, 1, bias=False), nn.BatchNorm2d(r), nn.ReLU())
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(r, r, 3, padding=d, dilation=d, bias=False), nn.BatchNorm2d(r), nn.ReLU())
            for d in (1, 2, 3)])
        self.fuse = nn.Sequential(nn.Conv2d(4 * r, c, 1, bias=False), nn.BatchNorm2d(c))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.ca = CoordAttention(c)

    def forward(self, x):
        z = self.reduce(x)
        z = torch.cat([z] + [b(z) for b in self.branches], dim=1)
        return x + self.gamma * self.ca(self.fuse(z))


def _resnet18(pretrained: bool):
    return tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)


# ----------------------------------------------------------------------------- streams
class RGBBackbone(nn.Module):
    """E1 backbone: resnet18 | mobilenet_v3_large | convnext_tiny -> pooled feature vector."""

    def __init__(self, name: str, pretrained: bool):
        super().__init__()
        if name == "resnet18":
            m = _resnet18(pretrained)
            self.out_dim = m.fc.in_features
            m.fc = nn.Identity()
        elif name == "mobilenet_v3_large":
            m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
            self.out_dim = m.classifier[0].in_features
            m.classifier = nn.Identity()
        elif name == "convnext_tiny":
            m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
            self.out_dim = m.classifier[2].in_features
            m.classifier[2] = nn.Identity()
        else:
            raise ValueError(name)
        self.net = m

    def forward(self, x):
        return self.net(x)


class ModResNet18(nn.Module):
    """ResNet-18 with MSDF+CA after stage 3 and stage 4 -> h_rgb (hidden)."""

    def __init__(self, pretrained: bool, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        r = _resnet18(pretrained)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.msdf3, self.msdf4 = MSDFusion(256), MSDFusion(512)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.out_dim = hidden

    def backbone_params(self):
        for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def forward(self, x):
        x = self.layer2(self.layer1(self.stem(x)))
        x = self.msdf3(self.layer3(x))
        x = self.msdf4(self.layer4(x))
        return self.proj(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


class ModResNet18V2(nn.Module):
    """ResNet-18 with true zero-init MSDFusionV2 after stage 3 and stage 4 -> h_rgb (hidden)."""

    def __init__(self, pretrained: bool, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        r = _resnet18(pretrained)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.msdf3, self.msdf4 = MSDFusionV2(256), MSDFusionV2(512)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.out_dim = hidden

    def backbone_params(self):
        for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def forward(self, x):
        x = self.layer2(self.layer1(self.stem(x)))
        x = self.msdf3(self.layer3(x))
        x = self.msdf4(self.layer4(x))
        return self.proj(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


class ResBlock(nn.Module):
    def __init__(self, d: int, p: float):
        super().__init__()
        self.ln, self.act, self.drop, self.fc = nn.LayerNorm(d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d)

    def forward(self, x):
        return x + self.fc(self.drop(self.act(self.ln(x))))


class GeoMLP(nn.Module):
    """Residual MLP 66 -> 256 -> 256 (LayerNorm + GELU + Dropout) -> h_geo."""

    def __init__(self, in_dim: int = 66, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.block = ResBlock(hidden, dropout)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.out_dim = hidden

    def forward(self, g):
        return self.out(self.block(self.inp(g)))


# ----------------------------------------------------------------------------- experiments
class ResNet18RGB(nn.Module):          # E1
    def __init__(self, cfg):
        super().__init__()
        mc = cfg["model"]
        self.backbone = RGBBackbone(mc["backbone"], mc["pretrained"])
        self.head = nn.Sequential(nn.Dropout(mc["dropout"]), nn.Linear(self.backbone.out_dim, mc["num_classes"]))

    def backbone_params(self):
        return self.backbone.parameters()

    def forward(self, img, geo=None, m=None, c=None):
        return {"logits": self.head(self.backbone(img))}


class MPMLP(nn.Module):                # E2
    def __init__(self, cfg):
        super().__init__()
        mc = cfg["model"]
        self.geo = GeoMLP(mc["geo_dim"], mc["hidden"], mc["dropout"])
        self.head = nn.Linear(mc["hidden"], mc["num_classes"])

    def backbone_params(self):
        return iter(())

    def forward(self, img, geo, m=None, c=None):
        return {"logits": self.head(self.geo(geo))}


class ModResNet18RGB(nn.Module):       # E3
    def __init__(self, cfg):
        super().__init__()
        mc = cfg["model"]
        self.rgb = ModResNet18(mc["pretrained"], mc["hidden"], mc["dropout"])
        self.head = nn.Linear(mc["hidden"], mc["num_classes"])

    def backbone_params(self):
        return self.rgb.backbone_params()

    def forward(self, img, geo=None, m=None, c=None):
        return {"logits": self.head(self.rgb(img))}


class ConcatFusion(nn.Module):         # E4
    def __init__(self, cfg):
        super().__init__()
        mc = cfg["model"]
        self.rgb = ModResNet18(mc["pretrained"], mc["hidden"], mc["dropout"])
        self.geo = GeoMLP(mc["geo_dim"], mc["hidden"], mc["dropout"])
        self.head = nn.Sequential(nn.Dropout(mc["dropout"]), nn.Linear(2 * mc["hidden"], mc["num_classes"]))

    def backbone_params(self):
        return self.rgb.backbone_params()

    def forward(self, img, geo, m=None, c=None):
        return {"logits": self.head(torch.cat([self.rgb(img), self.geo(geo)], dim=1))}


class UGDSF(nn.Module):                # E5 / E6 (proposed)
    def __init__(self, cfg):
        super().__init__()
        mc = cfg["model"]
        h, k = mc["hidden"], mc["num_classes"]
        self.clamp = float(mc["logvar_clamp"])
        self.rgb = ModResNet18(mc["pretrained"], h, mc["dropout"])
        self.geo = GeoMLP(mc["geo_dim"], h, mc["dropout"])
        self.head_rgb, self.head_geo = nn.Linear(h, k), nn.Linear(h, k)
        self.logvar_rgb, self.logvar_geo = nn.Linear(h, 1), nn.Linear(h, 1)
        self.cls = nn.Sequential(nn.LayerNorm(h), nn.Dropout(mc["dropout"]), nn.Linear(h, k))

    def backbone_params(self):
        return self.rgb.backbone_params()

    def forward(self, img, geo, m, c):
        h_rgb, h_geo = self.rgb(img), self.geo(geo)
        s_rgb = torch.clamp(self.logvar_rgb(h_rgb), -self.clamp, self.clamp)
        s_geo = torch.clamp(self.logvar_geo(h_geo), -self.clamp, self.clamp)
        m_, c_ = m.view(-1, 1), c.view(-1, 1)
        a_rgb = torch.exp(-s_rgb)
        a_geo = m_ * c_ * torch.exp(-s_geo)
        den = a_rgb + a_geo + 1e-6
        w_rgb, w_geo = a_rgb / den, a_geo / den
        h = w_rgb * h_rgb + w_geo * h_geo
        return {"logits": self.cls(h), "z_rgb": self.head_rgb(h_rgb), "z_geo": self.head_geo(h_geo),
                "s_rgb": s_rgb.view(-1), "s_geo": s_geo.view(-1),
                "w_rgb": w_rgb.view(-1), "w_geo": w_geo.view(-1)}


class ConcatBalanced(nn.Module):       # E4 balanced (aux-supervised concatenation baseline)
    def __init__(self, cfg):
        super().__init__()
        mc = cfg["model"]
        h, k = mc["hidden"], mc["num_classes"]
        self.rgb = ModResNet18(mc["pretrained"], h, mc["dropout"])
        self.geo = GeoMLP(mc["geo_dim"], h, mc["dropout"])
        self.ln_rgb = nn.LayerNorm(h)
        self.ln_geo = nn.LayerNorm(h)
        self.head = nn.Sequential(nn.Dropout(mc["dropout"]), nn.Linear(2 * h, k))
        self.head_rgb = nn.Linear(h, k)
        self.head_geo = nn.Linear(h, k)

    def backbone_params(self):
        return self.rgb.backbone_params()

    def forward(self, img, geo, m=None, c=None):
        u_rgb = self.ln_rgb(self.rgb(img))
        u_geo = self.ln_geo(self.geo(geo))
        logits = self.head(torch.cat([u_rgb, u_geo], dim=1))
        return {"logits": logits, "z_rgb": self.head_rgb(u_rgb), "z_geo": self.head_geo(u_geo)}


class UGDSFV2(nn.Module):              # E5 v2 (true zero-init MSDF + residual uncertainty-gated refinement)
    def __init__(self, cfg):
        super().__init__()
        mc = cfg["model"]
        h, k = mc["hidden"], mc["num_classes"]
        self.clamp = float(mc["logvar_clamp"])
        self.rgb = ModResNet18V2(mc["pretrained"], h, mc["dropout"])
        self.geo = GeoMLP(mc["geo_dim"], h, mc["dropout"])
        self.ln_rgb = nn.LayerNorm(h)
        self.ln_geo = nn.LayerNorm(h)
        self.head_rgb, self.head_geo = nn.Linear(h, k), nn.Linear(h, k)
        self.logvar_rgb, self.logvar_geo = nn.Linear(h, 1), nn.Linear(h, 1)
        self.gate_bias = nn.Parameter(torch.zeros(1))
        self.refine_in = nn.Linear(2 * h, h)
        self.refine_out = nn.Linear(h, h)
        nn.init.zeros_(self.refine_out.weight)
        nn.init.zeros_(self.refine_out.bias)
        self.cls = nn.Sequential(nn.LayerNorm(h), nn.Dropout(mc["dropout"]), nn.Linear(h, k))

    def backbone_params(self):
        return self.rgb.backbone_params()

    def forward(self, img, geo, m, c):
        h_rgb, h_geo = self.rgb(img), self.geo(geo)
        u_rgb, u_geo = self.ln_rgb(h_rgb), self.ln_geo(h_geo)
        s_rgb = torch.clamp(self.logvar_rgb(u_rgb), -self.clamp, self.clamp)
        s_geo = torch.clamp(self.logvar_geo(u_geo), -self.clamp, self.clamp)
        m_, c_ = m.view(-1, 1), c.view(-1, 1)
        a_rgb = torch.exp(-s_rgb)
        a_geo = m_ * torch.sqrt(c_.clamp(min=0.0)) * torch.exp(-s_geo + self.gate_bias)
        den = a_rgb + a_geo + 1e-6
        w_rgb, w_geo = a_rgb / den, a_geo / den
        delta = self.refine_out(F.gelu(self.refine_in(torch.cat([u_rgb, u_geo], dim=1))))
        h_fused = u_rgb + w_geo * delta
        return {
            "logits": self.cls(h_fused),
            "z_rgb": self.head_rgb(u_rgb),
            "z_geo": self.head_geo(u_geo),
            "s_rgb": s_rgb.view(-1),
            "s_geo": s_geo.view(-1),
            "w_rgb": w_rgb.view(-1),
            "w_geo": w_geo.view(-1),
        }


REGISTRY = {"resnet18_rgb": ResNet18RGB, "mp_mlp": MPMLP, "mod_resnet18_rgb": ModResNet18RGB,
            "concat_fusion": ConcatFusion, "concat_balanced": ConcatBalanced,
            "ug_dsf": UGDSF, "ug_dsf_v2": UGDSFV2}

USES_GEO = {"mp_mlp", "concat_fusion", "concat_balanced", "ug_dsf", "ug_dsf_v2"}


def build_model(cfg: dict) -> nn.Module:
    return REGISTRY[cfg["model"]["name"]](cfg)


def count_params(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6
