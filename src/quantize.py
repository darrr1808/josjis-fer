"""Weight-only checkpoint compression (fp16 / per-channel INT8) for shipping bundles.

Both formats are *storage* formats. Weights are dequantized to float32 when the model
is built, so inference math is identical to the verified FP32 evaluation. Only the
serialized file is smaller.

  fp16 : every floating tensor cast to float16 (int64 buffers such as
         BatchNorm.num_batches_tracked are left untouched).
  int8 : symmetric per-output-channel quantization of large 2-D+ weight matrices
         (Conv2d / Linear), i.e. one float32 scale per row. Small tensors — biases,
         BatchNorm / LayerNorm parameters and running stats, UG-DSF's 256->1 gate
         heads — stay float32. Nothing is fused, so BatchNorm statistics are untouched.

Layout of one quantized entry inside a state dict:

    {"__qint8__": True, "q": int8 tensor (same shape as the weight),
     "scale": float32 tensor (out_features,), "axis": 0}
"""
from __future__ import annotations

import torch

Q_MARKER = "__qint8__"
MIN_INT8_NUMEL = 1024  # tiny matrices below this are left in float32


def compress_state(state: dict, fmt: str) -> dict:
    """Return a copy of `state` compressed to `fmt` ('fp32' | 'fp16' | 'int8')."""
    fmt = (fmt or "fp32").lower()
    if fmt in ("fp32", "none", "raw"):
        return dict(state)

    if fmt == "fp16":
        out = {}
        for k, v in state.items():
            if torch.is_tensor(v) and v.is_floating_point():
                out[k] = v.detach().to(torch.float16)
            else:
                out[k] = v.detach().clone() if torch.is_tensor(v) else v
        return out

    if fmt == "int8":
        out = {}
        for k, v in state.items():
            if (torch.is_tensor(v) and v.is_floating_point()
                    and v.ndim >= 2 and v.numel() >= MIN_INT8_NUMEL):
                w = v.detach().float()
                flat = w.reshape(w.shape[0], -1)
                amax = flat.abs().amax(dim=1).clamp(min=1e-8)
                scale = (amax / 127.0).to(torch.float32)
                q = torch.round(flat / scale[:, None]).clamp(-127, 127).to(torch.int8)
                out[k] = {Q_MARKER: True, "q": q.reshape(w.shape), "scale": scale, "axis": 0}
            elif torch.is_tensor(v):
                out[k] = v.detach().clone()
            else:
                out[k] = v
        return out

    raise ValueError(f"unknown compression format {fmt!r}")


def dequantize_state(state: dict) -> dict:
    """Expand a compressed state dict back to a plain float32 state dict."""
    out = {}
    for k, v in state.items():
        if isinstance(v, dict) and v.get(Q_MARKER):
            q, s = v["q"], v["scale"].float()
            out[k] = q.float() * s.reshape((-1,) + (1,) * (q.ndim - 1))
        elif torch.is_tensor(v) and v.is_floating_point():
            out[k] = v.float()
        elif torch.is_tensor(v):
            out[k] = v
        else:
            out[k] = v
    return out


def state_nbytes(state: dict) -> int:
    """Raw tensor payload size (bytes) of a (possibly compressed) state dict."""
    total = 0
    for v in state.values():
        if isinstance(v, dict) and v.get(Q_MARKER):
            total += v["q"].numel() * v["q"].element_size()
            total += v["scale"].numel() * v["scale"].element_size()
        elif torch.is_tensor(v):
            total += v.numel() * v.element_size()
    return total
