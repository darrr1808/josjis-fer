"""Unified device helper: --device auto|dml|cuda|cpu  (auto priority: dml -> cuda -> cpu).

DirectML rules enforced here and read by the trainer:
  * no AMP / autocast on DirectML (clean FP32)
  * pin_memory=False on DirectML
  * checkpoints always saved as CPU tensors (see src/checkpoint.py)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DeviceInfo:
    device: torch.device
    kind: str          # "dml" | "cuda" | "cpu"
    name: str
    use_amp: bool      # always False on dml/cpu
    pin_memory: bool   # False on dml


def _dml_device(name_hint: str | None):
    import torch_directml  # noqa: WPS433 (optional dependency)

    n = torch_directml.device_count()
    if n == 0:
        raise RuntimeError("torch-directml found no adapters")
    names = [torch_directml.device_name(i).replace("\x00", "").strip() for i in range(n)]
    idx = 0
    if name_hint:
        hits = [i for i, nm in enumerate(names) if name_hint.lower() in nm.lower()]
        if hits:
            idx = hits[0]
        else:
            print(f"[device] WARNING: no DirectML adapter matches {name_hint!r}; adapters={names}; using 0")
    return torch_directml.device(idx), names[idx]


def get_device(kind: str = "auto", dml_name_hint: str | None = "6700S") -> DeviceInfo:
    kind = (kind or "auto").lower()
    order = ["dml", "cuda", "cpu"] if kind == "auto" else [kind]
    last_err = None
    for k in order:
        try:
            if k == "dml":
                dev, name = _dml_device(dml_name_hint)
                return DeviceInfo(dev, "dml", name, use_amp=False, pin_memory=False)
            if k == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA not available")
                return DeviceInfo(torch.device("cuda"), "cuda", torch.cuda.get_device_name(0),
                                  use_amp=False, pin_memory=True)
            if k == "cpu":
                return DeviceInfo(torch.device("cpu"), "cpu", "cpu", use_amp=False, pin_memory=False)
        except Exception as e:  # noqa: BLE001 - fall through to next backend
            last_err = e
            if kind != "auto":
                raise
    raise RuntimeError(f"No usable device: {last_err}")


def is_dml(device: torch.device) -> bool:
    return device.type == "privateuseone"
