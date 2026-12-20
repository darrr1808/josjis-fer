"""Hardware-aware inference runtime (app + live camera + standalone demos).

Pick the best torch device for the current machine in a fixed ladder:

    1. CUDA      torch.cuda + torch.version.cuda          -> "NVIDIA RTX ... · CUDA"
    2. ROCm      torch.cuda + torch.version.hip           -> "AMD Radeon ... · ROCm (HIP)"
    3. DirectML  torch_directml adapters (any DX12 GPU: AMD / NVIDIA / Intel)
                 discrete adapters first, then integrated ones (measured ~38 ms/img
                 on the iGPU vs ~60 ms on the CPU), CPU only as the last resort
    4. MPS       Apple Silicon
    5. CPU       always available (torch threads = physical cores)

`resolve("auto")` never raises: it always ends at the CPU profile.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import torch

_INTEGRATED_HINTS = (
    "radeon(tm) graphics", "radeon graphics", "uhd graphics", "iris", "hd graphics",
    "intel(r) graphics", "microsoft basic", "llvmpipe", "swiftshader", "vega ",
)
_DISCRETE_HINTS = (
    "rtx", "gtx", "geforce", "quadro", "titan", "radeon rx", "radeon pro", " rx ",
    "arc a", "arc b", "arc pro",
)


@dataclass(frozen=True)
class DeviceProfile:
    key: str        # "cuda:0" | "rocm:0" | "dml:0" | "dml:1" | "mps" | "cpu"
    backend: str    # "CUDA" | "ROCm (HIP)" | "DirectML" | "MPS" | "CPU"
    name: str       # adapter name / "8 threads"
    label: str      # "AMD Radeon RX 6700S · DirectML"
    index: int | None
    kind: str       # "discrete" | "integrated" | "unknown" | "cpu"
    fp16: bool      # half precision is worth offering on this device

    def as_dict(self) -> dict:
        return asdict(self)

    def device(self):
        """torch device object accepted by model.to(...) / tensor.to(...)."""
        if self.backend == "DirectML":
            import torch_directml
            return torch_directml.device(int(self.index or 0))
        if self.key.startswith(("cuda", "rocm")):
            return torch.device(f"cuda:{int(self.index or 0)}")
        if self.key == "mps":
            return torch.device("mps")
        return torch.device("cpu")


def _clean(name: str) -> str:
    return str(name).replace("\x00", "").strip()


def classify_adapter(name: str) -> str:
    """'discrete' | 'integrated' | 'unknown' from a DirectML adapter name."""
    low = name.lower()
    if any(h in low for h in _INTEGRATED_HINTS):
        return "integrated"
    if any(h in low for h in _DISCRETE_HINTS):
        return "discrete"
    return "unknown"


def cuda_profiles() -> list[DeviceProfile]:
    try:
        if not torch.cuda.is_available():
            return []
    except Exception:  # noqa: BLE001
        return []
    hip = getattr(torch.version, "hip", None)
    backend = "ROCm (HIP)" if hip else "CUDA"
    prefix = "rocm" if hip else "cuda"
    out: list[DeviceProfile] = []
    try:
        n = int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        n = 1
    for i in range(n):
        try:
            name = _clean(torch.cuda.get_device_name(i))
        except Exception:  # noqa: BLE001
            name = f"{backend} device {i}"
        out.append(DeviceProfile(key=f"{prefix}:{i}", backend=backend, name=name,
                                 label=f"{name} · {backend}", index=i, kind="discrete",
                                 fp16=True))
    return out


def dml_profiles() -> list[DeviceProfile]:
    try:
        import torch_directml
        n = int(torch_directml.device_count())
    except Exception:  # noqa: BLE001
        return []
    out: list[DeviceProfile] = []
    for i in range(n):
        try:
            name = _clean(torch_directml.device_name(i)) or f"DirectML adapter {i}"
        except Exception:  # noqa: BLE001
            name = f"DirectML adapter {i}"
        kind = classify_adapter(name)
        out.append(DeviceProfile(key=f"dml:{i}", backend="DirectML", name=name,
                                 label=f"{name} · DirectML", index=i, kind=kind, fp16=True))
    return out


def mps_profiles() -> list[DeviceProfile]:
    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return [DeviceProfile(key="mps", backend="MPS", name="Apple GPU",
                                  label="Apple GPU · MPS", index=0, kind="discrete", fp16=True)]
    except Exception:  # noqa: BLE001
        pass
    return []


def cpu_profile() -> DeviceProfile:
    try:
        threads = int(torch.get_num_threads())
    except Exception:  # noqa: BLE001
        threads = 0
    name = f"{threads} threads" if threads else "torch default"
    return DeviceProfile(key="cpu", backend="CPU", name=name, label=f"CPU ({name})",
                         index=None, kind="cpu", fp16=False)


@lru_cache(maxsize=1)
def available_devices() -> tuple[DeviceProfile, ...]:
    """All usable devices, in preference order (best first, CPU last). Probed once."""
    return (*cuda_profiles(), *dml_profiles(), *mps_profiles(), cpu_profile())


def resolve(preference: str = "auto") -> DeviceProfile:
    """Pick a device profile. preference: 'auto' | 'cpu' | 'cuda' | 'rocm' | 'dml' |
    'dml:N' | 'cuda:N' | 'rocm:N' | 'mps'. Unknown keys fall back to auto."""
    profs = available_devices()
    pref = (preference or "auto").strip().lower()
    if pref and pref != "auto":
        for p in profs:
            if p.key == pref:
                return p
        base = pref.split(":")[0]
        for key in (("cuda", "rocm") if base == "cuda" else (base,)):
            for p in profs:
                if p.key.split(":")[0] == key:
                    return p
    # auto ladder: CUDA/ROCm GPU -> discrete DirectML -> integrated DirectML -> MPS -> CPU.
    # An integrated DirectML adapter still beats the CPU on this CNN (measured 38 vs 60 ms/img),
    # so it is preferred over CPU when no discrete GPU is present (e.g. a laptop in Eco mode).
    for p in profs:
        if p.key.startswith(("rocm:", "cuda:")):
            return p
    for p in profs:
        if p.key.startswith("dml:") and p.kind != "integrated":
            return p
    for p in profs:
        if p.key.startswith("dml:"):
            return p
    for p in profs:
        if p.key == "mps":
            return p
    return profs[-1]


def torch_device_for(preference: str = "auto"):
    """torch device object for a preference string (see resolve)."""
    return resolve(preference).device()


def device_label(preference: str = "auto") -> str:
    return resolve(preference).label


if __name__ == "__main__":  # python -m src.runtime  -> device table for this machine
    for _p in available_devices():
        print(f"{_p.key:<8s} | {_p.label} | {_p.kind}")
    _a = resolve("auto")
    print(f"auto     -> {_a.key}   {_a.label}")
