"""Load exported model bundles and run inference (single image or batch).

A *bundle* is a self-contained dict saved with torch.save:

    public_id / public_name / seed / format / source_run / source_best_pt_sha256
    state        compressed state dict (fp32 | fp16 | int8, see src.quantize)
    cfg          slim config (cfg["model"] + cfg["data"]["image_size"])
    scaler       GeoScaler state (14 landmark ratios)
    class_names  7 RAF-DB class names
    temperature / temperature_tb / bias_tb   post-hoc calibration from eval.json
    metrics_clean  acc / macro_f1 / ece_pre / ece_ts (from eval.json)

Quick use:

    from src.inference import ModelBundle, extract_geo
    b = ModelBundle.from_file("weights/E5_s42.pt")
    out = b.predict_image(rgb_uint8_hw3, extractor=mp_extractor)
    out["label"], out["probs"], out["w_geo"]

Extra seeds (s43/s44) live in GitHub Releases; ``ensure_weights`` downloads one and
verifies its SHA-256 against ``weights/SHA256SUMS`` before returning the path.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T

from src.data import IMAGENET_MEAN, IMAGENET_STD, GeoScaler
from src.metrics import softmax_np
from src.models import USES_GEO, build_model
from src.quantize import dequantize_state, state_nbytes
from src.stress import apply_condition

# DirectML device instances can be suspended by the driver: a TDR reset, another process tearing
# down its DML context, a GPU switch, or the machine waking from sleep. The error surfaces as
# RuntimeError("The GPU device instance has been suspended. Use GetDeviceRemovedReason ...").
# torch_directml is also not safe to drive from two threads at once (the Streamlit main thread and
# the live MJPEG worker), so every DirectML forward goes through this lock.
_DML_LOCK = threading.RLock()
_RESET_HINTS = (
    "device instance has been suspended",
    "device removed",
    "dxgi_error_device_removed",
    "dxgi_error_device_hung",
    "dxgi_error_device_reset",
    "0x887a0005",
    "0x887a0006",
    "0x887a0007",
)


def is_device_reset(exc: BaseException) -> bool:
    """True when a RuntimeError looks like a lost DirectML/CUDA device context."""
    msg = str(exc).lower()
    return any(h in msg for h in _RESET_HINTS)

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"

CLASS_NAMES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]

# GitHub Releases location for extra seeds (filled when the repo is published).
RELEASE_REPO = "darrr1808/josjis-fer"
RELEASE_TAG = "v1.0-weights"
BUNDLE_VERSION = 1


# --------------------------------------------------------------------------- files
def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checksums(weights_dir: Path | None = None) -> dict[str, str]:
    """Read weights/SHA256SUMS -> {filename: sha256}."""
    wd = Path(weights_dir or WEIGHTS_DIR)
    p = wd / "SHA256SUMS"
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].lstrip("*")] = parts[0]
    return out


def ensure_weights(public_id: str, seed: int = 42, weights_dir: Path | None = None,
                   allow_download: bool = True, repo: str = RELEASE_REPO,
                   tag: str = RELEASE_TAG, timeout: int = 180) -> Path:
    """Return the path of weights/<public_id>_s<seed>.pt, downloading from the
    GitHub Release if it is not present locally. SHA-256 is verified when the
    filename is listed in weights/SHA256SUMS."""
    wd = Path(weights_dir or WEIGHTS_DIR)
    wd.mkdir(parents=True, exist_ok=True)
    name = f"{public_id}_s{seed}.pt"
    target = wd / name
    sums = load_checksums(wd)

    if target.exists():
        if name in sums and sha256_file(target) != sums[name]:
            raise ValueError(f"checksum mismatch for existing {target} — delete it and retry")
        return target

    if not allow_download:
        raise FileNotFoundError(target)

    url = f"https://github.com/{repo}/releases/download/{tag}/{name}"
    part = target.with_suffix(".pt.part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(part, "wb") as f:
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        part.unlink(missing_ok=True)
        raise FileNotFoundError(
            f"{name} is not in weights/ and could not be downloaded from {url} ({e})"
        ) from e

    if name in sums:
        got = sha256_file(part)
        if got != sums[name]:
            part.unlink(missing_ok=True)
            raise ValueError(f"checksum mismatch for downloaded {name}: {got} != {sums[name]}")
    os.replace(part, target)
    return target


# ----------------------------------------------------------------------- transforms
def build_eval_transform(image_size: int = 224):
    return T.Compose([T.ToPILImage(), T.Resize((image_size, image_size)), T.ToTensor(),
                      T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def extract_geo(rgb: np.ndarray, extractor, scaler: GeoScaler):
    """MediaPipe on one RGB uint8 image -> (66-d scaled geo vector, m, c, raw dict)."""
    out = extractor(rgb)
    m = float(out["detected"])
    c = float(out["det_conf"]) if m else 0.0
    g = np.concatenate([np.asarray(out["blendshapes"], np.float32),
                        scaler.transform(np.asarray(out["geo"], np.float32))]).astype(np.float32)
    if m == 0.0:
        g[:] = 0.0
        c = 0.0
    return g, m, c, out


# -------------------------------------------------------------------------- bundle
class ModelBundle:
    """A trained model + its preprocessing/calibration, loaded from a weights/*.pt file."""

    def __init__(self, data: dict, path: Path | None = None):
        self.raw = data
        self.path = Path(path) if path else None
        self.public_id: str = data["public_id"]
        self.public_name: str = data.get("public_name", self.public_id)
        self.seed: int = int(data.get("seed", 42))
        self.format: str = data.get("format", "fp32")
        self.source_run: str | None = data.get("source_run")
        self.cfg: dict = data["cfg"]
        self.state: dict = data["state"]
        self.scaler = GeoScaler.from_state(data["scaler"]) if data.get("scaler") else None
        self.class_names: list[str] = data.get("class_names") or CLASS_NAMES
        self.temperature: float = float(data.get("temperature", 1.0) or 1.0)
        self.temperature_tb = data.get("temperature_tb")
        self.bias_tb = data.get("bias_tb")
        self.metrics_clean: dict = data.get("metrics_clean") or {}
        self.compression: dict = data.get("compression") or {}
        self.image_size: int = int((self.cfg.get("data") or {}).get("image_size", 224))
        self.geo_dim: int = int(self.cfg["model"].get("geo_dim", 66))
        self.model_name: str = self.cfg["model"]["name"]
        self.uses_geo: bool = self.model_name in USES_GEO
        self._model: torch.nn.Module | None = None
        self._tf = None
        self._bound_device: str | None = None   # device the module currently lives on
        self._disabled_device: str | None = None  # device that was reset -> stay on CPU
        self.device_note: str | None = None     # human-readable note shown in the app

    # -- loading -------------------------------------------------------------
    @classmethod
    def from_file(cls, path: Path | str, verify: bool = True) -> "ModelBundle":
        path = Path(path)
        if verify and path.name in load_checksums(path.parent):
            if sha256_file(path) != load_checksums(path.parent)[path.name]:
                raise ValueError(f"checksum mismatch for {path} — corrupt or tampered file")
        # Trusted artifact: written by scripts/export_bundles.py in this repo (or a
        # release asset whose SHA-256 was verified above). It contains only tensors
        # + plain dicts/lists, no custom classes.
        data = torch.load(path, map_location="cpu", weights_only=False)
        return cls(data, path)

    @property
    def model(self) -> torch.nn.Module:
        if self._model is None:
            m = build_model(self.cfg)
            m.load_state_dict(dequantize_state(self.state))
            m.eval()
            self._model = m
        return self._model

    def num_params(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def storage_bytes(self) -> int:
        return int(state_nbytes(self.state))

    # -- inference -----------------------------------------------------------
    def predict_tensor(self, img: torch.Tensor, geo: torch.Tensor | None = None,
                       m: torch.Tensor | None = None, c: torch.Tensor | None = None,
                       device: str | torch.device = "cpu") -> dict[str, np.ndarray]:
        model = self.model.eval()
        want = str(device)
        if self._disabled_device is not None and self._disabled_device == want:
            want = "cpu"  # this device was reset earlier in this process — stay on CPU
        B = img.shape[0]
        if geo is None:
            geo = torch.zeros(B, self.geo_dim)
        if m is None:
            m = torch.ones(B)
        if c is None:
            c = torch.ones(B)

        def _run(where: str):
            lock = _DML_LOCK if torch.device(where).type == "privateuseone" else contextlib.nullcontext()
            with torch.no_grad(), lock:
                return model(img.to(where), geo.to(where), m.to(where), c.to(where))

        try:
            if self._bound_device != want:
                # move weights once per device: on DirectML every .to() call costs ~1.5 ms
                lock = _DML_LOCK if torch.device(want).type == "privateuseone" else contextlib.nullcontext()
                with lock:
                    model = model.to(want)
                self._bound_device = want
            out = _run(want)
        except RuntimeError as e:
            if not is_device_reset(e) or torch.device(want).type == "cpu":
                raise
            # The GPU device was suspended/reset. Drop the (possibly half-moved) module, rebuild
            # it from the fp32 state on the CPU and keep serving instead of crashing the page.
            self._disabled_device = want
            self.device_note = (f"{want} was reset by the GPU driver — running on CPU. "
                                "Restart the app to get the GPU back.")
            self._model = None
            model = self.model.eval()
            self._bound_device = "cpu"
            out = _run("cpu")
        res = {"logits": out["logits"].float().cpu().numpy()}
        for k in ("w_geo", "w_rgb", "s_rgb", "s_geo"):
            if k in out:
                res[k] = out[k].float().cpu().numpy()
        return res

    def prepare_image(self, rgb: np.ndarray, extractor=None, condition: str = "clean") -> dict:
        """CPU half of inference: condition -> transform -> MediaPipe geometry features.

        Returns a dict consumed by ``infer_prepared``. Splitting the two halves lets the live
        worker overlap the CPU pipeline (camera / MediaPipe) with the GPU forward pass.
        """
        img = apply_condition(rgb, condition) if condition and condition != "clean" else rgb
        if self._tf is None:
            self._tf = build_eval_transform(self.image_size)
        x = self._tf(np.ascontiguousarray(img)).unsqueeze(0)

        mp_out = None
        if self.uses_geo:
            if extractor is None:
                raise ValueError("this model uses the geometric stream; pass a MediaPipeExtractor")
            g, mm, cc, mp_out = extract_geo(img, extractor, self.scaler)
        else:
            g, mm, cc = np.zeros(self.geo_dim, np.float32), 1.0, 1.0
        return {"x": x, "g": g, "m": mm, "c": cc, "mp": mp_out}

    def infer_prepared(self, prep: dict, device: str | torch.device = "cpu",
                       temperature: float | None = None) -> dict:
        """GPU half: run the model on a prepared sample and build the prediction dict."""
        g, mm, cc = prep["g"], prep["m"], prep["c"]
        res = self.predict_tensor(prep["x"], torch.from_numpy(g)[None], torch.tensor([mm]),
                                  torch.tensor([cc]), device)
        logits = res["logits"][0]
        T_ = float(temperature if temperature is not None else self.temperature)
        probs = softmax_np(logits[None], T_)[0]
        pred = int(np.argmax(logits))
        out = {
            "logits": logits,
            "probs": probs,
            "probs_raw": softmax_np(logits[None], 1.0)[0],
            "pred": pred,
            "label": self.class_names[pred],
            "confidence": float(probs[pred]),
            "temperature": T_,
            "m": float(mm),
            "c": float(cc),
            "geo_vector": g,
            "uses_geo": self.uses_geo,
        }
        for k in ("w_geo", "w_rgb", "s_rgb", "s_geo"):
            if k in res:
                out[k] = float(res[k][0])
        if prep.get("mp") is not None:
            out["mp"] = prep["mp"]
        return out

    def predict_image(self, rgb: np.ndarray, extractor=None, condition: str = "clean",
                      device: str | torch.device = "cpu", temperature: float | None = None) -> dict:
        """One RGB uint8 image (H, W, 3) -> probs, label, gate values and extras."""
        prep = self.prepare_image(rgb, extractor=extractor, condition=condition)
        return self.infer_prepared(prep, device=device, temperature=temperature)
