"""MediaPipe FaceLandmarker feature definitions: 52 blendshapes, 14 geometric ratios,
and exact left/right mirror index maps used by synchronized horizontal flips.

Left/Right in MediaPipe names refers to the SUBJECT's side. After a horizontal image flip,
the subject's left becomes the subject's right, so every *Left feature swaps with its *Right
twin (this includes directional ones like jawLeft/jawRight and eyeLookInLeft/eyeLookInRight).
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

# Official MediaPipe blendshape order (category index 0..51).
BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]
assert len(BLENDSHAPE_NAMES) == 52

GEO_NAMES = [
    "ear_right", "ear_left", "mar", "brow_eye_right", "brow_eye_left",
    "brow_inner_right", "brow_inner_left", "mouth_corner_elev_right", "mouth_corner_elev_left",
    "mouth_width", "nose_chin", "brow_gap", "lip_open_outer", "nose_upperlip",
]
assert len(GEO_NAMES) == 14


def _swap_name(n: str) -> str:
    if "Left" in n:
        return n.replace("Left", "Right")
    if "Right" in n:
        return n.replace("Right", "Left")
    if n.endswith("_left"):
        return n[:-5] + "_right"
    if n.endswith("_right"):
        return n[:-6] + "_left"
    return n


def _mirror_index(names: list[str]) -> np.ndarray:
    pos = {n: i for i, n in enumerate(names)}
    idx = np.array([pos[_swap_name(n)] for n in names], dtype=np.int64)
    assert np.array_equal(idx[idx], np.arange(len(names))), "mirror map must be an involution"
    return idx


BS_MIRROR = _mirror_index(BLENDSHAPE_NAMES)
GEO_MIRROR = _mirror_index(GEO_NAMES)
FEAT_MIRROR = np.concatenate([BS_MIRROR, 52 + GEO_MIRROR])  # for the 66-d vector

# --- landmark indices (MediaPipe 478-point mesh; "right" = subject's right = image left) ---
R_EYE = dict(outer=33, inner=133, top=159, bottom=145, p2=160, p6=144, p3=158, p5=153)
L_EYE = dict(outer=263, inner=362, top=386, bottom=374, p2=385, p6=380, p3=387, p5=373)
R_BROW_MID, L_BROW_MID = 105, 334
R_BROW_IN, L_BROW_IN = 107, 336
MOUTH_R, MOUTH_L = 61, 291
LIP_UP_IN, LIP_LO_IN = 13, 14
LIP_UP_OUT, LIP_LO_OUT = 0, 17
NOSE_TIP, CHIN = 1, 152


def geo_ratios(lm: np.ndarray) -> np.ndarray:
    """lm: (478, 2) pixel coordinates. Returns 14 scale-invariant ratios (IOD normalised)."""
    d = lambda a, b: float(np.linalg.norm(lm[a] - lm[b]))  # noqa: E731
    iod = d(R_EYE["outer"], L_EYE["outer"]) + 1e-6

    def ear(e):
        return (d(e["p2"], e["p6"]) + d(e["p3"], e["p5"])) / (2.0 * d(e["outer"], e["inner"]) + 1e-6)

    # face frame: x along subject-right-eye -> subject-left-eye, y perpendicular (image-down)
    ex = lm[L_EYE["outer"]] - lm[R_EYE["outer"]]
    ex = ex / (np.linalg.norm(ex) + 1e-6)
    ey = np.array([-ex[1], ex[0]])
    mid = (lm[LIP_UP_IN] + lm[LIP_LO_IN]) / 2.0

    def elev(i):  # positive = corner raised above lip midline
        return float((mid - lm[i]) @ ey) / iod

    return np.array([
        ear(R_EYE), ear(L_EYE),
        d(LIP_UP_IN, LIP_LO_IN) / (d(MOUTH_R, MOUTH_L) + 1e-6),
        d(R_BROW_MID, R_EYE["top"]) / iod, d(L_BROW_MID, L_EYE["top"]) / iod,
        d(R_BROW_IN, R_EYE["inner"]) / iod, d(L_BROW_IN, L_EYE["inner"]) / iod,
        elev(MOUTH_R), elev(MOUTH_L),
        d(MOUTH_R, MOUTH_L) / iod,
        d(NOSE_TIP, CHIN) / iod,
        d(R_BROW_IN, L_BROW_IN) / iod,
        d(LIP_UP_OUT, LIP_LO_OUT) / iod,
        d(NOSE_TIP, LIP_UP_OUT) / iod,
    ], dtype=np.float32)


LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/latest/face_landmarker.task")
DETECTOR_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")


def ensure_asset(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size < 1000:
        print(f"[assets] downloading {url} -> {dest}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest


class MediaPipeExtractor:
    """FaceLandmarker (blendshapes + 478 landmarks) + BlazeFace short-range for det_conf.

    FaceLandmarker exposes no detection score, so `det_conf` = BlazeFace score on the same
    padded image, floored at min_face_detection_confidence (0.2) when the landmarker found a
    face but BlazeFace did not. Undetected -> det_conf = 0, all features zero.
    """

    def __init__(self, assets_dir: Path, pad_frac: float = 0.20, upscale: int = 256,
                 min_conf: float = 0.2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.pad_frac, self.upscale, self.min_conf = pad_frac, upscale, min_conf
        lm_path = ensure_asset(LANDMARKER_URL, assets_dir / "face_landmarker.task")
        det_path = ensure_asset(DETECTOR_URL, assets_dir / "blaze_face_short_range.tflite")
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(lm_path)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=min_conf, min_face_presence_confidence=min_conf,
            output_face_blendshapes=True))
        self.detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(det_path)),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.05))

    def prep(self, rgb: np.ndarray) -> np.ndarray:
        """20% reflect border pad (MediaPipe input ONLY), then upscale for the detector."""
        h, w = rgb.shape[:2]
        p = int(round(self.pad_frac * max(h, w)))
        img = cv2.copyMakeBorder(rgb, p, p, p, p, cv2.BORDER_REFLECT_101)
        if self.upscale and max(img.shape[:2]) < self.upscale:
            img = cv2.resize(img, (self.upscale, self.upscale), interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(img)

    def __call__(self, rgb: np.ndarray) -> dict:
        img = self.prep(rgb)
        mpimg = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=img)
        res = self.landmarker.detect(mpimg)
        out = {"blendshapes": np.zeros(52, np.float32), "geo": np.zeros(14, np.float32),
               "detected": 0, "det_conf": 0.0}
        if not res.face_landmarks:
            return out
        H, W = img.shape[:2]
        lm = np.array([[p.x * W, p.y * H] for p in res.face_landmarks[0]], dtype=np.float32)
        bs = np.zeros(52, np.float32)
        if res.face_blendshapes:
            for c in res.face_blendshapes[0]:
                bs[c.index] = float(c.score)
        det = self.detector.detect(mpimg)
        score = max((d.categories[0].score for d in det.detections), default=0.0)
        out.update(blendshapes=np.clip(bs, 0, 1), geo=geo_ratios(lm), detected=1,
                   det_conf=float(max(score, self.min_conf)))
        return out

    def detect_box(self, rgb: np.ndarray, min_score: float = 0.5):
        """BlazeFace short-range bbox in ORIGINAL image coords -> (x0, y0, x1, y1, score).

        Runs on the same padded/upscaled image the extractor feeds the models and maps
        the box back through the padding and (optional) 256x256 upscale. Used by the
        live-camera pipeline to crop a face out of a webcam frame before the model sees
        it (RAF-DB images are already aligned 100x100 crops). Returns None when no face
        is found or the best score is below min_score.
        """
        h, w = rgb.shape[:2]
        pad = int(round(self.pad_frac * max(h, w)))
        img = self.prep(rgb)
        H, W = img.shape[:2]
        mpimg = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=img)
        det = self.detector.detect(mpimg)
        if not det.detections:
            return None
        best = max(det.detections, key=lambda d: float(d.categories[0].score))
        score = float(best.categories[0].score)
        if score < min_score:
            return None
        bb = best.bounding_box
        sx = (w + 2 * pad) / float(W)
        sy = (h + 2 * pad) / float(H)
        x0 = bb.origin_x * sx - pad
        y0 = bb.origin_y * sy - pad
        x1 = x0 + bb.width * sx
        y1 = y0 + bb.height * sy
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(w), x1), min(float(h), y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        return (x0, y0, x1, y1, score)

    def close(self):
        self.landmarker.close()
        self.detector.close()
