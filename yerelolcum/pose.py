"""MediaPipe Pose Landmarker ile iskelet noktaları ve kişi maskesi (tamamen yerel)."""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# MediaPipe nokta indeksleri
NOSE, MOUTH_L, MOUTH_R = 0, 9, 10
SHOULDER_L, SHOULDER_R = 11, 12
ELBOW_L, ELBOW_R = 13, 14
WRIST_L, WRIST_R = 15, 16
HIP_L, HIP_R = 23, 24
KNEE_L, KNEE_R = 25, 26
ANKLE_L, ANKLE_R = 27, 28

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_heavy.task"


@dataclass
class PoseResult:
    image: np.ndarray        # BGR görüntü
    mask: np.ndarray         # bool, H x W
    points: np.ndarray       # 33 x 2 piksel koordinatı (x, y)
    visibility: np.ndarray   # 33
    n_people: int

    def pt(self, i: int) -> np.ndarray:
        return self.points[i]

    def mid(self, i: int, j: int) -> np.ndarray:
        return (self.points[i] + self.points[j]) / 2.0


@contextlib.contextmanager
def _quiet():
    """MediaPipe/LiteRT'nin C++ kaynaklı günlük satırlarını gizler.

    Ayrıntılı çıktı için: YERELOLCUM_AYRINTI=1
    """
    if os.environ.get("YERELOLCUM_AYRINTI") == "1":
        yield
        return
    saved = [os.dup(1), os.dup(2)]
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in saved + [devnull]:
            os.close(fd)


class PoseDetector:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL):
        with _quiet():
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core import base_options

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {model_path}\n"
                "Kurulum için: ./scripts/model_indir.sh"
            )
        opts = vision.PoseLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            num_poses=2,  # birden fazla kişiyi yakalayıp uyarmak için
            output_segmentation_masks=True,
        )
        with _quiet():
            self._landmarker = vision.PoseLandmarker.create_from_options(opts)

    def close(self) -> None:
        with _quiet():
            self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def detect(self, image_path: Path | str) -> PoseResult | None:
        import mediapipe as mp

        bgr = load_image(image_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with _quiet():
            res = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.pose_landmarks:
            return None
        h, w = bgr.shape[:2]
        lms = res.pose_landmarks[0]
        pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=float)
        vis = np.array([lm.visibility if lm.visibility is not None else 1.0 for lm in lms], dtype=float)
        mask = res.segmentation_masks[0].numpy_view()
        mask = np.squeeze(mask) > 0.5
        mask = _largest_component(mask)
        return PoseResult(bgr, mask, pts, vis, len(res.pose_landmarks))


def load_image(path: Path | str) -> np.ndarray:
    """JPG/PNG/HEIC görüntüyü BGR olarak okur; EXIF yönünü uygular."""
    from PIL import Image, ImageOps

    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:  # HEIC desteği isteğe bağlı
        pass
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Görüntü okunamadı: {path} ({e})") from e


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Gürültüyü atmak için en büyük bağlı bileşeni tutar."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == k
