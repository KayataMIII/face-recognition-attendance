"""Pembungkus detektor (YuNet) dan pembuat embedding (SFace) bawaan OpenCV.

Tidak butuh dlib / TensorFlow / PyTorch -> mudah dipasang di Colab maupun Windows.
"""
import cv2
import numpy as np

from . import config


class FaceEngine:
    def __init__(self, detector_path=config.DETECTOR_MODEL, recognizer_path=config.RECOGNIZER_MODEL):
        if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
            raise RuntimeError(
                f"OpenCV {cv2.__version__} terlalu lama. Jalankan: pip install -U opencv-python"
            )
        for p in (detector_path, recognizer_path):
            if not p.exists():
                raise FileNotFoundError(f"Model tidak ditemukan: {p}")
        self.detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320),
            config.DETECTION_SCORE_THRESHOLD, config.NMS_THRESHOLD, config.TOP_K,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")

    def detect(self, image) -> list:
        """Mengembalikan list baris wajah (x, y, w, h, 5 landmark, skor)."""
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        return [] if faces is None else list(faces)

    def embed(self, image, face_row) -> np.ndarray:
        """Meluruskan (align) wajah lalu menghasilkan vektor 128 dimensi."""
        aligned = self.recognizer.alignCrop(image, face_row)
        feature = self.recognizer.feature(aligned)
        return np.asarray(feature, dtype=np.float32).flatten()
