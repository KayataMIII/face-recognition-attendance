"""Semua pengaturan di satu tempat supaya mudah diubah pemula."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
KNOWN_FACES_DIR = BASE_DIR / "known_faces"
OUTPUT_DIR = BASE_DIR / "outputs"

DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODEL_URLS = {
    DETECTOR_MODEL: f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECOGNIZER_MODEL: f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
MIN_MODEL_BYTES = 100_000  # file < 100 KB hampir pasti halaman error / pointer Git LFS

# --- Deteksi ---
DETECTION_SCORE_THRESHOLD = 0.8   # keyakinan detektor bahwa "ini wajah" (BUKAN identitas)
NMS_THRESHOLD = 0.3
TOP_K = 5000
MIN_FACE_SIZE = 60                # piksel; wajah lebih kecil diabaikan (terlalu tidak andal)
MAX_IMAGE_SIDE = 1280             # gambar besar diperkecil agar cepat

# --- Pencocokan ---
# Skor KEMIRIPAN KOSINUS (-1..1) antara dua embedding SFace. Bukan persentase/probabilitas.
# 0.363 = nilai yang disarankan dokumentasi OpenCV untuk SFace (dari benchmark umum).
# Pada data/kamera Anda nilai terbaik bisa berbeda -> uji sendiri.
MATCH_THRESHOLD = 0.363

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UNKNOWN_LABEL = "Tidak dikenal"
