"""Fungsi bantu: baca/tulis gambar (aman untuk path Unicode di Windows) dan ubah ukuran."""
from pathlib import Path

import cv2
import numpy as np


def load_image(path):
    """Baca gambar BGR. Mengembalikan None jika gagal.
    Memakai imdecode karena cv2.imread bermasalah dengan path non-ASCII di Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def save_image(path, image) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", image)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def resize_max_side(image, max_side: int):
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    scale = max_side / longest
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
