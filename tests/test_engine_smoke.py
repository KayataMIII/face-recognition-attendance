"""Uji asap: model termuat & detektor tidak menemukan wajah di gambar kosong.
Otomatis dilewati jika model belum diunduh (jalankan main.py sekali untuk mengunduh)."""
import unittest

import numpy as np

from src import config


@unittest.skipUnless(config.DETECTOR_MODEL.exists() and config.RECOGNIZER_MODEL.exists(),
                     "Model belum diunduh")
class TestEngine(unittest.TestCase):
    def test_blank_image_has_no_face(self):
        from src.face_engine import FaceEngine
        engine = FaceEngine()
        blank = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.assertEqual(engine.detect(blank), [])


if __name__ == "__main__":
    unittest.main()
