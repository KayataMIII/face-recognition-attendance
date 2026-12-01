"""Uji logika inti TANPA model/gambar (embedding sintetis). Jalankan dari root proyek:
    python -m unittest discover -s tests -t . -v
"""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.attendance import AttendanceLog, StreakConfirmer
from src.matcher import cosine_similarity, match
from src.registry import FaceRegistry


def vec(*values):
    return np.array(values, dtype=np.float32)


class TestMatcher(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(cosine_similarity(vec(1, 0), vec(1, 0)), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity(vec(1, 0), vec(0, 1)), 0.0, places=5)
        self.assertEqual(cosine_similarity(vec(0, 0), vec(1, 0)), 0.0)

    def test_known_and_unknown(self):
        reg = FaceRegistry()
        reg.add("Budi", vec(1, 0, 0))
        reg.add("Siti", vec(0, 1, 0))
        r = match(vec(0.95, 0.05, 0), reg.samples, threshold=0.5)
        self.assertTrue(r.is_known)
        self.assertEqual(r.name, "Budi")
        r = match(vec(0, 0, 1), reg.samples, threshold=0.5)
        self.assertFalse(r.is_known)
        self.assertEqual(r.name, "Tidak dikenal")

    def test_empty_registry(self):
        r = match(vec(1, 0), {}, threshold=0.3)
        self.assertFalse(r.is_known)


class TestAttendance(unittest.TestCase):
    def test_no_duplicates(self):
        log = AttendanceLog()
        self.assertTrue(log.mark("Budi", 0.8, "a.jpg"))
        self.assertFalse(log.mark("Budi", 0.9, "b.jpg"))
        self.assertEqual(len(log.records), 1)

    def test_summary_lists_absent(self):
        log = AttendanceLog()
        log.mark("Budi", 0.8, "a.jpg")
        text = log.summary(["Budi", "Siti"])
        self.assertIn("Belum terdeteksi (1): Siti", text)

    def test_export_csv(self):
        log = AttendanceLog()
        log.mark("Budi", 0.8123, "a.jpg")
        with tempfile.TemporaryDirectory() as tmp:
            path = log.export_csv(Path(tmp) / "x.csv")
            with open(path, encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(rows[0]["nama"], "Budi")
        self.assertEqual(rows[0]["skor_kemiripan"], "0.812")

    def test_streak(self):
        c = StreakConfirmer(required=3)
        self.assertEqual(c.update({"Budi"}), [])
        self.assertEqual(c.update({"Budi"}), [])
        self.assertEqual(c.update({"Budi"}), ["Budi"])
        self.assertEqual(c.update({"Budi"}), [])      # tidak diulang
        c.update(set())                               # hilang -> streak reset
        self.assertEqual(c.update({"Budi"}), [])


if __name__ == "__main__":
    unittest.main()
