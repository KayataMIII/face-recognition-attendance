"""Registri wajah TERDAFTAR yang hanya hidup di memori (hilang saat program berhenti)."""
from pathlib import Path

from . import config
from .utils import load_image, resize_max_side


class FaceRegistry:
    def __init__(self):
        self.samples = {}  # {nama: [embedding, ...]}

    @property
    def names(self):
        return sorted(self.samples)

    def is_empty(self) -> bool:
        return not self.samples

    def add(self, name: str, embedding) -> None:
        self.samples.setdefault(name, []).append(embedding)

    def enroll_from_folder(self, engine, folder) -> list:
        """Baca known_faces/<Nama>/*.jpg. Mengembalikan daftar pesan laporan."""
        folder = Path(folder)
        report = []
        if not folder.is_dir():
            return [f"[ERROR] Folder tidak ditemukan: {folder}"]
        for person_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
            ok_count = 0
            images = sorted(f for f in person_dir.iterdir() if f.suffix.lower() in config.IMAGE_EXTENSIONS)
            for img_path in images:
                image = load_image(img_path)
                if image is None:
                    report.append(f"[WARN] Tidak bisa dibaca: {img_path}")
                    continue
                image = resize_max_side(image, config.MAX_IMAGE_SIDE)
                faces = engine.detect(image)
                if not faces:
                    report.append(f"[WARN] Tidak ada wajah: {img_path.name} ({person_dir.name})")
                    continue
                if len(faces) > 1:
                    report.append(f"[WARN] {len(faces)} wajah di {img_path.name}; dipakai yang terbesar")
                face = max(faces, key=lambda f: f[2] * f[3])
                self.add(person_dir.name, engine.embed(image, face))
                ok_count += 1
            if ok_count:
                report.append(f"[OK] {person_dir.name}: {ok_count} contoh wajah terdaftar")
            else:
                report.append(f"[WARN] {person_dir.name}: tidak ada contoh valid, dilewati")
        return report
