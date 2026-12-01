"""Pencatatan absensi di memori (list/dict) + ekspor CSV opsional."""
import csv
from datetime import datetime
from pathlib import Path

CSV_FIELDS = ["nama", "waktu", "skor_kemiripan", "sumber"]


class StreakConfirmer:
    """Mengurangi salah catat: nama baru dicatat jika terlihat N pemrosesan berturut-turut."""

    def __init__(self, required: int = 3):
        self.required = max(1, required)
        self._streak = {}

    def update(self, names_seen: set) -> list:
        for n in list(self._streak):
            if n not in names_seen:
                del self._streak[n]
        confirmed = []
        for n in names_seen:
            self._streak[n] = self._streak.get(n, 0) + 1
            if self._streak[n] == self.required:
                confirmed.append(n)
        return confirmed


class AttendanceLog:
    def __init__(self):
        self.records = []        # list of dict, urut waktu
        self._present = {}       # nama -> record pertama (1 orang dicatat 1x per sesi)
        self.unknown_detections = 0

    def mark(self, name: str, score: float, source: str, when: datetime = None) -> bool:
        """True jika baru dicatat, False jika orang itu sudah tercatat di sesi ini."""
        if name in self._present:
            return False
        when = when or datetime.now()
        record = {
            "nama": name,
            "waktu": when.strftime("%Y-%m-%d %H:%M:%S"),
            "skor_kemiripan": round(float(score), 3),
            "sumber": source,
        }
        self.records.append(record)
        self._present[name] = record
        return True

    def mark_unknown(self) -> None:
        self.unknown_detections += 1

    def summary(self, registered_names) -> str:
        absent = [n for n in registered_names if n not in self._present]
        lines = ["", "=" * 52, "RINGKASAN ABSENSI (sesi ini, hanya di memori)", "=" * 52]
        lines.append(f"Hadir ({len(self.records)}):")
        lines += [f"  {i}. {r['nama']}  {r['waktu']}  skor={r['skor_kemiripan']}  [{r['sumber']}]"
                  for i, r in enumerate(self.records, 1)] or ["  (belum ada)"]
        lines.append(f"Belum terdeteksi ({len(absent)}): {', '.join(absent) if absent else '-'}")
        lines.append(f"Kemunculan wajah tidak dikenal: {self.unknown_detections} "
                     "(jumlah deteksi, bukan jumlah orang)")
        lines.append("Catatan: 'Belum terdeteksi' BUKAN berarti pasti tidak hadir.")
        return "\n".join(lines)

    def export_csv(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig agar rapi di Excel
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(self.records)
        return path
