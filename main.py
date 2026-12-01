"""Sistem Absensi Face Recognition - prototipe TANPA database.

Contoh:
  python main.py --mode image  --input test_images/foto.jpg
  python main.py --mode folder --input test_images
  python main.py --mode video  --input rekaman.mp4 --no-display
  python main.py --mode webcam                      (hanya di komputer lokal)
Tambahkan --export untuk menyimpan CSV (opsional), --save-annotated untuk menyimpan gambar hasil.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

from src import config
from src.attendance import AttendanceLog, StreakConfirmer
from src.face_engine import FaceEngine
from src.model_downloader import ensure_models
from src.pipeline import analyze_frame, draw_detections
from src.registry import FaceRegistry
from src.utils import load_image, resize_max_side, save_image

DISCLAIMER = (
    "PERINGATAN: ini prototipe belajar, BUKAN sistem keamanan. Pengenalan wajah bisa salah "
    "(salah kenal / gagal kenal) dan dapat dikelabui foto. Jangan dipakai untuk keputusan penting."
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Absensi face recognition (prototipe tanpa database)")
    p.add_argument("--mode", required=True, choices=["image", "folder", "video", "webcam"])
    p.add_argument("--input", help="path gambar / folder gambar / file video")
    p.add_argument("--known-dir", default=str(config.KNOWN_FACES_DIR), help="folder wajah terdaftar")
    p.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD,
                   help="ambang kemiripan kosinus (default %(default)s)")
    p.add_argument("--camera", type=int, default=0, help="indeks webcam")
    p.add_argument("--frame-step", type=int, default=2, help="proses setiap N frame (video/webcam)")
    p.add_argument("--confirm-frames", type=int, default=3,
                   help="jumlah pemrosesan berturut-turut sebelum nama dicatat (video/webcam)")
    p.add_argument("--no-display", action="store_true", help="tanpa jendela preview (mis. Colab)")
    p.add_argument("--save-annotated", action="store_true", help="simpan gambar hasil ke outputs/ (opsional)")
    p.add_argument("--export", nargs="?", const="auto", help="ekspor CSV (opsional); boleh isi path")
    return p.parse_args(argv)


def handle_detections(detections, log, source, announce=True):
    for d in detections:
        if d.result.is_known:
            if log.mark(d.result.name, d.result.score, source) and announce:
                print(f"  [HADIR] {d.result.name} (skor {d.result.score:.2f})")
        else:
            log.mark_unknown()


def run_images(paths, engine, registry, log, args):
    for path in paths:
        image = load_image(path)
        if image is None:
            print(f"[WARN] Gambar tidak bisa dibaca: {path}")
            continue
        image = resize_max_side(image, config.MAX_IMAGE_SIDE)
        detections = analyze_frame(image, engine, registry, args.threshold)
        print(f"{Path(path).name}: {len(detections)} wajah")
        for i, d in enumerate(detections, 1):
            print(f"  Wajah {i}: {d.result.name} (skor kemiripan {d.result.score:.2f}, ambang {args.threshold})")
        handle_detections(detections, log, Path(path).name)
        if args.save_annotated:
            out = config.OUTPUT_DIR / "annotated" / f"{Path(path).stem}.jpg"
            save_image(out, draw_detections(image, detections))
            print(f"  Gambar hasil: {out}")


def run_stream(source, label, engine, registry, log, args):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka {label}. Jika webcam tidak tersedia (mis. Colab), "
              "gunakan --mode image / folder / video.")
        return False
    confirmer = StreakConfirmer(args.confirm_frames)
    show = not args.no_display
    idx = 0
    print("Tekan 'q' pada jendela preview untuk berhenti." if show else "Memproses... (tanpa preview)")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % max(1, args.frame_step):
                continue
            detections = analyze_frame(frame, engine, registry, args.threshold)
            known = {d.result.name: d.result for d in detections if d.result.is_known}
            for name in confirmer.update(set(known)):
                if log.mark(name, known[name].score, label):
                    print(f"  [HADIR] {name} (skor {known[name].score:.2f})")
            log.unknown_detections += sum(1 for d in detections if not d.result.is_known)
            if show:
                try:
                    cv2.imshow("Absensi (tekan q untuk keluar)", draw_detections(frame, detections))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    print("[WARN] Jendela preview tidak didukung (OpenCV headless?). Lanjut tanpa preview.")
                    show = False
    except KeyboardInterrupt:
        print("\nDihentikan pengguna.")
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    return True


def main(argv=None) -> int:
    args = parse_args(argv)
    print(DISCLAIMER)
    try:
        ensure_models()
        engine = FaceEngine()
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    registry = FaceRegistry()
    for line in registry.enroll_from_folder(engine, args.known_dir):
        print(line)
    if registry.is_empty():
        print("[ERROR] Belum ada wajah terdaftar. Isi known_faces/<Nama>/foto.jpg (dengan persetujuan).")
        return 1
    print(f"Terdaftar: {', '.join(registry.names)}\n")

    log = AttendanceLog()
    if args.mode in ("image", "folder"):
        if not args.input:
            print("[ERROR] --input wajib untuk mode image/folder.")
            return 1
        target = Path(args.input)
        if args.mode == "image":
            paths = [target]
        else:
            paths = sorted(f for f in target.iterdir() if f.suffix.lower() in config.IMAGE_EXTENSIONS) \
                if target.is_dir() else []
        if not paths:
            print(f"[ERROR] Tidak ada gambar ditemukan di: {target}")
            return 1
        run_images(paths, engine, registry, log, args)
    elif args.mode == "video":
        if not args.input or not Path(args.input).is_file():
            print("[ERROR] --input harus berupa file video yang ada.")
            return 1
        if not run_stream(args.input, Path(args.input).name, engine, registry, log, args):
            return 1
    else:
        if not run_stream(args.camera, f"webcam{args.camera}", engine, registry, log, args):
            return 1

    print(log.summary(registry.names))
    if args.export:
        path = args.export if args.export != "auto" else \
            config.OUTPUT_DIR / f"absensi_{datetime.now():%Y%m%d_%H%M%S}.csv"
        print(f"\nCSV diekspor ke: {log.export_csv(path)}  (berisi nama & waktu -> data pribadi, kelola dengan hati-hati)")
    else:
        print("\nData TIDAK disimpan. Semua hilang saat program selesai (gunakan --export bila perlu).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
