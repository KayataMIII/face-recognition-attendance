# Sistem Absensi Face Recognition (Prototipe, Tanpa Database)

Proyek belajar AI/ML dasar: mengenali wajah dari gambar, video, atau webcam, mencocokkannya dengan contoh wajah
yang didaftarkan, lalu mencatat absensi **hanya di memori** selama program berjalan.

> **Peringatan:** ini prototipe edukasi, **bukan sistem keamanan**. Jangan dipakai untuk membuka akses, verifikasi
> identitas, atau keputusan yang berdampak pada orang. Tidak ada klaim akurasi di sini karena belum diuji pada data Anda.

---

## 1. Konsep singkat

Pengenalan wajah dibagi dua tahap:

1. **Deteksi wajah** (YuNet): menemukan *di mana* wajah berada (kotak + 5 titik landmark).
2. **Pengenalan wajah** (SFace): wajah diluruskan lalu diubah menjadi **embedding** (vektor 128 angka).
   Wajah orang yang sama diharapkan menghasilkan embedding yang *mirip*.

**Pencocokan:** embedding wajah yang terdeteksi dibandingkan dengan embedding contoh terdaftar memakai
**kemiripan kosinus**. Kandidat dengan skor tertinggi dipilih. Jika skornya ≥ ambang → nama ditampilkan,
jika tidak → "Tidak dikenal".

### Ambang (threshold) yang benar
- Skor = kemiripan kosinus (−1 sampai 1). **Bukan persentase, bukan probabilitas** bahwa "orang ini benar X".
- Ambang default `0.363` adalah nilai yang disarankan dokumentasi OpenCV untuk SFace, berasal dari benchmark umum.
  Pada kamera, pencahayaan, dan orang di kelas/kantor Anda, nilai optimal bisa berbeda.
- Ambang **naik** → lebih ketat: orang lain lebih jarang salah dikenali, tetapi orang terdaftar lebih sering gagal dikenali.
  Ambang **turun** → sebaliknya. Tidak ada nilai yang menghilangkan kedua jenis kesalahan sekaligus.
- Cara menentukan ambang yang layak: kumpulkan banyak pasangan foto *orang yang sama* dan *orang berbeda* (dengan
  persetujuan), lihat sebaran skornya, lalu pilih ambang sesuai toleransi kesalahan Anda.
- `DETECTION_SCORE_THRESHOLD` (0.8) itu hal lain: keyakinan detektor bahwa sesuatu adalah wajah, bukan identitas.

## 2. Alur kerja, input, output

```
known_faces/<Nama>/*.jpg ──► deteksi ──► embedding ──► registri (dict di memori)
                                                           │
gambar / folder / video / webcam ──► deteksi ──► embedding ──► cocokkan ──► nama atau "Tidak dikenal"
                                                                              │
                                              AttendanceLog (list di memori) ◄┘ ──► ringkasan di terminal
                                                                                 └─► CSV (hanya jika --export)
```

| Input | Output |
|---|---|
| Foto terdaftar di `known_faces/<Nama>/` | Registri embedding di memori |
| `--mode image/folder/video/webcam` | Nama + skor per wajah di terminal, ringkasan absensi |
| `--save-annotated` (opsional) | Gambar berkotak di `outputs/annotated/` |
| `--export` (opsional) | CSV di `outputs/` |

Aturan pencatatan: satu orang dicatat **sekali per sesi** (kemunculan pertama). Untuk video/webcam, nama baru dicatat
setelah terlihat `--confirm-frames` kali berturut-turut (default 3) agar kilasan salah kenal tidak langsung tercatat.

## 3. Batasan yang harus dipahami

- **Salah kenal & gagal kenal** tetap terjadi, apalagi pada cahaya buruk, wajah kecil/buram/miring, masker, kacamata
  gelap, atau perubahan penampilan. Akurasi bergantung pada data dan kamera Anda dan **harus diuji sendiri**.
- **Tidak ada deteksi keaslian (liveness):** foto atau layar HP dapat dikenali sebagai orang aslinya.
- **Bias demografis:** model pengenalan wajah dapat memiliki performa berbeda antar kelompok usia, gender, atau etnis.
- Beberapa orang yang mirip (saudara kembar/kerabat) bisa tertukar.
- **Absen ≠ tidak hadir:** "Belum terdeteksi" hanya berarti sistem tidak mengenali orang itu pada input yang diberikan.
- Prototipe tidak menangani verifikasi ganda, anti-titip absen, audit, atau kontrol akses.
- Label di jendela memakai `cv2.putText` yang hanya mendukung karakter ASCII (huruf beraksen tidak tampil benar).

## 4. Privasi dan persetujuan
- Wajah dan embedding adalah **data biometrik**. Di Indonesia, UU PDP (UU No. 27/2022) menggolongkan data biometrik
  sebagai data pribadi spesifik. Pastikan Anda tahu aturan yang berlaku di institusi Anda.
- Gunakan hanya foto **diri sendiri atau orang yang memberi persetujuan jelas** (idealnya tertulis, dengan tujuan
  dan masa simpan yang disebutkan). Untuk anak/di bawah umur, butuh persetujuan orang tua/wali.
- Jangan mengambil foto dari media sosial atau internet tanpa izin.
- Default program: **tidak ada yang ditulis ke disk** (registri dan absensi hanya di RAM). File hanya dibuat jika Anda
  memakai `--save-annotated` atau `--export`. Folder `known_faces/` berisi foto asli milik Anda; jaga, jangan di-commit
  ke Git (sudah ada di `.gitignore`).
- Dataset publik seperti LFW boleh dipakai untuk eksperimen, tetapi baca ketentuan lisensinya dan jangan anggap
  hasilnya mewakili kondisi kelas/kantor Anda.

## 5. Mengapa OpenCV YuNet + SFace?
- `pip install opencv-python` saja, tanpa kompilasi. Model ONNX kecil diunduh otomatis dari OpenCV Zoo.
- Pustaka populer `face_recognition` bergantung pada **dlib**, yang sering gagal dipasang di Windows (butuh CMake dan
  Visual Studio Build Tools) dan lambat dibangun di Colab. Alternatif lain: `deepface` atau `insightface`
  (lebih lengkap, tetapi dependensi lebih berat; bisa jadi pengembangan lanjutan).
- Syarat: OpenCV ≥ 4.8 (memiliki `FaceDetectorYN` dan `FaceRecognizerSF`).

## 6. Struktur folder

```
face_attendance/
├── main.py                  # titik masuk (CLI)
├── requirements.txt
├── README.md
├── .gitignore
├── known_faces/             # foto terdaftar: known_faces/<Nama>/1.jpg ...
├── test_images/             # gambar/video uji
├── outputs/                 # hanya terisi jika memakai --export / --save-annotated
├── models/                  # model ONNX (diunduh otomatis)
├── src/
│   ├── config.py            # semua pengaturan (ambang, ukuran minimum, URL model)
│   ├── model_downloader.py  # unduh + validasi model
│   ├── face_engine.py       # detektor YuNet + embedding SFace
│   ├── registry.py          # registri wajah di memori + pendaftaran dari folder
│   ├── matcher.py           # kemiripan kosinus + keputusan dikenal/tidak
│   ├── attendance.py        # AttendanceLog (list/dict), StreakConfirmer, ekspor CSV
│   ├── pipeline.py          # analisis satu frame + penggambaran kotak
│   └── utils.py             # baca/tulis gambar aman Unicode, resize
└── tests/
    ├── test_logic.py        # uji tanpa model (embedding sintetis)
    └── test_engine_smoke.py # uji asap, otomatis skip jika model belum ada
```

## 7. Menyiapkan data
1. Per orang, siapkan **3-5 foto** (wajah jelas, depan/agak miring, cahaya cukup, **hanya 1 wajah**, variasi ekspresi ringan).
2. Simpan sebagai `known_faces/Nama_Orang/1.jpg`, `2.jpg`, dst. Nama folder = nama yang tampil.
3. Siapkan **foto uji terpisah** (bukan foto yang sama dengan pendaftaran) di `test_images/`, termasuk 1-2 orang yang
   *tidak* terdaftar untuk menguji "Tidak dikenal".

## 8. Menjalankan di Google Colab
Colab sudah memiliki `opencv-python` dan `numpy`. Webcam lokal Anda **tidak** bisa dibuka lewat `cv2.VideoCapture(0)`
di Colab, jadi gunakan mode gambar/folder/video.

```python
# Sel 1: unggah face_attendance.zip lalu ekstrak
from google.colab import files
files.upload()                      # pilih face_attendance.zip
!unzip -q -o face_attendance.zip
%cd face_attendance
import cv2; print(cv2.__version__, hasattr(cv2, "FaceRecognizerSF"))   # harus True
# Jika False: !pip install -q -U opencv-python lalu Runtime > Restart session

# Sel 2: unggah foto terdaftar (zip berisi folder per orang) ke known_faces/
files.upload()                      # mis. wajah.zip -> struktur Nama/1.jpg
!unzip -q -o wajah.zip -d known_faces

# Sel 3: unggah foto uji ke test_images/ lalu jalankan
up = files.upload()
for n in up: !mv "{n}" test_images/
!python main.py --mode folder --input test_images --save-annotated --export

# Sel 4: tampilkan hasil
from IPython.display import Image, display
import glob
for p in glob.glob("outputs/annotated/*.jpg"): display(Image(p))
```
- Waktu di Colab biasanya **UTC**, bukan WIB.
- Ingin foto langsung dari kamera di Colab? Menu *Snippets* Colab menyediakan "Camera Capture" (via browser); simpan
  hasilnya ke `test_images/` lalu pakai `--mode image`.
- File di Colab hilang saat sesi berakhir; unduh CSV bila perlu.

## 9. Menjalankan secara lokal (Windows/Linux/macOS)
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # pakai opencv-python, bukan -headless, bila ingin jendela preview

python main.py --mode image  --input test_images/foto.jpg
python main.py --mode folder --input test_images --export
python main.py --mode video  --input rekaman.mp4
python main.py --mode webcam                      # tekan q untuk berhenti
python main.py --mode webcam --camera 1 --threshold 0.45
```
Pertama kali dijalankan, model diunduh otomatis (SFace sekitar puluhan MB, perlu internet). Jika unduhan gagal, program
mencetak URL untuk diunduh manual ke `models/`.

Contoh keluaran:
```
foto_kelas.jpg: 2 wajah
  Wajah 1: Budi_Santoso (skor kemiripan 0.71, ambang 0.363)
  Wajah 2: Tidak dikenal (skor kemiripan 0.21, ambang 0.363)
  [HADIR] Budi_Santoso (skor 0.71)
```
(Angka di atas hanya ilustrasi format, bukan hasil pengujian.)

## 10. Penanganan error dan pengujian

Sudah ditangani: model hilang/korup (cek ukuran file), OpenCV terlalu lama, folder `known_faces` kosong/tidak ada,
gambar rusak atau path Unicode, foto pendaftaran tanpa wajah atau berisi banyak wajah, webcam tidak bisa dibuka,
jendela preview tidak didukung (otomatis lanjut tanpa preview), Ctrl+C saat video/webcam.

Pengujian:
```bash
python -m unittest discover -s tests -t . -v
```
- `test_logic.py`: kemiripan kosinus, dikenal/tidak dikenal, registri kosong, anti-duplikat absensi, ringkasan, CSV, konfirmasi beruntun.
- `test_engine_smoke.py`: model termuat dan gambar kosong tidak menghasilkan wajah (skip jika model belum diunduh).
- Uji manual yang disarankan: (a) orang terdaftar, (b) orang tidak terdaftar, (c) foto dari layar HP (harus Anda sadari bahwa ini
  *bisa* lolos), (d) cahaya redup, (e) wajah jauh/kecil. Catat hasilnya sebelum menyimpulkan apa pun soal kualitas.

## 11. Troubleshooting

| Gejala | Penyebab umum | Solusi |
|---|---|---|
| `OpenCV ... terlalu lama` / `FaceRecognizerSF` tidak ada | Versi OpenCV < 4.8 | `pip install -U opencv-python` (Colab: lalu restart session) |
| Gagal mengunduh model | Tidak ada internet/proxy/firewall | Unduh manual dari URL yang dicetak ke `models/` |
| `cv2.error` saat `imshow` | Terpasang `opencv-python-headless` | `pip uninstall opencv-python-headless` lalu `pip install opencv-python`, atau pakai `--no-display` |
| Webcam tidak terbuka | Indeks salah, dipakai aplikasi lain, izin kamera OS | Coba `--camera 1`, tutup Zoom/Meet, cek izin kamera; di Colab pakai mode gambar |
| Semua wajah "Tidak dikenal" | Foto daftar kurang/buruk, ambang terlalu tinggi | Tambah foto (3-5, variasi cahaya), cek skor yang tercetak, turunkan ambang sedikit |
| Orang lain dikenali sebagai terdaftar | Ambang terlalu rendah, foto daftar buruk | Naikkan ambang, perbaiki foto daftar |
| Wajah tidak terdeteksi | Wajah < 60 px, gelap, tertutup | Turunkan `MIN_FACE_SIZE` di `config.py` (risiko makin tidak andal) atau perbaiki foto |
| Lambat | CPU, resolusi tinggi | Naikkan `--frame-step`, perkecil `MAX_IMAGE_SIDE` |
| Nama beraksen tampil `????` | Keterbatasan `cv2.putText` | Pakai nama ASCII atau gambar teks via Pillow (pengembangan lanjutan) |

## 12. Rancangan ERD masa depan (konseptual, TIDAK dipakai aplikasi)

Hanya gambaran bila kelak memakai database. Tidak ada tabel SQL dan tidak ada kode yang terhubung ke ini.

```mermaid
erDiagram
    USERS ||--o{ FACE_PROFILES : "memiliki"
    USERS ||--o{ ATTENDANCE_RECORDS : "tercatat"
    USERS {
        string user_id PK
        string full_name
        string external_id "NIM/NIP, opsional"
        datetime created_at
        boolean is_active
    }
    FACE_PROFILES {
        string profile_id PK
        string user_id FK
        string embedding "terenkripsi"
        string model_name "mis. SFace"
        string model_version
        datetime consent_at
        datetime created_at
    }
    ATTENDANCE_RECORDS {
        string record_id PK
        string user_id FK "boleh kosong bila tidak dikenal"
        datetime recorded_at
        float similarity_score
        float threshold_used
        string source "webcam/gambar/video"
        string status "hadir/ditolak/ditinjau"
    }
```
Catatan desain: simpan `model_name`/`model_version` karena embedding dari model berbeda **tidak kompatibel**;
simpan `threshold_used` supaya keputusan bisa diaudit; catat `consent_at` karena data biometrik butuh dasar persetujuan.

## 13. Pengembangan selanjutnya (termasuk menambah database nanti)

**Menambah penyimpanan tanpa merombak kode:**
1. Buat antarmuka (abstract class) `AttendanceRepository` dan `FaceProfileRepository` di folder baru `src/storage/`.
2. Pindahkan perilaku sekarang (`AttendanceLog`, `FaceRegistry`) menjadi implementasi `InMemory...`.
3. Tambah implementasi baru (mis. SQLite/PostgreSQL) yang memenuhi antarmuka yang sama; pilih lewat pengaturan di `config.py`.
   `main.py` dan `pipeline.py` cukup bergantung pada antarmuka, bukan pada database tertentu.
4. Sebelum menyimpan embedding: enkripsi, kebijakan masa simpan dan penghapusan, hak akses, serta halaman persetujuan.
5. Tulis migrasi skema dan uji terpisah; jangan simpan foto asli bila embedding sudah cukup.

**Peningkatan ML/produk lain:**
- Evaluasi terukur: kumpulkan data uji berizin, hitung FAR/FRR dan kurva ambang.
- Deteksi keaslian (liveness) dan/atau verifikasi tambahan (PIN/QR) agar tidak mudah dikelabui foto.
- Kalibrasi ambang per lokasi/kamera, dan opsi "perlu ditinjau" untuk skor mendekati ambang.
- Antarmuka Streamlit/Gradio atau web, serta daftar wajah lewat UI dengan alur persetujuan.
- Perbandingan model lain (ArcFace via insightface, DeepFace) pada data uji yang sama.
