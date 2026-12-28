# Penunjuk Lokasi Tanda Retinopati Diabetik Berbasis Perintah Teks (Grounding DINO)

Proyek Akhir Visi Komputer — Kelompok Al Shadiqin.
Track: **Visual Grounding** (phrase grounding, open-vocabulary) pada citra fundus dataset **DDR** (lesi MA, HE, EX, SE).
Model utama **Grounding DINO** (zero-shot & fine-tune), pembanding closed-set **YOLOv8 s/m**.

Untuk pengerjaan web, mulai dari bagian [Web Fundus v2](#web-fundus-v2-publik-dokter-admin).

## Struktur

```
DDR_Project_Viskom/
├── data/
│   ├── DDR/                      # dataset mentah (lesion_segmentation + lesion_detection)
│   └── processed/                # hasil scripts/build_annotations.py
│       ├── images.csv            #   metadata per citra
│       ├── instances_mask.csv    #   kotak lesi diturunkan dari mask (sumber kebenaran)
│       ├── instances_xml.csv     #   kotak dari XML resmi (+ flag duplikat)
│       └── coco/{train,val,test}.json
├── models/
│   ├── gdino-tiny/  gdino-base/  # IDEA-Research/grounding-dino-* (HF transformers)
│   └── yolov8/yolov8{s,m}.pt     # Ultralytics COCO-pretrained
├── notebooks/01_eda.ipynb        # EDA lengkap
├── reports/eda/                  # gambar & eda_summary.json
├── scripts/
│   ├── build_annotations.py      # mask -> kotak, CSV, COCO
│   ├── download_models.py        # unduh bobot pretrained
│   └── smoke_test_models.py      # uji muat & inferensi model
├── backend/                      # web Fundus: route, akun, database, antrean, model (FastAPI)
├── frontend/
│   ├── templates/                #   halaman HTML (Jinja2)
│   └── static/                   #   CSS, JavaScript, gambar, font
├── tests/                        # uji web Fundus
└── src/
    ├── config.py                 # path, split, kelas, istilah awam
    └── data_utils.py             # loader citra/mask/XML, mask->boxes, visualisasi
```

## Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt

python -m scripts.build_annotations      # ~1 menit
python -m scripts.download_models        # ~1,6 GB (gdino tiny+base, yolov8 s+m)
python -m scripts.smoke_test_models      # cek model jalan (MPS/CUDA/CPU)
jupyter lab notebooks/01_eda.ipynb
```

## Catatan dataset (hasil EDA)

| | train | val | test | total |
|---|---|---|---|---|
| Citra | 383 | 149 | 225 | **757** |
| Instance lesi (MA/HE/EX/SE) | 24.671 | 6.167 | 17.032 | 47.870 |

- Folder mask test bernama `annotations/tet/` (typo sumber); split val bernama `val`/`valid`. Ditangani di `src/config.py`.
- XML deteksi = connected-components mask (koordinat 1-indexed), tetapi **XML train berisi objek duplikat** (≥2×). Project memakai kotak turunan mask.
- Lesi sangat kecil: median sisi kotak MA ≈ 8 px (resolusi asli) → ~3,5 px setelah resize default Grounding DINO. **Tiling (~512 px)** diperlukan.
- Ketidakseimbangan kelas: EX ≫ HE ≈ MA ≫ SE.

## Langkah berikutnya

1. Baseline zero-shot Grounding DINO: nama lesi vs istilah awam (`src/config.py: LAYMAN_TERMS`).
2. Konversi ke format YOLO + training baseline YOLOv8.
3. Pipeline tiling (inferensi + fine-tune) dan evaluasi AP50/precision/recall per kelas.
4. Generator kalimat sintetis (atribut geometri) per split.
5. Fine-tuning Grounding DINO, lalu web app (Gradio/Streamlit).

Dataset: DDR (Li dkk., 2019), lisensi CC BY-NC-SA 4.0.

### Web Fundus v2: publik, dokter, admin

```bash
FUNDUS_MODEL=yolo uvicorn backend.web:app --port 8000      # web + worker antrean dalam satu proses
python -m backend.admin create-admin admin@contoh.id        # sekali: admin pertama (sandi diketik di terminal)
python -m backend.admin assign-cases dokter@contoh.id       # sekali: kasus v1 tanpa pemilik -> satu dokter
python -m unittest tests.test_v2_flows -v               # uji aturan peran, CSRF, kuota, hapus otomatis
```

| Peran | Mulai dari | Bisa apa |
| --- | --- | --- |
| Publik | `/coba` (tanpa akun) | Citra contoh atau unggahan dengan persetujuan, deteksi YOLOv8 lewat antrean, hasil hanya-baca. Citra dan hasil dihapus otomatis ≤ 60 menit. |
| Dokter | Tautan aktivasi dari admin, lalu `/login` → `/dokter` | Pasien milik sendiri (nama, nomor rekam medis, tahun lahir; nama tidak ikut ke berkas unduhan), foto per kunjungan, perbandingan antar kunjungan, YOLOv8/Grounding DINO, koreksi kotak, draf → sudah ditinjau. |
| Admin | `/login` → `/admin` | Undang/nonaktifkan dokter, tautan reset, pengaturan demo (nyala/mati, kuota, retensi, GDINO), dasbor, log audit. |

Keamanan: sandi scrypt ≥ 12 karakter, token sesi/undangan/reset disimpan sebagai hash, sesi dokter 8 jam dan admin 2 jam tanpa aktivitas, cookie HttpOnly + SameSite=Lax, CSRF pada semua POST/PUT/DELETE, login dikunci 15 menit setelah 5 kali gagal, IP hanya HMAC, EXIF dan komentar JPEG dibuang, CSP dengan nonce. Data ada di `data/processed/web-demo/` (SQLite, `uploads/`, `public/`, `samples/`, `secret.key`). Galeri contoh terisi otomatis dari citra validasi DDR saat pertama dijalankan.
