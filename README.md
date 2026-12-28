# Penunjuk Lokasi Tanda Retinopati Diabetik Berbasis Perintah Teks

Proyek Akhir Visi Komputer, Kelompok Al Shadiqin.

Pengguna mengunggah citra fundus dan mengetik perintah seperti "pendarahan terbesar" atau "bercak kuning".
Sistem menandai lokasi lesi yang diminta. Dataset yang dipakai adalah DDR dengan empat kelas lesi:
microaneurysm (MA), hemorrhage (HE), hard exudate (EX), dan soft exudate (SE). Detektornya Grounding DINO
(fine-tune) dan YOLOv8. Mode gabungan mengambil kelas terbaik dari masing-masing model.

- [Hasil utama](#hasil-utama)
- [Web Fundus v2](#web-fundus-v2-publik-dokter-admin)
- [Struktur repositori](#struktur-repositori)
- [Lingkungan dan dependensi](#lingkungan-dan-dependensi)
- [Setup](#setup)
- [Menjalankan](#menjalankan)
- [Konfigurasi final](#konfigurasi-final)
- [Catatan dataset](#catatan-dataset)
- [Lisensi dan atribusi](#lisensi-dan-atribusi)

## Hasil utama

AP50 citra utuh pada split test (225 citra, 17.032 lesi), IoU 0,5, GT dari kotak mask.
Angka dalam kurung adalah interval bootstrap 95% (1000 resample citra).

| Model | MA | HE | EX | SE | mAP50 test | mAP50 val |
|---|---|---|---|---|---|---|
| YOLOv8s imgsz 800 | 0,139 | 0,175 | 0,241 | 0,200 | 0,189 [0,165; 0,223] | 0,362 |
| Grounding DINO ep12 | 0,160 | 0,190 | 0,306 | 0,145 | 0,200 [0,180; 0,227] | 0,342 |
| **Gabungan** | 0,160 | 0,175 | 0,306 | 0,200 | **0,210** [0,186; 0,245] | 0,389 |

Rincian ada di `notebooks/07_hasil_test_final.ipynb`, `reports/final/test/` dan `reports/final/analisis/`.

## Struktur repositori

```
app/            aplikasi test web Gradio (app.py, style.css)
backend/        web Fundus: route, akun, database, antrean, model (FastAPI)
frontend/       web Fundus: templates/ (HTML Jinja2) dan static/ (CSS, JavaScript, gambar, font)
tests/          uji web Fundus
src/            modul bersama: config, data, tiling, evaluasi, inferensi GDINO, aturan atribut
scripts/        anotasi, tiling, training, prediksi, dan evaluasi
notebooks/      analisis (01-07, hasil_eval_gdino) dan notebook Colab (colab_*)
reports/        tabel dan gambar hasil
  final/        config.json (konfigurasi beku), val/, test/, analisis/
data/           DDR/ (mentah) dan processed/ (hasil build_annotations), tidak ada di git
models/, runs/  bobot pretrained dan hasil training, tidak ada di git
```

## Lingkungan dan dependensi

- Python 3.12 (dikembangkan dengan 3.12.10).
- Semua paket dipin di `requirements.txt`: PyTorch 2.15, Transformers 5.26, Ultralytics 8.4.229,
  pycocotools, dan Gradio 6.33.
- Training dan prediksi penuh menggunakan GPU (Colab T4 lewat `notebooks/colab_*.ipynb`). Evaluasi dari file
  prediksi, analisis, dan aplikasi cukup memakai CPU. 

## Setup

1. Clone repositori dan pasang dependensi.

   ```bash
   git clone https://github.com/Akbarrzql/DDR_Project_Viskom.git
   cd DDR_Project_Viskom
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Unduh dataset DDR dari [nkicsl/DDR-dataset](https://github.com/nkicsl/DDR-dataset). Bagian
   *lesion segmentation* dan *lesion detection* diletakkan di `data/DDR/`:

   ```
   data/DDR/lesion_segmentation/images/{train,val,test}/*.jpg
   data/DDR/lesion_segmentation/annotations/{train,val,tet}/{MA,HE,EX,SE}/*.tif
   data/DDR/lesion_detection/{train,valid,test}/*.xml
   ```

   Nama folder `tet` dan `valid` mengikuti dataset aslinya.

3. Buat anotasi dan unduh bobot pretrained.

   ```bash
   python -m scripts.build_annotations    # data/processed/: kotak dari mask, COCO json, daftar instans
   python -m scripts.download_models      # grounding-dino-tiny dan yolov8s ke models/
   ```

4. Bobot hasil training disimpan di Google Drive kelompok, bukan di git:
   - `yolo_runs/t400_e30_sz800/weights/best.pt` ke `runs/yolo/t400_e30_sz800/weights/best.pt`
   - `gdino_ft/final_ep12.pt` ke `models/gdino-ft/final_ep12.pt`

## Menjalankan

### Aplikasi

```bash
python -m app.app            # http://localhost:7860, opsi --port
```

Pilih model (YOLO, Grounding DINO, atau gabungan), unggah citra fundus, lalu ketik perintah.

### Evaluasi akhir dan analisis

File prediksi (`reports/yolo/preds/`, `reports/gdino/preds/`) berukuran besar dan disimpan di Drive.

```bash
python -m scripts.eval_final --split val            # reports/final/val/
python -m scripts.eval_final --split test --final   # sekali saja; dijalankan di colab_eval_test_final.ipynb
python -m scripts.analisis_test                     # bootstrap dan AP per ukuran -> reports/final/analisis/
```

`eval_final` memeriksa bahwa konfigurasinya sama dengan `app/app.py`. Hasilnya dicatat di `manifest.json`
bersama commit git dan sha256 file prediksi. `analisis_test` mencocokkan sha256 itu sebelum menghitung.

### Reproduksi dari awal

| Tahap | Perintah / notebook |
|---|---|
| EDA | `notebooks/01_eda.ipynb` |
| Zero-shot GDINO | `scripts/run_zeroshot_val.py`, `notebooks/02_zeroshot_val.ipynb` |
| Dataset tile YOLO | `python -m scripts.make_yolo_tiles --tiles 400` |
| Training YOLO | `python -m scripts.train_yolo --tile 400 --imgsz 800` (Colab: `colab_train_yolo_sz800.ipynb`) |
| Prediksi dan AP50 YOLO | `scripts/predict_yolo_val.py`, `notebooks/03_yolo_val.ipynb`, `04_yolo_fp_tn.ipynb` |
| Fine-tune GDINO | `python -m scripts.gdino_train --epochs 12` |
| Prediksi dan AP50 GDINO | `scripts/predict_gdino_val.py`, `notebooks/hasil_eval_gdino.ipynb` |
| Uji grounding teks | `scripts/gdino_prompts.py --grounding`, `notebooks/06_demo_grounding.ipynb` |
| Threshold per kelas | `python -m scripts.f1_from_preds --csv <prediksi val>` |
| Query atribut | `scripts/make_queries.py`, `scripts/eval_queries.py`, `notebooks/05_cek_grounding_gt_vs_yolo.ipynb` |
| Evaluasi akhir (test) | `notebooks/colab_eval_test_final.ipynb`, `scripts/eval_final.py` |
| Analisis test | `python -m scripts.analisis_test`, `notebooks/07_hasil_test_final.ipynb` |

## Web Fundus v2: publik, dokter, admin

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

## Konfigurasi final

Semua nilai dipilih di split val. Split test hanya dievaluasi sekali dengan konfigurasi ini
(`reports/final/config.json`, sama dengan `app/app.py`).

| Komponen | Nilai |
|---|---|
| YOLOv8s | tile 400, overlap 128, imgsz 800 (`t400_e30_sz800`) |
| Threshold YOLO | MA 0,10 · HE 0,13 · EX 0,17 · SE 0,39 |
| Grounding DINO | tiny, fine-tune epoch 12, tile 400, prompt empat nama lesi |
| Threshold GDINO | MA 0,26 · HE 0,23 · EX 0,27 · SE 0,22 |
| Mode gabungan | MA dan EX dari GDINO, HE dan SE dari YOLO |
| Perintah teks | kamus istilah `parse_command()` di `app/app.py`; atribut di `src/queries.py` |

Hasil val (AP50 citra utuh, `python -m scripts.eval_final`):

| | MA | HE | EX | SE | mAP50 |
|---|---|---|---|---|---|
| YOLOv8 imgsz 800 | 0,249 | 0,386 | 0,294 | 0,521 | 0,362 |
| Grounding DINO ep12 | 0,294 | 0,319 | 0,354 | 0,401 | 0,342 |
| Gabungan | 0,294 | 0,386 | 0,354 | 0,521 | 0,389 |

## Catatan dataset

| | train | val | test | total |
|---|---|---|---|---|
| Citra | 383 | 149 | 225 | 757 |
| Lesi | 24.671 | 6.167 | 17.032 | 47.870 |
| Lesi per citra | 64,4 | 41,4 | 75,7 | 63,2 |

- GT memakai kotak dari komponen mask. Kotak XML resmi bergeser 1 px, dan train berisi objek duplikat.
- Lesi sangat kecil (median sisi MA sekitar 8 px), sehingga citra diproses per tile 400.
- Kelas tidak seimbang: EX paling banyak, SE paling sedikit.
- Sebaran val berbeda dari test. Di test, HE dan EX sekitar tiga kali lebih padat per citra dan lebih kecil.

Sitasi karya berikut:

```bibtex
@article{li2019ddr,
  title   = {Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening},
  author  = {Li, Tao and Gao, Yingqi and Wang, Kai and Guo, Song and Liu, Hanruo and Kang, Hong},
  journal = {Information Sciences},
  volume  = {501},
  pages   = {511--522},
  year    = {2019},
  doi     = {10.1016/j.ins.2019.06.011}
}

@article{liu2023groundingdino,
  title   = {Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection},
  author  = {Liu, Shilong and Zeng, Zhaoyang and Ren, Tianhe and Li, Feng and Zhang, Hao and Yang, Jie
             and Li, Chunyuan and Yang, Jianwei and Su, Hang and Zhu, Jun and others},
  journal = {arXiv preprint arXiv:2303.05499},
  year    = {2023}
}

@software{jocher2023yolov8,
  title   = {Ultralytics YOLOv8},
  author  = {Jocher, Glenn and Chaurasia, Ayush and Qiu, Jing},
  year    = {2023},
  url     = {https://github.com/ultralytics/ultralytics},
  license = {AGPL-3.0}
}
```
