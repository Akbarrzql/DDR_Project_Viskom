# Penunjuk Lokasi Tanda Retinopati Diabetik Berbasis Perintah Teks

Proyek Akhir Visi Komputer, Kelompok Al Shadiqin.

Pengguna mengunggah citra fundus dan mengetik perintah seperti "pendarahan terbesar" atau "bercak kuning".
Sistem menandai lokasi lesi yang diminta. Dataset DDR dengan empat kelas lesi: microaneurysm (MA),
hemorrhage (HE), hard exudate (EX), dan soft exudate (SE). Model yang dipakai: Grounding DINO
(zero-shot dan fine-tune) dan YOLOv8 sebagai pembanding.

## Struktur

```
app/          aplikasi web Gradio (app.py, style.css)
src/          modul bersama: config, data, tiling, evaluasi, inferensi GDINO, aturan atribut
scripts/      anotasi, tiling, training, prediksi, dan evaluasi
notebooks/    analisis (01-06, hasil_eval_gdino) dan notebook Colab (colab_*)
reports/      tabel dan gambar hasil; reports/final/config.json = konfigurasi beku
data/         DDR/ (mentah) dan processed/ (hasil build_annotations), tidak ada di git
models/, runs/  bobot pretrained dan hasil training, tidak ada di git
```

## Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.build_annotations      # data/processed/
python -m scripts.download_models        # bobot pretrained ke models/
```

Bobot hasil training ada di Google Drive kelompok: `yolo_runs/t400_e30_sz800/` (ke `runs/yolo/`)
dan `gdino_ft/final_ep12.pt` (ke `models/gdino-ft/`). Training dan prediksi penuh dijalankan di Colab
(`notebooks/colab_*.ipynb`).

## Alur kerja

| Tahap | Perintah / notebook |
|---|---|
| EDA | `notebooks/01_eda.ipynb` |
| Zero-shot GDINO | `scripts/run_zeroshot_val.py`, `notebooks/02_zeroshot_val.ipynb` |
| Dataset tile YOLO | `python -m scripts.make_yolo_tiles --tiles 400` |
| Training YOLO | `python -m scripts.train_yolo --tile 400 --imgsz 800` |
| Prediksi dan AP50 YOLO | `scripts/predict_yolo_val.py`, `notebooks/03_yolo_val.ipynb`, `04_yolo_fp_tn.ipynb` |
| Fine-tune GDINO | `python -m scripts.gdino_train --epochs 12` |
| Prediksi dan AP50 GDINO | `scripts/predict_gdino_val.py`, `notebooks/hasil_eval_gdino.ipynb` |
| Uji grounding teks | `scripts/gdino_prompts.py --grounding`, `notebooks/06_demo_grounding.ipynb` |
| Threshold per kelas | `python -m scripts.f1_from_preds --csv <prediksi val>` |
| Query atribut | `scripts/make_queries.py`, `scripts/eval_queries.py` |
| Evaluasi akhir (test) | `notebooks/colab_eval_test_final.ipynb` -> `scripts/eval_final.py` |
| Aplikasi | `python -m app.app` |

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

- Folder mask test bernama `annotations/tet/`, dan val bernama `val`/`valid`; ditangani di `src/config.py`.
- GT memakai kotak dari mask. Kotak XML resmi bergeser 1 px dan train berisi objek duplikat.
- Lesi sangat kecil (median sisi MA sekitar 8 px), sehingga citra diproses per tile 400.
- Kelas tidak seimbang: EX paling banyak, SE paling sedikit.

Dataset: DDR (Li dkk., 2019), lisensi CC BY-NC-SA 4.0.
