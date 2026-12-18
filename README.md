# Penunjuk Lokasi Tanda Retinopati Diabetik Berbasis Perintah Teks (Grounding DINO)

Proyek Akhir Visi Komputer — Kelompok Al Shadiqin.
Track: **Visual Grounding** (phrase grounding, open-vocabulary) pada citra fundus dataset **DDR** (lesi MA, HE, EX, SE).
Model utama **Grounding DINO** (zero-shot & fine-tune), pembanding closed-set **YOLOv8 s/m**.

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

## Konfigurasi final (dipilih di split val, dibekukan untuk evaluasi test)

Semua pilihan di bawah ditentukan memakai split **val**; split **test** belum dibuka dan hanya dievaluasi satu kali dengan konfigurasi ini.
Nilainya dipakai di `app/app.py`.

| Komponen | Nilai | Sumber |
|---|---|---|
| YOLOv8s | tile 400, overlap 128, **imgsz 800**, bobot `runs/yolo/t400_e30_sz800/weights/best.pt` | `notebooks/03_yolo_val.ipynb` bagian 8 (mAP50 val 0,362) |
| Threshold YOLO | MA 0,10 · HE 0,13 · EX 0,17 · SE 0,39 | `reports/yolo/f1_val_t400_e30_sz800.csv` (F1-terbaik, GT mask) |
| Grounding DINO | tiny, fine-tune epoch 12 (`models/gdino-ft/final_ep12.pt`), tile 400, prompt tetap 4 nama lesi | `notebooks/hasil_eval_gdino.ipynb` |
| Threshold GDINO | MA 0,26 · HE 0,23 · EX 0,27 · SE 0,22 | `reports/gdino/f1_val_ep12.csv` (F1-terbaik, GT mask) |
| Mode gabungan | MA, EX dari GDINO; HE, SE dari YOLO | AP50 val per kelas (GDINO 0,296 / 0,359 vs YOLO 0,249 / 0,294; YOLO 0,386 / 0,521 vs GDINO 0,319 / 0,416) |
| Kalimat → lesi | pengurai aturan `parse_command()` di `app/app.py`; atribut geometri `src/queries.py` | kalimat tidak dikirim utuh ke model (lihat `notebooks/06_demo_grounding.ipynb`) |

Bobot model tidak ada di git: ambil `yolo_runs/t400_e30_sz800/` dan `gdino_ft/final_ep12.pt` dari Google Drive kelompok.

## Langkah berikutnya

1. Baseline zero-shot Grounding DINO: nama lesi vs istilah awam (`src/config.py: LAYMAN_TERMS`).
2. Konversi ke format YOLO + training baseline YOLOv8.
3. Pipeline tiling (inferensi + fine-tune) dan evaluasi AP50/precision/recall per kelas.
4. Generator kalimat sintetis (atribut geometri) per split.
5. Fine-tuning Grounding DINO, lalu web app (Gradio/Streamlit).

Dataset: DDR (Li dkk., 2019), lisensi CC BY-NC-SA 4.0.
