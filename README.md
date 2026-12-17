# Penunjuk Lokasi Tanda Retinopati Diabetik Berbasis Perintah Teks (Grounding DINO)

Proyek Akhir Visi Komputer — Kelompok Al Shadiqin.
Track: **Visual Grounding** (phrase grounding, open-vocabulary) pada citra fundus dataset **DDR** (lesi MA, HE, EX, SE).
Model utama **Grounding DINO** (zero-shot & fine-tune), pembanding closed-set **YOLOv8 s/m**.

Untuk pengerjaan web satu model aktif, mulai dari [Panduan Setup Kolaborasi Web](docs/setup-kolaborasi-web.md) dan [PRD Web Fundus](docs/prd-web-fundus.md).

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

## Langkah berikutnya

1. Baseline zero-shot Grounding DINO: nama lesi vs istilah awam (`src/config.py: LAYMAN_TERMS`).
2. Konversi ke format YOLO + training baseline YOLOv8.
3. Pipeline tiling (inferensi + fine-tune) dan evaluasi AP50/precision/recall per kelas.
4. Generator kalimat sintetis (atribut geometri) per split.
5. Fine-tuning Grounding DINO, lalu web app (Gradio/Streamlit).

Dataset: DDR (Li dkk., 2019), lisensi CC BY-NC-SA 4.0.
