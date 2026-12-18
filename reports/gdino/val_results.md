# Hasil Validasi Grounding DINO (fine-tune)

Model: Grounding DINO tiny, fine-tune 12 epoch pada tile 400 (head + encoder/decoder dilatih, backbone Swin + BERT dibeku).
Checkpoint terpilih: **epoch 12** (`final_ep12.pt`). Split test belum dibuka.

## 1. Evaluasi resmi: citra val utuh (149 citra, tiling 400, overlap 128, NMS 0,5, IoU 0,5)

Pipeline sama dengan YOLO (`src/tiling.py`), sehingga angkanya sebanding.

| Model | MA | HE | EX | SE | mAP50 |
|---|---|---|---|---|---|
| GDINO epoch 12 (terpilih) | 0,296 | 0,319 | 0,359 | 0,416 | **0,347** |
| GDINO epoch 3 | 0,249 | 0,299 | 0,342 | 0,368 | 0,314 |
| YOLOv8 tile 400 | 0,177 | 0,385 | 0,324 | 0,515 | **0,350** |
| GDINO zero-shot | ~0 | ~0 | ~0 | ~0 | ~0 |

GDINO epoch 12 unggul di MA dan EX; YOLO unggul di HE dan SE; mAP50 keseluruhan hampir sejajar (0,347 vs 0,350).
Kecepatan GDINO: median 5,3 detik/citra (58 tile/citra, RTX 3070).

## 2. Precision / Recall / F1 (citra val utuh, IoU 0,5)

Threshold dipilih per kelas yang memaksimalkan F1 pada val (sedikit optimistis).
GT = kotak turunan mask, sama dengan AP50 (diperbaiki 2026-12-18; versi awal memakai kotak XML yang bergeser +1 px,
sehingga F1 MA dan EX terlalu rendah. Threshold terpilih tidak berubah).

GDINO epoch 12:

| Kelas | Threshold | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| MA | 0,26 | 0,470 | 0,325 | 0,384 | 831 | 938 | 1725 |
| HE | 0,23 | 0,428 | 0,373 | 0,399 | 501 | 670 | 841 |
| EX | 0,27 | 0,500 | 0,395 | 0,442 | 759 | 758 | 1161 |
| SE | 0,22 | 0,536 | 0,470 | 0,501 | 164 | 142 | 185 |
| Macro | | 0,483 | 0,391 | **0,431** | | | |

Versi lama (GT XML): macro-F1 0,411 (MA 0,329 | HE 0,403 | EX 0,397 | SE 0,515).

GDINO epoch 3 (pembanding, **masih GT XML lama**; prediksi epoch 3 belum dihitung ulang): macro-F1 0,366
(MA 0,269 | HE 0,375 | EX 0,371 | SE 0,450). Tidak sebanding langsung dengan angka epoch 12 di atas.

File: `reports/gdino/f1_val_ep12.csv`, `reports/gdino/f1_val_ep3.csv`.

## 3. Pemilihan epoch

Aturan ditetapkan sebelum angka epoch 12 di citra utuh keluar: epoch 12 dipakai bila mAP50 citra utuh lebih tinggi dari epoch 3 dengan selisih > 0,01. Selisih = 0,033, dan keempat kelas naik.

Catatan: pemilihan awal memakai mAP50 per tile (subset 600 tile val) yang memuncak di epoch 3 (0,236), lalu turun saat LR 1e-4 dan naik lagi setelah LR diturunkan di epoch 9. Pada metrik citra utuh urutannya terbalik (epoch 12 > epoch 3). Metrik pemilihan model sebaiknya sama dengan metrik pelaporan.

mAP50 per tile per epoch 1-12 (subset 600 tile): 0,098 / 0,121 / 0,236 / 0,199 / 0,186 / 0,183 / 0,155 / 0,157 / 0,191 / 0,214 / 0,199 / 0,207.

Val penuh per tile (TIDAK sebanding dengan YOLO citra utuh):
- epoch 3: MA 0,156 | HE 0,188 | EX 0,233 | SE 0,307 | mAP50 0,221
- epoch 12: MA 0,171 | HE 0,194 | EX 0,214 | SE 0,235 | mAP50 0,204

## 4. Catatan keterbatasan

- Checkpoint dipilih memakai val (dua kandidat: epoch 3 dan 12); test tidak dipakai.
- Threshold F1 dan analisis kegagalan dipilih pada data val yang sama (optimistis).
- Analisis kegagalan dan studi prompt dilakukan pada checkpoint epoch 3 dan tingkat tile; belum diulang untuk epoch 12.
- Selisih angka tile vs citra utuh belum dijelaskan secara eksperimen.