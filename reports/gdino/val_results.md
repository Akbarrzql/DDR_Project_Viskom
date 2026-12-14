# Hasil Fine-tuning Grounding DINO tiny (tile 400)

Model: Grounding DINO tiny; Swin dan BERT dibekukan (35,8 M dari 172,3 M parameter dilatih).
Prompt latih: "microaneurysm . hemorrhage . hard exudate . soft exudate ."
Pengaturan: tile 400 diperbesar 800 px, AdamW lr 1e-4 (1e-5 mulai epoch 9), weight decay 1e-4,
grad clip 0,1, bf16, batch efektif 8 (batch 1 x akumulasi 8), 12 epoch, 20% tile tanpa lesi per epoch.
Evaluasi: AP50 per kelas (pycocotools), tingkat tile. Split test belum dibuka.

## 1. AP50 val penuh
| Kelas | Zero-shot | GDINO ep3 | GDINO ep12 | YOLOv8 t400 |
|---|---|---|---|---|
| MA | 0,000 | 0,156 | 0,171 | 0,177 |
| HE | 0,000 | 0,188 | 0,194 | 0,385 |
| EX | 0,000 | 0,233 | 0,214 | 0,324 |
| SE | 0,000 | 0,307 | 0,235 | 0,515 |
| mAP50 | 0,000 | 0,221 | 0,204 | 0,350 |

Checkpoint utama: epoch 3 (best.pt, salinan best_ep3_final.pt), dipilih dari mAP50 val penuh tertinggi.

## 2. Kurva per epoch (subset 600 tile val, seed 0)
mAP50: 0,098 / 0,121 / 0,236 / 0,199 / 0,186 / 0,183 / 0,155 / 0,157 / 0,191 / 0,214 / 0,199 / 0,207
Puncak di epoch 3; turun di epoch 4-8 (lr 1e-4); naik lagi setelah lr turun (epoch 9-12).

## 3. Analisis kegagalan (300 tile val, epoch 3, NMS 0,5, ambang per kelas dari F1 tertinggi)
- Dari 927 lesi GT: 309 ditemukan (33%), 604 terlewat (65%), 14 salah kelas (1,5%).
- Salah kelas hampir semuanya MA dan HE yang tertukar.
- Recall dan precision: MA 0,29/0,40; HE 0,32/0,44; EX 0,34/0,32; SE 0,63/0,57.
- EX menghasilkan false positive terbanyak pada latar (250).
- Recall naik seiring ukuran lesi: EX <8 px 0,12 vs 8-16 px 0,45; HE <8 px 0,00 vs >=32 px 0,56.
- Sel dengan n kecil (HE <8 px n=14, SE <16 px n=2, MA 16-32 px n=28) tidak ditafsirkan.
- Berkas: failure_summary.csv, failure_by_size.csv, failure_confusion.csv, thresholds.json, qualitative/.

## 4. Gaya prompt (600 tile val, epoch 3)
| Prompt | MA | HE | EX | SE | mAP50 |
|---|---|---|---|---|---|
| nama_lesi | 0,176 | 0,188 | 0,207 | 0,371 | 0,236 |
| awam_en (small red dot . red blot . yellow patch . white fluffy patch .) | 0,152 | 0,030 | 0,133 | 0,308 | 0,156 |
| awam_en2 (red dot . bleeding . yellow spot . cotton wool spot .) | 0,150 | 0,075 | 0,207 | 0,228 | 0,165 |
| awam_id (titik merah kecil . pendarahan . bercak kuning . bercak putih .) | 0,163 | 0,002 | 0,000 | 0,001 | 0,042 |

Kesimpulan: istilah awam dan bahasa Indonesia diterjemahkan ke nama lesi baku lewat kamus
LAYMAN_TERMS sebelum dikirim ke model.