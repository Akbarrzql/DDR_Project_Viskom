# Evaluasi akhir: split val

Konfigurasi beku: `reports/final/config.json`. Dibuat 2026-12-18 16:05 UTC.

## AP50 per kelas (citra utuh)
| model | MA | HE | EX | SE | mAP50 |
|---|---|---|---|---|---|
| YOLOv8 (sz800) | 0.249 | 0.386 | 0.294 | 0.521 | 0.362 |
| Grounding DINO ep12 | 0.294 | 0.319 | 0.357 | 0.405 | 0.344 |
| Gabungan | 0.294 | 0.386 | 0.357 | 0.521 | 0.390 |

## Precision / recall / F1 pada threshold beku (IoU 0,5)
| model | kelas | thr | precision | recall | f1 | TP | FP | n_GT | FP_per_citra |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8 (sz800) | MA | 0.100 | 0.362 | 0.320 | 0.340 | 817 | 1439 | 2556 | 9.658 |
| YOLOv8 (sz800) | HE | 0.130 | 0.552 | 0.397 | 0.462 | 533 | 432 | 1342 | 2.899 |
| YOLOv8 (sz800) | EX | 0.170 | 0.533 | 0.288 | 0.374 | 553 | 485 | 1920 | 3.255 |
| YOLOv8 (sz800) | SE | 0.390 | 0.711 | 0.473 | 0.568 | 165 | 67 | 349 | 0.450 |
| Grounding DINO ep12 | MA | 0.260 | 0.469 | 0.331 | 0.388 | 847 | 959 | 2556 | 6.436 |
| Grounding DINO ep12 | HE | 0.230 | 0.443 | 0.388 | 0.414 | 521 | 655 | 1342 | 4.396 |
| Grounding DINO ep12 | EX | 0.270 | 0.491 | 0.402 | 0.442 | 771 | 798 | 1920 | 5.356 |
| Grounding DINO ep12 | SE | 0.220 | 0.505 | 0.473 | 0.488 | 165 | 162 | 349 | 1.087 |
| Gabungan | MA | 0.260 | 0.469 | 0.331 | 0.388 | 847 | 959 | 2556 | 6.436 |
| Gabungan | HE | 0.130 | 0.552 | 0.397 | 0.462 | 533 | 432 | 1342 | 2.899 |
| Gabungan | EX | 0.270 | 0.491 | 0.402 | 0.442 | 771 | 798 | 1920 | 5.356 |
| Gabungan | SE | 0.390 | 0.711 | 0.473 | 0.568 | 165 | 67 | 349 | 0.450 |

### Macro (rata-rata 4 kelas)
| model | precision | recall | f1 |
|---|---|---|---|
| YOLOv8 (sz800) | 0.540 | 0.369 | 0.436 |
| Grounding DINO ep12 | 0.477 | 0.398 | 0.433 |
| Gabungan | 0.556 | 0.401 | 0.465 |

## Query atribut geometri
| model | Acc@IoU0.5 satu-kotak (baku) | Acc@IoU0.5 satu-kotak (awam) | F1 himpunan (semua) | n kalimat |
|---|---|---|---|---|
| YOLOv8 (sz800) | 0.314 | 0.314 | 0.439 | 1486 |
| Grounding DINO ep12 | 0.318 | 0.318 | 0.451 | 1486 |
| Gabungan | 0.331 | 0.331 | 0.480 | 1486 |

| atribut | metrik | YOLOv8 (sz800) | Grounding DINO ep12 | Gabungan |
|---|---|---|---|---|
| paling_atas | Acc@IoU0.5 | 0.358 | 0.433 | 0.403 |
| paling_bawah | Acc@IoU0.5 | 0.408 | 0.368 | 0.421 |
| paling_kanan | Acc@IoU0.5 | 0.319 | 0.304 | 0.348 |
| paling_kiri | Acc@IoU0.5 | 0.317 | 0.317 | 0.413 |
| separuh_atas | F1(P,R) | 0.468 | 0.480 | 0.503 |
| separuh_bawah | F1(P,R) | 0.419 | 0.436 | 0.478 |
| separuh_kanan | F1(P,R) | 0.417 | 0.421 | 0.449 |
| separuh_kiri | F1(P,R) | 0.440 | 0.453 | 0.479 |
| terbesar | Acc@IoU0.5 | 0.476 | 0.476 | 0.429 |
| terkecil | Acc@IoU0.5 | 0.056 | 0.065 | 0.065 |
