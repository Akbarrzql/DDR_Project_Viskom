# Evaluasi akhir: split test

Konfigurasi beku: `reports/final/config.json`. Dibuat 2026-12-18 17:31 UTC.

## AP50 per kelas (citra utuh)
| model | MA | HE | EX | SE | mAP50 |
|---|---|---|---|---|---|
| YOLOv8 (sz800) | 0.139 | 0.175 | 0.241 | 0.200 | 0.189 |
| Grounding DINO ep12 | 0.160 | 0.190 | 0.306 | 0.145 | 0.200 |
| Gabungan | 0.160 | 0.175 | 0.306 | 0.200 | 0.210 |

## Precision / recall / F1 pada threshold beku (IoU 0,5)
| model | kelas | thr | precision | recall | f1 | TP | FP | n_GT | FP_per_citra |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8 (sz800) | MA | 0.100 | 0.198 | 0.302 | 0.239 | 616 | 2498 | 2041 | 11.102 |
| YOLOv8 (sz800) | HE | 0.130 | 0.521 | 0.175 | 0.262 | 1130 | 1038 | 6457 | 4.613 |
| YOLOv8 (sz800) | EX | 0.170 | 0.486 | 0.255 | 0.335 | 2122 | 2242 | 8320 | 9.964 |
| YOLOv8 (sz800) | SE | 0.390 | 0.299 | 0.285 | 0.292 | 61 | 143 | 214 | 0.636 |
| Grounding DINO ep12 | MA | 0.260 | 0.226 | 0.317 | 0.264 | 646 | 2216 | 2041 | 9.849 |
| Grounding DINO ep12 | HE | 0.230 | 0.478 | 0.187 | 0.269 | 1207 | 1317 | 6457 | 5.853 |
| Grounding DINO ep12 | EX | 0.270 | 0.464 | 0.365 | 0.409 | 3040 | 3508 | 8320 | 15.591 |
| Grounding DINO ep12 | SE | 0.220 | 0.192 | 0.294 | 0.232 | 63 | 265 | 214 | 1.178 |
| Gabungan | MA | 0.260 | 0.226 | 0.317 | 0.264 | 646 | 2216 | 2041 | 9.849 |
| Gabungan | HE | 0.130 | 0.521 | 0.175 | 0.262 | 1130 | 1038 | 6457 | 4.613 |
| Gabungan | EX | 0.270 | 0.464 | 0.365 | 0.409 | 3040 | 3508 | 8320 | 15.591 |
| Gabungan | SE | 0.390 | 0.299 | 0.285 | 0.292 | 61 | 143 | 214 | 0.636 |

### Macro (rata-rata 4 kelas)
| model | precision | recall | f1 |
|---|---|---|---|
| YOLOv8 (sz800) | 0.376 | 0.254 | 0.282 |
| Grounding DINO ep12 | 0.340 | 0.291 | 0.293 |
| Gabungan | 0.378 | 0.285 | 0.307 |

## Query atribut geometri
| model | Acc@IoU0.5 satu-kotak (baku) | Acc@IoU0.5 satu-kotak (awam) | F1 himpunan (semua) | n kalimat |
|---|---|---|---|---|
| YOLOv8 (sz800) | 0.196 | 0.196 | 0.330 | 2348 |
| Grounding DINO ep12 | 0.201 | 0.201 | 0.376 | 2348 |
| Gabungan | 0.201 | 0.201 | 0.381 | 2348 |

| atribut | metrik | YOLOv8 (sz800) | Grounding DINO ep12 | Gabungan |
|---|---|---|---|---|
| paling_atas | Acc@IoU0.5 | 0.183 | 0.252 | 0.217 |
| paling_bawah | Acc@IoU0.5 | 0.220 | 0.212 | 0.237 |
| paling_kanan | Acc@IoU0.5 | 0.220 | 0.211 | 0.211 |
| paling_kiri | Acc@IoU0.5 | 0.147 | 0.196 | 0.206 |
| separuh_atas | F1(P,R) | 0.310 | 0.351 | 0.353 |
| separuh_bawah | F1(P,R) | 0.337 | 0.367 | 0.372 |
| separuh_kanan | F1(P,R) | 0.357 | 0.396 | 0.399 |
| separuh_kiri | F1(P,R) | 0.330 | 0.391 | 0.399 |
| terbesar | Acc@IoU0.5 | 0.342 | 0.289 | 0.294 |
| terkecil | Acc@IoU0.5 | 0.006 | 0.035 | 0.029 |
