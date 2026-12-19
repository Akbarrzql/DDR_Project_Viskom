# Analisis tambahan split test

Konfigurasi beku tidak diubah. Bootstrap: 1000 resample citra test (n=225), seed 0, interval persentil 95%. Resample berpasangan untuk semua model.

## AP50 test dengan interval 95%

| model | MA | HE | EX | SE | mAP50 |
|---|---|---|---|---|---|
| YOLOv8 (sz800) | 0.139 [0.111, 0.173] | 0.175 [0.153, 0.200] | 0.241 [0.211, 0.272] | 0.200 [0.104, 0.328] | 0.189 [0.165, 0.223] |
| Grounding DINO ep12 | 0.160 [0.131, 0.192] | 0.190 [0.170, 0.213] | 0.306 [0.276, 0.338] | 0.145 [0.071, 0.247] | 0.200 [0.180, 0.227] |
| Gabungan | 0.160 [0.131, 0.192] | 0.175 [0.153, 0.200] | 0.306 [0.276, 0.338] | 0.200 [0.104, 0.328] | 0.210 [0.186, 0.245] |

## Selisih AP50 (bootstrap berpasangan)

| perbandingan | kelas | selisih | 95% CI | P(selisih≤0) |
|---|---|---|---|---|
| Gabungan - YOLOv8 (sz800) | MA | +0.022 | [+0.003, +0.036] | 0.013 |
| Gabungan - YOLOv8 (sz800) | EX | +0.065 | [+0.045, +0.085] | 0.000 |
| Gabungan - YOLOv8 (sz800) | mAP50 | +0.022 | [+0.015, +0.028] | 0.000 |
| Gabungan - Grounding DINO ep12 | HE | -0.015 | [-0.027, -0.002] | 0.986 |
| Gabungan - Grounding DINO ep12 | SE | +0.054 | [+0.003, +0.116] | 0.019 |
| Gabungan - Grounding DINO ep12 | mAP50 | +0.010 | [-0.002, +0.025] | 0.072 |
| Grounding DINO ep12 - YOLOv8 (sz800) | MA | +0.022 | [+0.003, +0.036] | 0.013 |
| Grounding DINO ep12 - YOLOv8 (sz800) | HE | +0.015 | [+0.002, +0.027] | 0.014 |
| Grounding DINO ep12 - YOLOv8 (sz800) | EX | +0.065 | [+0.045, +0.085] | 0.000 |
| Grounding DINO ep12 - YOLOv8 (sz800) | SE | -0.054 | [-0.116, -0.003] | 0.981 |
| Grounding DINO ep12 - YOLOv8 (sz800) | mAP50 | +0.012 | [-0.005, +0.025] | 0.089 |

## AP50 per ukuran lesi (sisi kotak GT)

Rentang ukuran mengikuti COCO: GT di luar rentang diabaikan, deteksi tak cocok di luar rentang diabaikan.

### val

| model | ukuran | MA | HE | EX | SE | mAP50 |
|---|---|---|---|---|---|---|
| YOLOv8 (sz800) | semua | 0.249 | 0.386 | 0.294 | 0.521 | 0.362 |
| YOLOv8 (sz800) | kecil (<10 px) | 0.188 | 0.013 | 0.057 | 0.000 | 0.065 |
| YOLOv8 (sz800) | sedang (10-32 px) | 0.377 | 0.372 | 0.440 | 0.291 | 0.370 |
| YOLOv8 (sz800) | besar (>=32 px) | 0.554 | 0.615 | 0.660 | 0.647 | 0.619 |
| Grounding DINO ep12 | semua | 0.294 | 0.319 | 0.354 | 0.401 | 0.342 |
| Grounding DINO ep12 | kecil (<10 px) | 0.235 | 0.025 | 0.166 | 0.000 | 0.107 |
| Grounding DINO ep12 | sedang (10-32 px) | 0.418 | 0.294 | 0.485 | 0.225 | 0.356 |
| Grounding DINO ep12 | besar (>=32 px) | 0.340 | 0.567 | 0.584 | 0.512 | 0.501 |
| Gabungan | semua | 0.294 | 0.386 | 0.354 | 0.521 | 0.389 |
| Gabungan | kecil (<10 px) | 0.235 | 0.013 | 0.166 | 0.000 | 0.104 |
| Gabungan | sedang (10-32 px) | 0.418 | 0.372 | 0.485 | 0.291 | 0.391 |
| Gabungan | besar (>=32 px) | 0.340 | 0.615 | 0.584 | 0.647 | 0.547 |

### test

| model | ukuran | MA | HE | EX | SE | mAP50 |
|---|---|---|---|---|---|---|
| YOLOv8 (sz800) | semua | 0.139 | 0.175 | 0.241 | 0.200 | 0.189 |
| YOLOv8 (sz800) | kecil (<10 px) | 0.111 | 0.011 | 0.055 | 0.000 | 0.044 |
| YOLOv8 (sz800) | sedang (10-32 px) | 0.203 | 0.211 | 0.434 | 0.043 | 0.223 |
| YOLOv8 (sz800) | besar (>=32 px) | 0.000 | 0.389 | 0.544 | 0.366 | 0.325 |
| Grounding DINO ep12 | semua | 0.160 | 0.190 | 0.306 | 0.145 | 0.200 |
| Grounding DINO ep12 | kecil (<10 px) | 0.137 | 0.034 | 0.140 | 0.000 | 0.078 |
| Grounding DINO ep12 | sedang (10-32 px) | 0.215 | 0.225 | 0.499 | 0.049 | 0.247 |
| Grounding DINO ep12 | besar (>=32 px) | 0.052 | 0.362 | 0.504 | 0.263 | 0.295 |
| Gabungan | semua | 0.160 | 0.175 | 0.306 | 0.200 | 0.210 |
| Gabungan | kecil (<10 px) | 0.137 | 0.011 | 0.140 | 0.000 | 0.072 |
| Gabungan | sedang (10-32 px) | 0.215 | 0.211 | 0.499 | 0.043 | 0.242 |
| Gabungan | besar (>=32 px) | 0.052 | 0.389 | 0.504 | 0.366 | 0.328 |

### Jumlah lesi GT per ukuran

| split | ukuran | MA | HE | EX | SE |
|---|---|---|---|---|---|
| val | semua | 2556 | 1342 | 1920 | 349 |
| val | kecil (<10 px) | 1724 | 184 | 904 | 22 |
| val | sedang (10-32 px) | 829 | 796 | 804 | 82 |
| val | besar (>=32 px) | 3 | 362 | 212 | 245 |
| test | semua | 2041 | 6457 | 8320 | 214 |
| test | kecil (<10 px) | 1281 | 2082 | 4581 | 49 |
| test | sedang (10-32 px) | 744 | 3146 | 2984 | 55 |
| test | besar (>=32 px) | 16 | 1229 | 755 | 110 |
