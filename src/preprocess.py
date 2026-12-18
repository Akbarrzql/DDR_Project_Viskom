"""Pra-pemrosesan citra fundus (opsional, hanya aktif lewat flag --clahe).

File: src/preprocess.py
Dipakai oleh: scripts/make_yolo_tiles.py (--clahe) dan scripts/predict_yolo_val.py (--clahe).
Kedua skrip menerapkan fungsi yang SAMA pada citra utuh sebelum tiling, agar data latih dan inferensi konsisten.

CLAHE (Contrast Limited Adaptive Histogram Equalization) menaikkan kontras lokal sehingga lesi kecil
(MA, EX) lebih menonjol dari latar retina. Diterapkan pada kanal L (kecerahan) ruang warna LAB agar
warna (merah = HE/MA, kuning = EX, putih = SE) tidak bergeser.
"""
from __future__ import annotations

import cv2
import numpy as np

FOV_THRESH = 15   # sama dengan src/tiling.py: fov_small(..., thresh=15) pada kanal merah


def apply_clahe(img_bgr: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """CLAHE pada kanal L (LAB) citra BGR uint8. Piksel di luar FOV dikembalikan ke nilai asli.

    FOV dihitung dari citra ASLI (kanal merah > 15, seperti src/tiling.py), sehingga latar hitam di luar
    fundus tidak ikut terangkat oleh CLAHE (dan tile latar tetap terbuang seperti sebelumnya).
    """
    fov = img_bgr[..., 2] > FOV_THRESH                       # BGR -> indeks 2 = merah
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    out[~fov] = img_bgr[~fov]
    return out


def apply_clahe_rgb(img_rgb: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """Pembungkus untuk citra RGB (D.load_image menghasilkan RGB)."""
    return apply_clahe(img_rgb[..., ::-1], clip, grid)[..., ::-1].copy()
