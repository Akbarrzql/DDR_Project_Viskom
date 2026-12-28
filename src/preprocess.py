"""CLAHE pada kanal L citra fundus (opsional, flag --clahe)."""
from __future__ import annotations

import cv2
import numpy as np

FOV_THRESH = 15   # sama dengan src/tiling.py


def apply_clahe(img_bgr: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """CLAHE untuk citra BGR uint8. Piksel di luar fundus dikembalikan ke nilai asli."""
    fov = img_bgr[..., 2] > FOV_THRESH                       # kanal merah
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    out[~fov] = img_bgr[~fov]
    return out


def apply_clahe_rgb(img_rgb: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    return apply_clahe(img_rgb[..., ::-1], clip, grid)[..., ::-1].copy()
