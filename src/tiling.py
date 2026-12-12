"""Utilitas tiling bersama untuk semua model (Grounding DINO zero-shot & YOLOv8).

File: src/tiling.py
Dipakai oleh: src/zeroshot.py, scripts/make_yolo_tiles.py, scripts/predict_yolo_val.py

Isi:
  - tile_origins()          : posisi jendela tile T x T dengan overlap
  - fov_small()             : mask area fundus (FOV) beresolusi rendah
  - windows_for_image()     : jendela tile yang cukup berisi fundus
  - filter_tile_boxes()     : pasca-proses kotak dari satu tile (tanpa melihat GT)
  - merge_tile_predictions(): gabung kotak semua tile + NMS per kelas
Memakai fungsi yang sama untuk semua model menjaga perbandingan tetap adil.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms

FOV_F = 8  # faktor perkecilan mask FOV


def tile_origins(H: int, W: int, tile: int | None, overlap: int) -> list[tuple[int, int, int, int]]:
    """Daftar jendela (x0, y0, w, h). Tile terakhir digeser agar menempel tepi citra
    (tanpa padding), sehingga semua tile berukuran sama. tile=None -> citra utuh."""
    if tile is None:
        return [(0, 0, W, H)]
    stride = tile - overlap

    def starts(L):
        if L <= tile:
            return [0]
        s = list(range(0, L - tile + 1, stride))
        if s[-1] + tile < L:
            s.append(L - tile)
        return s

    return [(x, y, min(tile, W), min(tile, H)) for y in starts(H) for x in starts(W)]


def fov_small(img: np.ndarray, f: int = FOV_F, thresh: int = 15) -> np.ndarray:
    """Mask FOV pada resolusi 1/f (cepat), untuk membuang tile hitam."""
    small = cv2.resize(img[..., 0], None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    m = cv2.morphologyEx((small > thresh).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m.astype(bool)


def windows_for_image(img: np.ndarray, tile: int | None, overlap: int = 128, min_fov: float = 0.02):
    """Jendela tile untuk satu citra RGB + mask FOV-nya. Tile dengan porsi fundus < min_fov dibuang."""
    H, W = img.shape[:2]
    wins = tile_origins(H, W, tile, overlap)
    fov, f = fov_small(img), FOV_F
    if tile is not None:
        wins = [w for w in wins if fov[w[1] // f:(w[1] + w[3]) // f, w[0] // f:(w[0] + w[2]) // f].mean() >= min_fov]
    return wins, fov


def filter_tile_boxes(bp: np.ndarray, win: tuple[int, int, int, int], img_hw: tuple[int, int],
                      fov: np.ndarray, tile: int | None, overlap: int) -> np.ndarray:
    """Mask boolean kotak yang dipertahankan. bp = kotak xyxy dalam piksel crop (relatif ke tile).
    (a) buang kotak yang lebar ATAU tingginya > 80% crop (zero-shot sering mengotaki tepi fundus /
        latar hitam; lesi terbesar p99 ~190 px, jauh di bawahnya)
    (c) buang kotak yang pusatnya di luar FOV (lesi selalu di dalam fundus)
    (b) buang kotak kecil yang menyentuh tepi DALAM tile: karena overlap, lesi itu muncul utuh
        di tile tetangga (hindari kotak terpotong = FP ganda)."""
    x, y, w, h = win
    H, W = img_hw
    f = FOV_F
    bw, bh = bp[:, 2] - bp[:, 0], bp[:, 3] - bp[:, 1]
    ok = ~((bw > 0.8 * w) | (bh > 0.8 * h))
    gx = np.clip(((bp[:, 0] + bp[:, 2]) / 2 + x) // f, 0, fov.shape[1] - 1).astype(int)
    gy = np.clip(((bp[:, 1] + bp[:, 3]) / 2 + y) // f, 0, fov.shape[0] - 1).astype(int)
    ok &= fov[gy, gx]
    if tile is not None:
        m = 2
        touch = ((bp[:, 0] <= m) & (x > 0)) | ((bp[:, 1] <= m) & (y > 0)) | \
                ((bp[:, 2] >= w - m) & (x + w < W)) | ((bp[:, 3] >= h - m) & (y + h < H))
        ok &= ~(touch & (np.maximum(bw, bh) < overlap))
    return ok


def merge_tile_predictions(all_b: list[np.ndarray], all_s: list[np.ndarray], all_k: list[np.ndarray],
                           nms_iou: float = 0.5, max_det: int = 1000):
    """Gabung kotak (sudah dalam koordinat citra) dari semua tile lalu NMS per kelas.
    Kembalikan (boxes (N,4), scores (N,), cls_idx (N,))."""
    if not all_b:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    B = torch.from_numpy(np.concatenate(all_b).astype(np.float32))
    S = torch.from_numpy(np.concatenate(all_s).astype(np.float32))
    K = torch.from_numpy(np.concatenate(all_k)).long()
    keep = batched_nms(B, S, K, nms_iou)[:max_det]
    return B[keep].numpy(), S[keep].numpy(), K[keep].numpy()
