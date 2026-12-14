"""Aturan query atribut geometri (tahap 8.4): memilih kotak berdasarkan sifat bentuk/posisi.

File: src/queries.py
Dipakai oleh: scripts/make_queries.py (membuat kalimat + jawaban dari kotak GT),
              scripts/eval_queries.py (aturan YANG SAMA dijalankan pada kotak prediksi model),
              dan (nanti) aplikasi web untuk perintah seperti "pendarahan terbesar".

Model tidak paham kata "terbesar": model mendeteksi SEMUA kotak untuk satu kelas lesi, lalu aturan
Python di sini yang memilih kotak yang sesuai atribut.

Koordinat kotak: xyxy dalam piksel citra utuh. Sumbu y ke bawah (y kecil = atas citra).
"kiri/kanan" mengacu pada tampilan citra, bukan sisi mata pasien.
"""
from __future__ import annotations

import numpy as np

# Atribut yang jawabannya SATU kotak (dinilai Acc@IoU 0,5)
SINGLE = ["terbesar", "terkecil", "paling_atas", "paling_bawah", "paling_kiri", "paling_kanan"]
# Atribut yang jawabannya HIMPUNAN kotak (dinilai precision/recall pada IoU 0,5)
SET = ["separuh_atas", "separuh_bawah", "separuh_kiri", "separuh_kanan"]
ATTRIBUTES = SINGLE + SET

# Frasa dalam kalimat perintah
PHRASE = {
    "terbesar": "terbesar",
    "terkecil": "terkecil",
    "paling_atas": "paling atas",
    "paling_bawah": "paling bawah",
    "paling_kiri": "paling kiri pada citra",
    "paling_kanan": "paling kanan pada citra",
    "separuh_atas": "di separuh atas citra",
    "separuh_bawah": "di separuh bawah citra",
    "separuh_kiri": "di separuh kiri citra",
    "separuh_kanan": "di separuh kanan citra",
}

# Nama lesi dalam kalimat: istilah awam (Indonesia) dan nama baku (Inggris, sama dengan prompt model)
AWAM_NAMES = {
    "MA": ["titik merah kecil"],
    "HE": ["pendarahan", "bercak merah"],
    "EX": ["bercak kuning", "eksudat keras"],
    "SE": ["bercak putih", "eksudat lunak"],
}
BAKU_NAMES = {"MA": "microaneurysm", "HE": "hemorrhage", "EX": "hard exudate", "SE": "soft exudate"}

# Syarat agar jawaban GT tidak ambigu (hanya dipakai saat MEMBUAT kalimat, bukan saat menilai model)
MIN_CAND = 3          # minimal kotak sekelas di citra untuk atribut satu-kotak (agar soal tidak sepele)
AREA_RATIO = 1.2      # kotak terbesar >= 1,2x kotak terbesar kedua (terkecil: kebalikannya)
GAP_FRAC = 0.03       # selisih posisi ekstrem >= 3% sisi citra dari kotak berikutnya
MARGIN_FRAC = 0.02    # untuk "separuh ...": tak ada kotak dalam 2% sisi citra dari garis tengah


def _arr(boxes) -> np.ndarray:
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def _area(b: np.ndarray) -> np.ndarray:
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])


def _center(b: np.ndarray):
    return (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2


def select(boxes, attr: str, hw: tuple[int, int]) -> np.ndarray:
    """Indeks kotak yang dipilih oleh atribut. boxes (N,4) xyxy; hw = (tinggi, lebar) citra.
    Atribut satu-kotak -> paling banyak 1 indeks; atribut himpunan -> semua kotak yang memenuhi."""
    b = _arr(boxes)
    if len(b) == 0:
        return np.zeros(0, dtype=int)
    H, W = hw
    cx, cy = _center(b)
    if attr == "terbesar":
        return np.array([int(np.argmax(_area(b)))])
    if attr == "terkecil":
        return np.array([int(np.argmin(_area(b)))])
    if attr == "paling_atas":
        return np.array([int(np.argmin(cy))])
    if attr == "paling_bawah":
        return np.array([int(np.argmax(cy))])
    if attr == "paling_kiri":
        return np.array([int(np.argmin(cx))])
    if attr == "paling_kanan":
        return np.array([int(np.argmax(cx))])
    if attr == "separuh_atas":
        return np.where(cy < H / 2)[0]
    if attr == "separuh_bawah":
        return np.where(cy >= H / 2)[0]
    if attr == "separuh_kiri":
        return np.where(cx < W / 2)[0]
    if attr == "separuh_kanan":
        return np.where(cx >= W / 2)[0]
    raise ValueError(f"atribut tidak dikenal: {attr}")


def is_clear(boxes, attr: str, hw: tuple[int, int]) -> bool:
    """Apakah jawaban GT untuk atribut ini tegas (tidak ambigu)? Dipakai generator."""
    b = _arr(boxes)
    n, (H, W) = len(b), hw
    cx, cy = _center(b) if n else (np.zeros(0), np.zeros(0))
    if attr in SINGLE:
        if n < MIN_CAND:
            return False
        if attr in ("terbesar", "terkecil"):
            s = np.sort(_area(b))
            if attr == "terbesar":
                return bool(s[-1] >= AREA_RATIO * s[-2])
            return bool(s[0] > 0 and s[1] >= AREA_RATIO * s[0])
        coord, size = (cy, H) if attr in ("paling_atas", "paling_bawah") else (cx, W)
        s = np.sort(coord)
        gap = GAP_FRAC * size
        if attr in ("paling_atas", "paling_kiri"):
            return bool(s[1] - s[0] >= gap)
        return bool(s[-1] - s[-2] >= gap)
    # atribut himpunan
    coord, size = (cy, H) if attr in ("separuh_atas", "separuh_bawah") else (cx, W)
    if n < 2 or np.any(np.abs(coord - size / 2) < MARGIN_FRAC * size):
        return False
    k = len(select(b, attr, hw))
    return 1 <= k < n          # ada yang terpilih dan ada yang tidak (aturan tidak sepele)


def make_sentence(name: str, attr: str) -> str:
    return f"{name} {PHRASE[attr]}"


def iou_matrix(a, b) -> np.ndarray:
    """IoU semua pasangan antara a (N,4) dan b (M,4), format xyxy."""
    a, b = _arr(a), _arr(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = _area(a)[:, None] + _area(b)[None, :] - inter
    return inter / np.maximum(union, 1e-9)
