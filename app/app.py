"""Web app penunjuk lokasi tanda retinopati diabetik (tahap 8.7, versi YOLOv8 tile 400).

File: app/app.py
Alur: unggah citra fundus + ketik perintah -> perintah diterjemahkan ke kelas lesi lewat kamus istilah awam
      -> citra dipotong tile 400 -> YOLOv8 -> kotak digabung (NMS) -> threshold per kelas -> kotak berwarna.
Atribut (opsional, mis. "pendarahan terbesar", "bercak kuning di separuh atas"): setelah deteksi, aturan Python di
src/queries.py (sama dengan evaluasi 8.4) memilih kotak yang cocok. Model tidak memahami kata "terbesar".

Jalankan web (dari folder repo, dengan .venv aktif):
  python -m app.app
Uji tanpa web (satu citra, hasil disimpan ke berkas):
  python -m app.app --image contoh.jpg --query "bercak putih" --out hasil.png

Bobot: runs/yolo/t400_e30/weights/best.pt (tidak ada di git; minta dari kelompok / Google Drive).
Alat bantu skrining, BUKAN alat diagnosis.
"""
from __future__ import annotations

import argparse
from html import escape as esc
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import queries as Q  # noqa: E402   (aturan atribut yang SAMA dengan evaluasi 8.4)
from src.tiling import filter_tile_boxes, fov_small, merge_tile_predictions, windows_for_image  # noqa: E402

# --------------------------------------------------------------------------------------
# 1. PENGATURAN (nilai sama dengan evaluasi YOLOv8 tile 400 di Peta Implementasi Bagian 8)
# --------------------------------------------------------------------------------------
WEIGHTS = C.ROOT / "runs" / "yolo" / "t400_e30" / "weights" / "best.pt"
TILE, OVERLAP, MIN_FOV = 400, 128, 0.02      # sama dengan scripts/predict_yolo_val.py
IMGSZ, BATCH = 640, 16                        # tile 400 diperbesar ke 640 untuk YOLO
# Threshold per kelas, dibekukan dari split val (jangan diubah tanpa alasan kuat)
THRESH = {"MA": 0.10, "HE": 0.20, "EX": 0.15, "SE": 0.50}
# Grounding DINO epoch 12: threshold F1-optimal citra utuh (reports/gdino/f1_val_ep12.csv), sama dengan evaluasi 8.4
GDINO_THRESH = {"MA": 0.26, "HE": 0.23, "EX": 0.27, "SE": 0.22}
MODEL_CHOICES = [("YOLOv8 tile 400 (cepat)", "yolo"), ("Grounding DINO epoch 12 (lambat di CPU)", "gdino"),
                 ("Bandingkan semua: YOLOv8, Grounding DINO, dan gabungan (±1 menit)", "all")]
MODEL_NAME = {"yolo": "YOLOv8 tile 400", "gdino": "Grounding DINO epoch 12", "all": "YOLOv8 + Grounding DINO"}
# Mode gabungan: tiap jenis lesi memakai model yang lebih kuat pada data validasi (AP50 per kelas):
# GDINO untuk MA (0,296 vs 0,177) dan EX (0,359 vs 0,324), YOLO untuk HE (0,385 vs 0,319) dan SE (0,515 vs 0,416).
HYBRID_FROM = {"MA": "gdino", "EX": "gdino", "HE": "yolo", "SE": "yolo"}
COMPARE_NAME = {"yolo": "YOLOv8 tile 400", "gdino": "Grounding DINO epoch 12", "hybrid": "Gabungan"}

MIN_SIDE, MAX_SIDE = 200, 6000                # batas ukuran sisi citra yang diterima
MIN_FUNDUS_RATIO = 0.20                       # minimal porsi area retina agar dianggap citra fundus

# Keterangan untuk pengguna awam + penanda warna (urutan warna sama dengan CLASS_COLOR)
LEGEND = {
    "MA": ("🟥", "titik merah kecil", "microaneurysm"),
    "HE": ("🟧", "pendarahan (bercak merah)", "hemorrhage"),
    "EX": ("🟨", "bercak kuning", "hard exudate"),
    "SE": ("🟦", "bercak putih seperti kapas", "soft exudate"),
}

DISCLAIMER = (
    "⚠️ **Alat bantu skrining, bukan diagnosis.** Hasil ini hanya menandai area yang mungkin berupa lesi. "
    "Model bisa melewatkan lesi (terutama yang sangat kecil) dan bisa salah menandai. "
    "Keputusan medis tetap di tangan dokter."
)

# Versi teks polos untuk tampilan web (tanpa Markdown)
DISCLAIMER_PLAIN = ("Alat bantu skrining, bukan diagnosis. Hasil ini hanya menandai area yang mungkin berupa lesi. "
                    "Model bisa melewatkan lesi (terutama yang sangat kecil) dan bisa salah menandai. "
                    "Keputusan medis tetap di tangan dokter.")

# --------------------------------------------------------------------------------------
# 2. MENERJEMAHKAN PERINTAH TEKS -> KELAS LESI (YOLO tidak paham bahasa, jadi pakai kamus)
# --------------------------------------------------------------------------------------
# Tambahan di luar C.LAYMAN_TERMS (kamus bersama tidak diubah agar tidak bentrok dengan teman)
_EXTRA_TERMS = {
    "MA": ["mikroaneurisma", "microaneurysms", "titik merah halus"],
    "HE": ["hemorrhage", "haemorrhage", "hemoragi", "perdarahan retina", "pendarahan retina"],
    "EX": ["eksudat keras", "hard exudates", "eksudat kuning"],
    "SE": ["eksudat lunak", "soft exudates", "cotton wool spots", "bercak seperti kapas"],
}
# Kata yang menunjuk dua jenis sekaligus (EX dan SE)
_AMBIGUOUS_EXUDATE = ["eksudat", "exudate", "exudates"]
# Perintah umum = semua lesi
_GENERIC = list(C.GENERIC_DR_QUERIES) + ["semua lesi", "semua", "lesi", "retinopati diabetik", "tanda dr", "kelainan"]


def _norm(text: str) -> str:
    """Huruf kecil, buang tanda baca, rapikan spasi."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _pat(term: str) -> str:
    """Pola kata utuh, supaya 'ma' tidak cocok di dalam kata 'makula'."""
    return rf"(?<!\w){re.escape(_norm(term))}(?!\w)"


def _build_terms() -> list[tuple[str, str]]:
    pairs = []
    for cls in C.CLASSES:
        names = set(C.LAYMAN_TERMS[cls]) | set(_EXTRA_TERMS[cls]) | {C.CLASS_FULL_NAME[cls], cls.lower()}
        pairs += [(_norm(t), cls) for t in names]
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)   # istilah terpanjang dicocokkan dulu


_TERMS = _build_terms()


def parse_query(query: str) -> list[str]:
    """Kembalikan daftar kelas (urut MA, HE, EX, SE) yang diminta; list kosong bila perintah tidak dikenali."""
    text = _norm(query or "")
    found: set[str] = set()
    for term, cls in _TERMS:                       # 1) istilah spesifik ("bercak putih" -> SE)
        if re.search(_pat(term), text):
            found.add(cls)
            text = re.sub(_pat(term), " ", text)   # hapus agar tidak dihitung dua kali
    for term in _AMBIGUOUS_EXUDATE:                # 2) "eksudat" saja -> EX dan SE
        if re.search(_pat(term), text):
            found |= {"EX", "SE"}
            text = re.sub(_pat(term), " ", text)
    if not found and any(re.search(_pat(g), text) for g in _GENERIC):   # 3) "semua lesi" -> keempatnya
        found = set(C.CLASSES)
    return [c for c in C.CLASSES if c in found]


# --------------------------------------------------------------------------------------
# 2b. ATRIBUT GEOMETRI ("terbesar", "di separuh atas", ...): dipilih aturan Python, BUKAN model
# --------------------------------------------------------------------------------------
# Model mendeteksi semua kotak untuk satu jenis lesi; aturan di src/queries.py (sama dengan evaluasi 8.4)
# lalu memilih kotak yang cocok. Frasa utama = nama atribut (mis. "paling kiri"); sisanya sinonim yang wajar.
_ATTR_SYNONYMS = {
    "terbesar": ["paling besar", "terluas", "paling luas"],
    "terkecil": ["paling kecil"],
    "paling_atas": ["teratas"],
    "paling_bawah": ["terbawah"],
    "paling_kiri": ["terkiri"],
    "paling_kanan": ["terkanan"],
    "separuh_atas": ["setengah atas", "bagian atas"],
    "separuh_bawah": ["setengah bawah", "bagian bawah"],
    "separuh_kiri": ["setengah kiri", "bagian kiri"],
    "separuh_kanan": ["setengah kanan", "bagian kanan"],
}
ATTR_LABEL = {a: a.replace("_", " ") for a in Q.ATTRIBUTES}            # untuk ditampilkan: "paling kiri", "separuh atas"
_ATTR_TERMS = sorted(((_norm(t), a) for a in Q.ATTRIBUTES for t in [ATTR_LABEL[a], *_ATTR_SYNONYMS[a]]),
                     key=lambda p: len(p[0]), reverse=True)            # frasa terpanjang dicocokkan dulu


def parse_attribute(query: str) -> tuple[str | None, str]:
    """Cari kata atribut di perintah. Kembalikan (atribut atau None, teks tanpa kata atribut).
    Dua atribut berbeda dalam satu perintah -> ValueError (versi ini mendukung satu atribut per perintah)."""
    text, found = _norm(query or ""), []
    for term, attr in _ATTR_TERMS:
        if re.search(_pat(term), text):
            if attr not in found:
                found.append(attr)
            text = re.sub(_pat(term), " ", text)
    if len(found) > 1:
        raise ValueError("Pakai satu atribut saja per perintah (ditemukan: "
                         + ", ".join(f"“{ATTR_LABEL[a]}”" for a in found) + ").")
    return (found[0] if found else None), re.sub(r"\s+", " ", text).strip()


def parse_command(query: str) -> tuple[list[str], str | None]:
    """Perintah lengkap -> (daftar kelas lesi, atribut atau None). Contoh: "pendarahan terbesar" -> (["HE"], "terbesar")."""
    attr, rest = parse_attribute(query)
    return parse_query(rest), attr


def _attr_mask(B: np.ndarray, K: np.ndarray, wanted: list[str], attr: str, hw: tuple[int, int]) -> np.ndarray:
    """Mask boolean per kotak: lolos atribut. Atribut dijalankan PER jenis lesi, pada kotak yang sudah lolos
    threshold (urutan yang sama dengan scripts/eval_queries.py)."""
    keep = np.zeros(len(K), bool)
    for c in wanted:
        idx = np.where(K == C.CLASSES.index(c))[0]
        if len(idx):
            keep[idx[Q.select(B[idx], attr, hw)]] = True
    return keep


# --------------------------------------------------------------------------------------
# 3. MODEL + DETEKSI (logika sama dengan scripts/predict_yolo_val.py)
# --------------------------------------------------------------------------------------
_model = None


def get_model():
    """Muat YOLO sekali saja (model dipakai ulang di setiap permintaan)."""
    global _model
    if _model is None:
        if not WEIGHTS.exists():
            raise FileNotFoundError(
                f"Bobot model tidak ditemukan di {WEIGHTS}. Minta best.pt (t400_e30) dari kelompok, lalu letakkan di sana.")
        from ultralytics import YOLO
        model = YOLO(str(WEIGHTS))
        names = [model.names[i] for i in range(len(model.names))]
        assert names == C.CLASSES, f"Bobot bukan model 4 kelas lesi: {names}"
        model.predict(np.zeros((TILE, TILE, 3), np.uint8), imgsz=IMGSZ, verbose=False)   # pemanasan
        _model = model
    return _model


def detect(img_rgb: np.ndarray, on_progress=None):
    """Deteksi lesi pada citra utuh. Kembalikan (kotak xyxy, skor, indeks kelas, jumlah tile).
    on_progress(selesai, total) dipanggil setiap satu kelompok tile selesai (untuk bar progres)."""
    model = get_model()
    H, W = img_rgb.shape[:2]
    wins, fov = windows_for_image(img_rgb, TILE, OVERLAP, MIN_FOV)
    all_b, all_s, all_k = [], [], []
    kw = dict(imgsz=IMGSZ, conf=0.001, iou=0.6, max_det=300, verbose=False)   # conf rendah, disaring per kelas nanti
    for i in range(0, len(wins), BATCH):
        chunk = wins[i:i + BATCH]
        # Ultralytics menganggap array numpy berformat BGR -> balik kanal (sama seperti skrip Akbar)
        crops = [np.ascontiguousarray(img_rgb[y:y + h, x:x + w, ::-1]) for x, y, w, h in chunk]
        for (x, y, w, h), r in zip(chunk, model.predict(crops, **kw)):
            if len(r.boxes) == 0:
                continue
            bp = r.boxes.xyxy.cpu().numpy()
            ok = filter_tile_boxes(bp, (x, y, w, h), (H, W), fov, TILE, OVERLAP)
            all_b.append(bp[ok] + np.array([x, y, x, y], np.float32))
            all_s.append(r.boxes.conf.cpu().numpy()[ok])
            all_k.append(r.boxes.cls.cpu().numpy().astype(int)[ok])
        if on_progress:
            on_progress(min(i + BATCH, len(wins)), len(wins))
    B, S, K = merge_tile_predictions(all_b, all_s, all_k, nms_iou=0.5, max_det=1000)
    if len(S):                                              # threshold per kelas
        thr = np.array([THRESH[c] for c in C.CLASSES])
        keep = S >= thr[K]
        B, S, K = B[keep], S[keep], K[keep]
    return B, S, K, len(wins)


_gdino = None


def get_gdino():
    """Muat Grounding DINO hasil fine-tune sekali saja (bobot dasar models/gdino-tiny + models/gdino-ft/final_ep12.pt)."""
    global _gdino
    if _gdino is None:
        from src.gdino_infer import DEFAULT_CKPT, GDino
        if not DEFAULT_CKPT.exists():
            raise FileNotFoundError(f"Bobot GDINO tidak ditemukan di {DEFAULT_CKPT}. Minta final_ep12.pt dari kelompok.")
        if not (C.MODELS_DIR / "gdino-tiny").exists():
            raise FileNotFoundError("Model dasar belum diunduh. Jalankan: python -m scripts.download_models --only gdino-tiny")
        _gdino = GDino(DEFAULT_CKPT)
    return _gdino


def detect_gdino(img_rgb: np.ndarray, on_progress=None):
    """Deteksi dengan Grounding DINO (tiling dan NMS sama dengan YOLO). Format keluaran sama dengan detect().
    Bar progres dihitung dengan membungkus GDino._run sementara, supaya src/gdino_infer.py tidak perlu diubah."""
    g = get_gdino()
    total = len(windows_for_image(img_rgb, TILE, OVERLAP, MIN_FOV)[0])
    done = [0]
    orig = g._run

    def counted(crops, *args, **kwargs):
        out = orig(crops, *args, **kwargs)
        done[0] += len(crops)
        if on_progress:
            on_progress(min(done[0], total), total)
        return out

    g._run = counted
    try:
        B, S, K, n_tiles = g.predict_image(img_rgb, tile=TILE, overlap=OVERLAP, min_fov=MIN_FOV)
    finally:
        del g._run                                          # kembalikan metode asli
    if len(S):                                              # threshold per kelas
        thr = np.array([GDINO_THRESH[c] for c in C.CLASSES])
        keep = S >= thr[K]
        B, S, K = B[keep], S[keep], K[keep]
    return B, S, K, n_tiles


# --------------------------------------------------------------------------------------
# 4. MENGGAMBAR HASIL + RINGKASAN
# --------------------------------------------------------------------------------------
def draw_boxes(img_rgb: np.ndarray, boxes: np.ndarray, cls_idx: np.ndarray, attr: str | None = None) -> np.ndarray:
    out = img_rgb.copy()
    thick = max(2, round(max(out.shape[:2]) / 700))
    if attr and attr.startswith("separuh"):      # garis tengah putih: batas "separuh atas/bawah/kiri/kanan"
        H, W = out.shape[:2]
        p1, p2 = ((0, H // 2), (W, H // 2)) if attr in ("separuh_atas", "separuh_bawah") else ((W // 2, 0), (W // 2, H))
        cv2.line(out, p1, p2, (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
    pad = 5     # lesi MA hanya ±8 px; kotak digambar sedikit lebih besar agar terlihat
    for (x1, y1, x2, y2), k in zip(boxes, cls_idx):
        cv2.rectangle(out, (int(x1) - pad, int(y1) - pad), (int(x2) + pad, int(y2) + pad),
                      C.CLASS_COLOR[C.CLASSES[k]], thick)
    return out


def legend_markdown() -> str:
    """Tabel arti warna kotak, ditampilkan sejak awal (sebelum ada hasil)."""
    rows = ["| Warna kotak | Tanda yang ditunjuk | Istilah medis |", "|---|---|---|"]
    rows += [f"| {icon} | {awam} | {medis} ({c}) |" for c, (icon, awam, medis) in LEGEND.items()]
    return "**Arti warna kotak**\n\n" + "\n".join(rows)


def _attr_note(attr: str) -> str:
    return (f"Atribut “{ATTR_LABEL[attr]}” dipilih oleh aturan Python dari kotak yang dideteksi model "
            "(aturan yang sama dengan evaluasi 8.4), bukan oleh model.")


def _pool_total(wanted: list[str], pool: dict[str, int] | None) -> int:
    return sum(pool[c] for c in wanted) if pool else 0


def summarize(wanted: list[str], counts: dict[str, int], n_tiles: int, seconds: float,
              attr: str | None = None, pool: dict[str, int] | None = None) -> str:
    rows = ["| Warna | Jenis tanda | Istilah medis | Jumlah |", "|---|---|---|---|"]
    for c in wanted:
        icon, awam, medis = LEGEND[c]
        of = f" dari {pool[c]} terdeteksi" if attr and pool else ""
        rows.append(f"| {icon} | {awam} | {medis} ({c}) | **{counts[c]}**{of} |")
    total = sum(counts[c] for c in wanted)
    if total == 0 and attr and _pool_total(wanted, pool):
        head = (f"### Tidak ada tanda yang memenuhi “{ATTR_LABEL[attr]}”\n"
                f"Model menemukan {_pool_total(wanted, pool)} tanda pada citra, tetapi tidak ada yang memenuhi atribut itu.")
    elif total == 0:
        head = "### Tidak terdeteksi tanda DR\nPada jenis tanda yang diminta, model tidak menemukan lesi. " \
               "Ini **bukan** berarti pemeriksaan sudah aman atau tidak ada diabetes."
    elif attr:
        head = f"### Dipilih {total} tanda ({ATTR_LABEL[attr]})"
    else:
        head = f"### Terdeteksi {total} tanda"
    parts = [head, "\n".join(rows)]
    if attr:
        parts.append(f"_{_attr_note(attr)}_")
    return "\n\n".join(parts + [f"_Diproses {n_tiles} potongan citra dalam {seconds:.1f} detik._", DISCLAIMER])


def looks_like_fundus(img_rgb: np.ndarray) -> bool:
    """Pemeriksaan kasar (bukan pengenal medis): citra fundus punya area retina yang cukup luas dan
    didominasi warna merah-oranye (kanal R jauh di atas B). Sebagian citra DDR memenuhi seluruh bingkai
    tanpa tepi hitam (mis. 007-5851-300), jadi ketiadaan tepi gelap TIDAK dipakai sebagai syarat."""
    fov = fov_small(img_rgb)
    if fov.mean() < MIN_FUNDUS_RATIO:                  # terlalu sedikit area terang
        return False
    small = cv2.resize(img_rgb, (fov.shape[1], fov.shape[0]), interpolation=cv2.INTER_AREA)
    r, b = small[..., 0][fov].mean(), small[..., 2][fov].mean()
    return bool(r - b >= 15)


def validate(img_rgb: np.ndarray | None, query: str) -> list[str]:
    """Periksa citra dan perintah. Kembalikan daftar kelas yang diminta. Galat pengguna -> ValueError(pesan)."""
    if img_rgb is None:
        raise ValueError("Unggah citra fundus (foto retina) dulu.")
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("Berkas harus berupa citra berwarna (RGB).")
    h, w = img_rgb.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise ValueError(f"Citra terlalu kecil ({w}×{h} piksel). Minimal sisi terpendek {MIN_SIDE} piksel.")
    if max(h, w) > MAX_SIDE:
        raise ValueError(f"Citra terlalu besar ({w}×{h} piksel). Maksimal sisi terpanjang {MAX_SIDE} piksel.")
    if not (query or "").strip():
        raise ValueError("Ketik perintah dulu, misalnya: tunjukkan pendarahan.")
    wanted, attr = parse_command(query)               # ValueError bila ada lebih dari satu atribut
    if not wanted:
        if attr:
            raise ValueError(f"Sebutkan jenis tandanya, misalnya: “pendarahan {Q.PHRASE[attr]}”.")
        raise ValueError(
            "Perintah belum dikenali. Coba salah satu: “pendarahan”, “titik merah kecil”, “bercak kuning”, "
            "“bercak putih”, atau “tanda retinopati diabetik” (semua). Boleh ditambah atribut, "
            "mis. “pendarahan terbesar” atau “bercak kuning di separuh atas”.")
    if not looks_like_fundus(img_rgb):
        raise ValueError("Gambar ini tidak tampak seperti citra fundus (foto retina berwarna merah-oranye "
                         "dengan latar gelap di sekelilingnya). Unggah foto retina yang sesuai.")
    return wanted


def _pick(B, S, K, wanted: list[str]):
    """Sisakan hanya kelas yang diminta."""
    sel = np.isin(K, [C.CLASSES.index(c) for c in wanted])
    return B[sel], S[sel], K[sel]


def _counts(K, wanted: list[str]) -> dict[str, int]:
    return {c: int((K == C.CLASSES.index(c)).sum()) for c in wanted}


def analyze(img_rgb: np.ndarray | None, query: str, on_progress=None, model: str = "yolo"):
    """Inti aplikasi untuk satu model. Mengembalikan (citra bertanda, kelas diminta, hitungan per kelas, jumlah tile, detik,
    hitungan per kelas SEBELUM atribut diterapkan). Galat pengguna -> ValueError(pesan)."""
    wanted = validate(img_rgb, query)
    attr = parse_attribute(query)[0]
    t0 = time.perf_counter()
    B, S, K, n_tiles = (detect_gdino if model == "gdino" else detect)(img_rgb, on_progress)
    seconds = time.perf_counter() - t0
    B, S, K = _pick(B, S, K, wanted)                            # hanya kelas yang diminta
    pool = _counts(K, wanted)                                   # jumlah terdeteksi sebelum atribut
    if attr:                                                    # atribut dipilih aturan Python (src/queries.py), bukan model
        m = _attr_mask(B, K, wanted, attr, img_rgb.shape[:2])
        B, S, K = B[m], S[m], K[m]
    return draw_boxes(img_rgb, B, K, attr), wanted, _counts(K, wanted), n_tiles, seconds, pool


def analyze_all(img_rgb: np.ndarray | None, query: str, on_progress=None):
    """Jalankan YOLOv8 dan Grounding DINO pada citra yang sama, lalu buat hasil gabungan per kelas (HYBRID_FROM).
    Kembalikan (kelas diminta, jumlah tile, [hasil yolo, hasil gdino, hasil gabungan]); tiap hasil berupa dict
    berisi key, name, img, counts, seconds. Waktu gabungan = jumlah waktu kedua model (keduanya harus jalan)."""
    wanted = validate(img_rgb, query)
    attr = parse_attribute(query)[0]
    first = lambda d, t: on_progress and on_progress(d, 2 * t)               # tahap 1: YOLO
    second = lambda d, t: on_progress and on_progress(t + d, 2 * t)          # tahap 2: GDINO
    t0 = time.perf_counter()
    By, Sy, Ky, n_tiles = detect(img_rgb, first)
    t_yolo = time.perf_counter() - t0
    t0 = time.perf_counter()
    Bg, Sg, Kg, _ = detect_gdino(img_rgb, second)
    t_gdino = time.perf_counter() - t0
    # gabungan: ambil kotak YOLO untuk kelas "yolo", kotak GDINO untuk kelas "gdino"
    from_y = np.isin(Ky, [C.CLASSES.index(c) for c, m in HYBRID_FROM.items() if m == "yolo"])
    from_g = np.isin(Kg, [C.CLASSES.index(c) for c, m in HYBRID_FROM.items() if m == "gdino"])
    Bc, Kc = np.concatenate([By[from_y], Bg[from_g]]), np.concatenate([Ky[from_y], Kg[from_g]])
    out = []
    for key, B, K, sec in (("yolo", By, Ky, t_yolo), ("gdino", Bg, Kg, t_gdino), ("hybrid", Bc, Kc, t_yolo + t_gdino)):
        sel = np.isin(K, [C.CLASSES.index(c) for c in wanted])
        Bs, Ks = B[sel], K[sel]
        pool = _counts(Ks, wanted)                                           # sebelum atribut
        if attr:                                                             # atribut dijalankan pada hasil tiap model
            m = _attr_mask(Bs, Ks, wanted, attr, img_rgb.shape[:2])
            Bs, Ks = Bs[m], Ks[m]
        out.append(dict(key=key, name=COMPARE_NAME[key], img=draw_boxes(img_rgb, Bs, Ks, attr),
                        counts=_counts(Ks, wanted), pool=pool, seconds=sec))
    return wanted, n_tiles, out


def run(img_rgb: np.ndarray | None, query: str, on_progress=None, model: str = "yolo"):
    """Seperti analyze(), tetapi hasilnya berupa (citra bertanda, teks ringkasan Markdown). Dipakai mode CLI."""
    img, wanted, counts, n_tiles, seconds, pool = analyze(img_rgb, query, on_progress, model)
    return img, summarize(wanted, counts, n_tiles, seconds, parse_attribute(query)[0], pool)


# --------------------------------------------------------------------------------------
# 5. TAMPILAN WEB (Gradio)
# --------------------------------------------------------------------------------------
EXAMPLES = [["tunjukkan pendarahan"], ["titik merah kecil"], ["bercak kuning"], ["bercak putih"],
            ["pendarahan dan bercak kuning"], ["tanda retinopati diabetik"]]

# Perintah cepat: (teks tombol, isi kolom perintah). Tombol hanya mengisi kolom perintah.
QUICK = [("Pendarahan", "tunjukkan pendarahan"), ("Titik merah kecil", "titik merah kecil"),
         ("Bercak kuning", "bercak kuning"), ("Bercak putih", "bercak putih")]
QUICK_ALL = ("Semua tanda", "tanda retinopati diabetik")
# Perintah atribut: jenis tanda + atribut geometri (dipilih aturan Python, bukan model)
QUICK_ATTR = [("Pendarahan terbesar", "pendarahan terbesar"), ("Bercak kuning di separuh atas", "bercak kuning di separuh atas"),
              ("Titik merah paling kiri", "titik merah paling kiri"), ("Bercak putih paling bawah", "bercak putih paling bawah")]
ATTR_HINT = ("Tambahkan atribut di belakang jenis tanda: <b>terbesar</b>, <b>terkecil</b>, <b>paling atas / bawah / kiri / kanan</b>, "
             "atau <b>di separuh atas / bawah / kiri / kanan</b>. Satu atribut per perintah.")


# ---- potongan HTML untuk tampilan (tidak menyentuh logika model) ----------------------------------
def _hex(cls: str) -> str:
    r, g, b = C.CLASS_COLOR[cls]
    return f"#{r:02X}{g:02X}{b:02X}"


def _card_head(title: str, hint: str = "") -> str:
    hint_html = f'<span class="card-hint">{esc(hint)}</span>' if hint else ""
    return f'<div class="card-head"><h2>{esc(title)}</h2>{hint_html}</div>'


HEADER_HTML = """
<header class="topbar">
  <div class="brand">
    <div class="logo" aria-hidden="true">
      <svg viewBox="0 0 32 32" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2"
           stroke-linecap="round" stroke-linejoin="round">
        <path d="M2 16s5-9 14-9 14 9 14 9-5 9-14 9S2 16 2 16Z"/><circle cx="16" cy="16" r="4.5"/>
        <path d="M16 3v3M16 26v3"/>
      </svg>
    </div>
    <div>
      <h1>Penunjuk Tanda Retinopati Diabetik</h1>
      <p>Tunjukkan lokasi lesi di foto retina dengan perintah teks</p>
    </div>
  </div>
  <div class="pills">
    <span class="pill"><i class="dot" style="background:#5BD38B"></i>YOLOv8 / Grounding DINO</span>
    <span class="pill pill-warn">Bukan diagnosis</span>
  </div>
</header>
"""

PLACEHOLDER_HTML = (
    '<div class="empty-image" role="img" aria-label="Belum ada hasil penandaan">'
    '<svg viewBox="0 0 48 48" width="40" height="40" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="9" width="36" height="30" rx="4"/>'
    '<circle cx="18" cy="20" r="3"/><path d="m6 33 10-9 9 8 6-5 11 9"/></svg>'
    '<p>Citra bertanda muncul di sini</p></div>')


def status_empty() -> str:
    rows = "".join(
        f'<li><i class="dot" style="background:{_hex(c)}"></i>'
        f'<span class="row-name">{esc(awam)}<small>{esc(medis)} ({c})</small></span></li>'
        for c, (_, awam, medis) in LEGEND.items())
    return ('<div class="status status-empty"><p class="status-title">Belum ada hasil</p>'
            '<p class="status-text">Unggah citra fundus, ketik perintah atau pilih perintah cepat, '
            'lalu tekan <b>Tunjukkan tanda</b>. Kotak pada citra akan berwarna seperti ini:</p>'
            f'<ul class="rows rows-key">{rows}</ul></div>')


def status_error(message: str) -> str:
    return (f'<div class="status status-error" role="alert"><p class="status-title">Belum bisa diproses</p>'
            f'<p class="status-text">{esc(message)}</p></div>')


def status_loading(done: int, total: int, elapsed: float, model: str = "yolo") -> str:
    """Panel loading di kartu Ringkasan. total == 0: model masih disiapkan (bar tanpa persentase)."""
    if total:
        pct = round(100 * done / total)
        text = f"Memeriksa potongan citra {done} dari {total}"
        bar = (f'<div class="bar" role="progressbar" aria-label="Progres pemeriksaan" aria-valuemin="0" '
               f'aria-valuemax="100" aria-valuenow="{pct}"><i style="width:{pct}%"></i></div>')
        meta = f"{pct}% · {elapsed:.0f} detik"
    else:
        text = "Menyiapkan model dan memeriksa citra"
        bar = '<div class="bar bar-wait" role="progressbar" aria-label="Menyiapkan model"><i></i></div>'
        meta = f"{elapsed:.0f} detik"
    hint = ("Grounding DINO membutuhkan sekitar 1 menit per citra di CPU. Pemakaian pertama lebih lama karena model dimuat."
            if model in ("gdino", "all") else "Pemakaian pertama lebih lama karena model dimuat.")
    if model == "all":
        hint = "Kedua model dijalankan berurutan (YOLOv8 dulu, lalu Grounding DINO). " + hint
    return (f'<div class="status status-loading" aria-busy="true"><p class="status-title">Sedang memproses</p>'
            f'<p class="status-text">{esc(text)}</p>{bar}'
            f'<p class="fine">{esc(meta)} · Model: {esc(MODEL_NAME[model])}</p><p class="fine">{esc(hint)}</p></div>')


def status_result(wanted: list[str], counts: dict[str, int], n_tiles: int, seconds: float, model: str = "yolo",
                  attr: str | None = None, pool: dict[str, int] | None = None) -> str:
    total = sum(counts[c] for c in wanted)
    stats = [(f"{total}", "Tanda dipilih" if attr else "Tanda terdeteksi"), (f"{n_tiles}", "Potongan diperiksa"),
             (f"{seconds:.1f}".replace(".", ","), "Detik proses")]
    stat_html = "".join(f'<div class="stat"><b>{v}</b><span>{esc(k)}</span></div>' for v, k in stats)
    rows = []
    for c in wanted:
        _, awam, medis = LEGEND[c]
        of = f" · dipilih {counts[c]} dari {pool[c]} terdeteksi" if attr and pool else ""
        rows.append(f'<li><i class="dot" style="background:{_hex(c)}"></i>'
                    f'<span class="row-name">{esc(awam)}<small>{esc(medis)} ({c}){esc(of)}</small></span>'
                    f'<b class="row-count">{counts[c]}</b></li>')
    if total == 0 and attr and _pool_total(wanted, pool):
        note = (f'<p class="status-title">Tidak ada tanda yang memenuhi “{esc(ATTR_LABEL[attr])}”</p>'
                f'<p class="status-text">Model menemukan {_pool_total(wanted, pool)} tanda pada citra, '
                'tetapi tidak ada yang memenuhi atribut itu.</p>')
    elif total == 0:
        note = ('<p class="status-title">Tidak terdeteksi tanda DR</p>'
                '<p class="status-text">Pada jenis tanda yang diminta, model tidak menemukan lesi. '
                'Ini <b>bukan</b> berarti pemeriksaan sudah aman atau tidak ada diabetes.</p>')
    else:
        note = ""
    attr_html = f'<p class="fine">{esc(_attr_note(attr))}</p>' if attr else ""
    return (f'<div class="status status-result" role="status"><div class="stats">{stat_html}</div>{note}'
            f'<ul class="rows">{"".join(rows)}</ul>{attr_html}'
            f'<p class="fine">Model: {esc(MODEL_NAME[model])}.</p>'
            f'<p class="fine">{esc(DISCLAIMER_PLAIN)}</p></div>')


def status_compare(wanted: list[str], n_tiles: int, results: list[dict], attr: str | None = None) -> str:
    """Ringkasan mode Bandingkan semua: jumlah tanda per jenis untuk YOLOv8, Grounding DINO, dan gabungan."""
    by = {r["key"]: r for r in results}
    total = sum(by["hybrid"]["counts"].values())
    secs = by["hybrid"]["seconds"]
    stats = [(f"{total}", "Tanda (gabungan)"), (f"{n_tiles}", "Potongan per model"), (f"{secs:.1f}".replace(".", ","), "Detik total")]
    stat_html = "".join(f'<div class="stat"><b>{v}</b><span>{esc(k)}</span></div>' for v, k in stats)
    head = "".join(f"<th scope='col'>{esc(by[k]['name'])}<small>{by[k]['seconds']:.1f} detik</small></th>".replace(".", ",")
                   for k in ("yolo", "gdino", "hybrid"))
    rows = []
    for c in wanted:
        _, awam, medis = LEGEND[c]
        src = "dari " + ("GDINO" if HYBRID_FROM[c] == "gdino" else "YOLOv8")
        of = lambda k: f"<small>dari {by[k]['pool'][c]}</small>" if attr else ""     # jumlah sebelum atribut
        rows.append(
            f'<tr><th scope="row"><i class="dot" style="background:{_hex(c)}"></i>'
            f'<span class="row-name">{esc(awam)}<small>{esc(medis)} ({c})</small></span></th>'
            f'<td>{by["yolo"]["counts"][c]}{of("yolo")}</td><td>{by["gdino"]["counts"][c]}{of("gdino")}</td>'
            f'<td class="cmp-best">{by["hybrid"]["counts"][c]}<small>{src}{" · dari " + str(by["hybrid"]["pool"][c]) if attr else ""}</small></td></tr>')
    attr_html = f'<p class="fine">{esc(_attr_note(attr))} Dijalankan pada hasil tiap model.</p>' if attr else ""
    note = ""
    if total == 0 and attr:
        note = (f'<p class="status-title">Tidak ada tanda yang memenuhi “{esc(ATTR_LABEL[attr])}” pada hasil gabungan</p>'
                '<p class="status-text">Lihat kolom “dari N”: jumlah tanda yang terdeteksi sebelum atribut dipakai.</p>')
    elif total == 0:
        note = ('<p class="status-title">Tidak terdeteksi tanda DR pada hasil gabungan</p>'
                '<p class="status-text">Ini <b>bukan</b> berarti pemeriksaan sudah aman atau tidak ada diabetes.</p>')
    return (f'<div class="status status-result" role="status"><div class="stats">{stat_html}</div>{note}'
            f'<table class="cmp-table"><thead><tr><th scope="col">Jenis tanda</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>{attr_html}'
            '<p class="fine">Gabungan: tiap jenis tanda memakai model yang lebih baik pada data validasi, '
            'yaitu Grounding DINO untuk titik merah kecil dan bercak kuning, YOLOv8 untuk pendarahan dan bercak putih. '
            'Pemilihan ini dibuat dari data validasi yang sama, jadi hasilnya cenderung terlalu optimistis.</p>'
            f'<p class="fine">{esc(DISCLAIMER_PLAIN)}</p></div>')


def build_ui():
    import gradio as gr

    def handler(img, query, model):
        """Generator: selama model bekerja, kartu Ringkasan menampilkan panel loading sendiri (bukan overlay
        bawaan Gradio yang menimpa dua kartu sekaligus). Pekerjaan berat jalan di thread terpisah.
        Keluaran: [placeholder, gambar tunggal, ringkasan, baris banding, gambar YOLO, gambar GDINO, gambar gabungan]."""
        state = {"done": 0, "total": 0}
        box: dict = {}
        hide_cmp = [gr.update(visible=False)] + [gr.update(value=None)] * 3

        def on_progress(done, total):
            state["done"], state["total"] = done, total

        def work():
            try:
                if model == "all":
                    box["all"] = analyze_all(img, query, on_progress)
                else:
                    box["res"] = analyze(img, query, on_progress, model)
            except (ValueError, FileNotFoundError) as e:     # galat yang bisa dimengerti pengguna / bobot belum ada
                box["err"] = str(e)
            except Exception as e:                           # galat tak terduga: tampilkan ramah, jejak di terminal
                traceback.print_exc()
                box["err"] = f"Terjadi galat saat memproses citra ({type(e).__name__}). Coba lagi atau gunakan citra lain."

        t0 = time.perf_counter()
        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(0.25)                                        # galat input (citra/perintah) selesai di sini, tanpa kedip loading
        while th.is_alive():
            yield (gr.update(visible=True), gr.update(value=None, visible=False),
                   status_loading(state["done"], state["total"], time.perf_counter() - t0, model), *hide_cmp)
            th.join(0.4)
        if "err" in box:
            yield gr.update(visible=True), gr.update(value=None, visible=False), status_error(box["err"]), *hide_cmp
            return
        if "all" in box:
            wanted, n_tiles, results = box["all"]
            attr = parse_attribute(query)[0]                 # perintah sudah lolos validasi, tidak akan galat
            imgs = [gr.update(value=r["img"], label=f'{r["name"]}: {sum(r["counts"].values())} tanda')
                    for r in results]
            yield (gr.update(visible=False), gr.update(value=None, visible=False),
                   status_compare(wanted, n_tiles, results, attr), gr.update(visible=True), *imgs)
            return
        out, wanted, counts, n_tiles, seconds, pool = box["res"]
        yield (gr.update(visible=False), gr.update(value=out, visible=True),
               status_result(wanted, counts, n_tiles, seconds, model, parse_attribute(query)[0], pool), *hide_cmp)

    def setter(text):
        return lambda: text

    with gr.Blocks(title="Penunjuk Tanda Retinopati Diabetik") as demo:
        gr.HTML(HEADER_HTML, elem_id="header")
        with gr.Row(elem_id="main-row"):
            with gr.Column(scale=1, min_width=320):
                with gr.Group(elem_classes="card"):
                    gr.HTML(_card_head("Citra fundus", "unggah JPG/PNG atau ambil dari kamera"))
                    inp = gr.Image(label="Citra fundus", show_label=False, type="numpy", image_mode="RGB",
                                   sources=["upload", "webcam", "clipboard"], height=320, elem_id="inp-img",
                           webcam_options=gr.WebcamOptions(mirror=False, constraints={
                               "video": {"width": {"ideal": 1920}, "height": {"ideal": 1080}}}))
                    query = gr.Textbox(label="Perintah", placeholder="contoh: tunjukkan pendarahan terbesar",
                                       lines=1, max_lines=1, elem_id="query")
                    model_sel = gr.Radio(MODEL_CHOICES, value="yolo", label="Model", elem_id="model-sel",
                                         info="YOLOv8 beberapa detik. Grounding DINO sekitar 1 menit per citra di CPU.")
                    btn = gr.Button("Tunjukkan tanda", variant="primary", elem_id="go")
                with gr.Group(elem_classes="card"):
                    gr.HTML(_card_head("Perintah cepat", "mengisi kolom perintah"))
                    with gr.Row(elem_classes="chips"):
                        chip_btns = [(gr.Button(t, size="sm", elem_classes="chip"), v) for t, v in QUICK]
                    chip_all = gr.Button(QUICK_ALL[0], size="sm", elem_classes="chip chip-wide")
                    gr.HTML(_card_head("Perintah dengan atribut", "mis. terbesar, separuh atas"))
                    with gr.Row(elem_classes="chips"):
                        attr_btns = [(gr.Button(t, size="sm", elem_classes="chip"), v) for t, v in QUICK_ATTR]
                    gr.HTML(f'<p class="fine">{ATTR_HINT}</p>')
            with gr.Column(scale=1, min_width=320):
                with gr.Group(elem_classes="card"):
                    gr.HTML(_card_head("Hasil penandaan", "kotak berwarna sesuai perintah"))
                    placeholder = gr.HTML(PLACEHOLDER_HTML)
                    out_img = gr.Image(label="Hasil penandaan", show_label=False, type="numpy",
                                       interactive=False, visible=False, height=320, elem_id="out-img")
                with gr.Group(elem_classes="card"):
                    gr.HTML(_card_head("Ringkasan hasil"))
                    status = gr.HTML(status_empty())
        with gr.Row(visible=False, elem_id="cmp-row") as cmp_row:
            cmp_imgs = [gr.Image(label=COMPARE_NAME[k], type="numpy", interactive=False, height=360,
                                 elem_classes="cmp-img", buttons=["download", "fullscreen"])
                        for k in ("yolo", "gdino", "hybrid")]

        for b, v in chip_btns + [(chip_all, QUICK_ALL[1])] + attr_btns:
            b.click(setter(v), None, query)
        outs = [placeholder, out_img, status, cmp_row, *cmp_imgs]
        # show_progress="hidden": loading ditampilkan panel sendiri; trigger_mode="once": klik ganda diabaikan saat proses jalan
        kw = dict(show_progress="hidden", trigger_mode="once")
        btn.click(handler, [inp, query, model_sel], outs, **kw)
        query.submit(handler, [inp, query, model_sel], outs, **kw)
    return demo


# CSS dan skrip kecil dipasang lewat launch() (Gradio 6). Warna aksen halaman = warna kotak lesi.
CSS = (Path(__file__).with_name("style.css")).read_text(encoding="utf-8")
HEAD = ("<script>document.documentElement.classList.add('dark');</script>"
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="uji tanpa web: jalur citra fundus")
    ap.add_argument("--query", default="tanda retinopati diabetik")
    ap.add_argument("--out", default=None, help="jalur berkas hasil (kalau kosong, hanya cetak ringkasan)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--model", choices=["yolo", "gdino", "all"], default="yolo",
                    help="model untuk mode --image (all = YOLOv8, GDINO, dan gabungan)")
    a = ap.parse_args()
    if a.image:
        bgr = cv2.imread(a.image)
        if bgr is None:
            sys.exit(f"Tidak bisa membaca citra: {a.image}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if a.model == "all":
            try:
                wanted, n_tiles, results = analyze_all(rgb, a.query)
            except ValueError as e:
                sys.exit(f"Galat: {e}")
            print(f"Perintah -> kelas {wanted}; {n_tiles} potongan per model")
            for r in results:
                print(f"{r['name']:<26} {r['counts']}  ({r['seconds']:.1f} detik)")
                if a.out:
                    path = str(Path(a.out).with_name(f"{Path(a.out).stem}_{r['key']}{Path(a.out).suffix}"))
                    cv2.imwrite(path, cv2.cvtColor(r["img"], cv2.COLOR_RGB2BGR))
                    print(f"  disimpan: {path}")
            return
        try:
            img, md = run(rgb, a.query, model=a.model)
        except ValueError as e:
            sys.exit(f"Galat: {e}")
        print(md)
        if a.out:
            cv2.imwrite(a.out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"\nHasil disimpan: {a.out}")
    else:
        build_ui().launch(server_port=a.port, css=CSS, head=HEAD)


if __name__ == "__main__":
    main()
