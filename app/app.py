"""Web app penunjuk lokasi tanda retinopati diabetik (tahap 8.7, versi YOLOv8 tile 400).

File: app/app.py
Alur: unggah citra fundus + ketik perintah -> perintah diterjemahkan ke kelas lesi lewat kamus istilah awam
      -> citra dipotong tile 400 -> YOLOv8 -> kotak digabung (NMS) -> threshold per kelas -> kotak berwarna.

Jalankan web (dari folder repo, dengan .venv aktif):
  python -m app.app
Uji tanpa web (satu citra, hasil disimpan ke berkas):
  python -m app.app --image contoh.jpg --query "bercak putih" --out hasil.png

Bobot: runs/yolo/t400_e30/weights/best.pt (tidak ada di git; minta dari kelompok / Google Drive).
Alat bantu skrining, BUKAN alat diagnosis.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.tiling import filter_tile_boxes, fov_small, merge_tile_predictions, windows_for_image  # noqa: E402

# --------------------------------------------------------------------------------------
# 1. PENGATURAN (nilai sama dengan evaluasi YOLOv8 tile 400 di Peta Implementasi Bagian 8)
# --------------------------------------------------------------------------------------
WEIGHTS = C.ROOT / "runs" / "yolo" / "t400_e30" / "weights" / "best.pt"
TILE, OVERLAP, MIN_FOV = 400, 128, 0.02      # sama dengan scripts/predict_yolo_val.py
IMGSZ, BATCH = 640, 16                        # tile 400 diperbesar ke 640 untuk YOLO
# Threshold per kelas, dibekukan dari split val (jangan diubah tanpa alasan kuat)
THRESH = {"MA": 0.10, "HE": 0.20, "EX": 0.15, "SE": 0.50}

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


# --------------------------------------------------------------------------------------
# 4. MENGGAMBAR HASIL + RINGKASAN
# --------------------------------------------------------------------------------------
def draw_boxes(img_rgb: np.ndarray, boxes: np.ndarray, cls_idx: np.ndarray) -> np.ndarray:
    out = img_rgb.copy()
    thick = max(2, round(max(out.shape[:2]) / 700))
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


def summarize(wanted: list[str], counts: dict[str, int], n_tiles: int, seconds: float) -> str:
    rows = ["| Warna | Jenis tanda | Istilah medis | Jumlah |", "|---|---|---|---|"]
    for c in wanted:
        icon, awam, medis = LEGEND[c]
        rows.append(f"| {icon} | {awam} | {medis} ({c}) | **{counts[c]}** |")
    total = sum(counts[c] for c in wanted)
    if total == 0:
        head = "### Tidak terdeteksi tanda DR\nPada jenis tanda yang diminta, model tidak menemukan lesi. " \
               "Ini **bukan** berarti pemeriksaan sudah aman atau tidak ada diabetes."
    else:
        head = f"### Terdeteksi {total} tanda"
    return "\n\n".join([head, "\n".join(rows), f"_Diproses {n_tiles} potongan citra dalam {seconds:.1f} detik._", DISCLAIMER])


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


def run(img_rgb: np.ndarray | None, query: str, on_progress=None):
    """Inti aplikasi. Mengembalikan (citra bertanda, teks ringkasan). Galat pengguna -> ValueError(pesan)."""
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
    wanted = parse_query(query)
    if not wanted:
        raise ValueError(
            "Perintah belum dikenali. Coba salah satu: “pendarahan”, “titik merah kecil”, “bercak kuning”, "
            "“bercak putih”, atau “tanda retinopati diabetik” (semua).")
    if not looks_like_fundus(img_rgb):
        raise ValueError("Gambar ini tidak tampak seperti citra fundus (foto retina berwarna merah-oranye "
                         "dengan latar gelap di sekelilingnya). Unggah foto retina yang sesuai.")

    t0 = time.perf_counter()
    B, S, K, n_tiles = detect(img_rgb, on_progress)
    seconds = time.perf_counter() - t0
    sel = np.isin(K, [C.CLASSES.index(c) for c in wanted])      # hanya kelas yang diminta
    B, S, K = B[sel], S[sel], K[sel]
    counts = {c: int((K == C.CLASSES.index(c)).sum()) for c in wanted}
    return draw_boxes(img_rgb, B, K), summarize(wanted, counts, n_tiles, seconds)


# --------------------------------------------------------------------------------------
# 5. TAMPILAN WEB (Gradio)
# --------------------------------------------------------------------------------------
EXAMPLES = [["tunjukkan pendarahan"], ["titik merah kecil"], ["bercak kuning"], ["bercak putih"],
            ["pendarahan dan bercak kuning"], ["tanda retinopati diabetik"]]


def build_ui():
    import gradio as gr

    def handler(img, query, progress=gr.Progress()):
        def on_progress(done, total):
            progress((done, total), desc=f"Memeriksa potongan citra ({done}/{total})")
        try:
            progress(0, desc="Menyiapkan model…")
            get_model()                           # muat model dulu (hanya lama pada pemakaian pertama)
            return run(img, query, on_progress)
        except ValueError as e:                  # galat yang bisa dimengerti pengguna
            raise gr.Error(str(e))
        except FileNotFoundError as e:           # bobot model belum ada
            raise gr.Error(str(e))

    with gr.Blocks(title="Penunjuk Tanda Retinopati Diabetik") as demo:
        gr.Markdown("# Penunjuk Lokasi Tanda Retinopati Diabetik\n"
                    "Unggah foto retina (citra fundus), ketik tanda yang ingin ditunjuk, lalu tekan **Tunjukkan**.")
        gr.Markdown(DISCLAIMER)
        gr.Markdown(legend_markdown())
        with gr.Row():
            with gr.Column():
                inp = gr.Image(label="Citra fundus", type="numpy", image_mode="RGB")
                query = gr.Textbox(label="Perintah", placeholder="contoh: tunjukkan pendarahan")
                gr.Examples(examples=EXAMPLES, inputs=[query], label="Contoh perintah")
                btn = gr.Button("Tunjukkan", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Hasil", type="numpy")
                out_txt = gr.Markdown()
        btn.click(handler, [inp, query], [out_img, out_txt])
        query.submit(handler, [inp, query], [out_img, out_txt])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="uji tanpa web: jalur citra fundus")
    ap.add_argument("--query", default="tanda retinopati diabetik")
    ap.add_argument("--out", default=None, help="jalur berkas hasil (kalau kosong, hanya cetak ringkasan)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if a.image:
        bgr = cv2.imread(a.image)
        if bgr is None:
            sys.exit(f"Tidak bisa membaca citra: {a.image}")
        try:
            img, md = run(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), a.query)
        except ValueError as e:
            sys.exit(f"Galat: {e}")
        print(md)
        if a.out:
            cv2.imwrite(a.out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"\nHasil disimpan: {a.out}")
    else:
        build_ui().launch(server_port=a.port)


if __name__ == "__main__":
    main()
