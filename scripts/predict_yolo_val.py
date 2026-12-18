"""Inferensi YOLOv8 terlatih pada citra val UTUH lewat tiling, simpan prediksi untuk evaluasi.

File: scripts/predict_yolo_val.py
Butuh: runs/yolo/t{T}_e{E}/weights/best.pt (dari scripts/train_yolo.py; E = jumlah epoch)
Hasil: reports/yolo/preds/val_yolo_t{T}_e{E}.csv       (satu baris per kotak; format sama dengan zero-shot)
       reports/yolo/preds/val_yolo_t{T}_e{E}_time.csv  (waktu & jumlah tile per citra)
Metrik dihitung di notebooks/03_yolo_val.ipynb memakai src/evaluation.py.

Tiling & pasca-proses memakai src/tiling.py yang sama dengan Grounding DINO zero-shot
(overlap 128, tile < 2% fundus dibuang, NMS per kelas) agar perbandingan adil.

Contoh:
  python -m scripts.predict_yolo_val --tile 640 --epochs 10   # bobot runs/yolo/t640_e10
  python -m scripts.predict_yolo_val --tile 640 --limit 3        # uji cepat
  python -m scripts.predict_yolo_val --tile 400 --run-name t400_e30_clahe_aug --clahe
                                       # bobot runs/yolo/t400_e30_clahe_aug -> val_yolo_t400_e30_clahe_aug.csv
  python -m scripts.predict_yolo_val --tile 400 --run-name t400_e30_sz800   # dilatih imgsz 800 -> val_yolo_t400_e30_sz800.csv
  python -m scripts.predict_yolo_val --tile 400 --imgsz 800  # bobot 640 diuji di 800 -> val_yolo_t400_e30_i800.csv
imgsz inferensi default = imgsz saat training (dibaca dari bobot), jadi run *_sz800 otomatis diprediksi di 800.
--clahe menerapkan src/preprocess.py pada citra utuh sebelum tiling (sama persis dengan make_yolo_tiles --clahe).
Wajib dipakai untuk bobot yang dilatih pada data CLAHE (nama run berisi "clahe"), dan sebaliknya.
Split test dikunci (butuh --final) sampai konfigurasi dipilih dari val.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import data_utils as D  # noqa: E402
from src.preprocess import apply_clahe_rgb  # noqa: E402
from src.tiling import filter_tile_boxes, merge_tile_predictions, windows_for_image  # noqa: E402

OUT_DIR = C.REPORTS_DIR / "yolo" / "preds"


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30, help="memilih run runs/yolo/t{T}_e{E}")
    ap.add_argument("--weights", default=None, help="default: runs/yolo/t{T}_e{E}/weights/best.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--final", action="store_true", help="wajib untuk split test (evaluasi akhir saja)")
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--min-fov", type=float, default=0.02)
    ap.add_argument("--imgsz", type=int, default=None,
                    help="default: imgsz saat training (dibaca dari bobot); bila berbeda, nama output diberi akhiran _i<imgsz>")
    ap.add_argument("--conf", type=float, default=0.001, help="rendah agar kurva precision-recall (AP) lengkap")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run-name", default=None, help="folder bobot runs/yolo/<run-name>; default t{T}_e{E}")
    ap.add_argument("--clahe", action="store_true", help="CLAHE pada citra utuh sebelum tiling (untuk run *_clahe*)")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        sys.exit("Split test dikunci. Pilih konfigurasi di val dulu, lalu jalankan dengan --final.")
    run = a.run_name or f"t{a.tile}_e{a.epochs}"
    if a.clahe != ("clahe" in run):
        sys.exit(f"Error: run '{run}' dan flag --clahe tidak cocok. Bobot dari data CLAHE harus diprediksi dengan "
                 "--clahe (dan bobot biasa tanpa --clahe), agar citra inferensi sama dengan citra latih.")

    from ultralytics import YOLO
    weights = Path(a.weights or C.ROOT / "runs" / "yolo" / run / "weights" / "best.pt")
    model = YOLO(str(weights))
    names = [model.names[i] for i in range(len(model.names))]
    assert names == C.CLASSES, f"Bobot bukan model 4 kelas lesi: {names}"
    train_imgsz = int(model.overrides.get("imgsz", 640))
    a.imgsz = a.imgsz or train_imgsz
    print(f"[predict] {run} | imgsz inferensi {a.imgsz} (training {train_imgsz})")

    ids = D.list_image_ids(a.split)[: a.limit]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # akhiran _i<imgsz> hanya bila imgsz inferensi != imgsz training, agar hasil lain tidak tertimpa
    suffix = ("" if a.imgsz == train_imgsz else f"_i{a.imgsz}") + ("" if a.limit is None else f"_n{a.limit}")
    name = f"{a.split}_yolo_{run}{suffix}"
    rows, times = [], []
    kw = dict(imgsz=a.imgsz, conf=a.conf, iou=0.6, max_det=300, verbose=False, device=a.device)
    model.predict(np.zeros((a.tile, a.tile, 3), np.uint8), **kw)        # warm-up, tidak diukur

    for iid in tqdm(ids, desc=name):
        img = D.load_image(a.split, iid)
        H, W = img.shape[:2]
        _sync(); t0 = time.perf_counter()
        if a.clahe:                                     # ikut dihitung waktunya (bagian dari pipeline)
            img = apply_clahe_rgb(img)
        wins, fov = windows_for_image(img, a.tile, a.overlap, a.min_fov)
        all_b, all_s, all_k = [], [], []
        for i in range(0, len(wins), a.batch):
            chunk = wins[i:i + a.batch]
            # Ultralytics menganggap array numpy berformat BGR (seperti cv2) -> balik kanal RGB
            crops = [np.ascontiguousarray(img[y:y + h, x:x + w, ::-1]) for x, y, w, h in chunk]
            for (x, y, w, h), r in zip(chunk, model.predict(crops, **kw)):
                if len(r.boxes) == 0:
                    continue
                bp = r.boxes.xyxy.cpu().numpy()
                ok = filter_tile_boxes(bp, (x, y, w, h), (H, W), fov, a.tile, a.overlap)
                all_b.append(bp[ok] + np.array([x, y, x, y], np.float32))
                all_s.append(r.boxes.conf.cpu().numpy()[ok]); all_k.append(r.boxes.cls.cpu().numpy().astype(int)[ok])
        B, S, K = merge_tile_predictions(all_b, all_s, all_k, nms_iou=0.5, max_det=1000)
        _sync(); dt = time.perf_counter() - t0
        rows += [(iid, C.CLASSES[k], *np.round(b, 1), round(float(s), 4)) for b, s, k in zip(B, S, K)]
        times.append((iid, len(wins), round(dt, 3)))

    pd.DataFrame(rows, columns=["image_id", "cls", "x1", "y1", "x2", "y2", "score"]).to_csv(OUT_DIR / f"{name}.csv", index=False)
    t = pd.DataFrame(times, columns=["image_id", "n_tiles", "seconds"])
    t.to_csv(OUT_DIR / f"{name}_time.csv", index=False)
    print(f"[done] {name}: {len(rows)} kotak | {t.seconds.median():.2f} s/citra (median) | {t.n_tiles.mean():.1f} tile/citra")


if __name__ == "__main__":
    main()
