"""Latih YOLOv8 (4 kelas lesi: MA, HE, EX, SE) pada dataset tile.

File: scripts/train_yolo.py
Butuh: data/yolo/t{T}/data.yaml (dari scripts/make_yolo_tiles.py)
Hasil: runs/yolo/t{T}_e{E}/weights/best.pt (+ results.csv, grafik loss/mAP); E = jumlah epoch

Hiperparameter (sama untuk semua ukuran tile agar perbandingan adil):
  - yolov8s pretrained COCO, imgsz 640, 30 epoch (atau 10 untuk uji pendahuluan), seed 0
  - jadwal proporsional dengan jumlah epoch: warmup = epoch/10, mosaic dimatikan pada epoch/3 terakhir
    (30 epoch -> warmup 3 & close_mosaic 10 = default Ultralytics; 10 epoch -> 1 & 3)
  - scale=0.25 (default 0.5 bisa mengecilkan MA 8 px hingga hilang), flipud=0.5, augmentasi warna default
  - early stopping: berhenti bila mAP validasi tidak membaik selama --patience epoch (default 10)
Eksperimen (opsional, default = perilaku lama):
  --data-suffix _clahe  -> pakai data/yolo/t{T}_clahe/data.yaml (dari make_yolo_tiles --clahe)
  --degrees / --hsv-v / --scale / --mixup -> diteruskan ke model.train (default 0 / 0,4 / 0,25 / 0,
  sama dengan run baseline). Bila salah satu berbeda dari default, nama run diberi akhiran "_aug".
  --imgsz 800           -> input YOLO 800 (default 640); nama run diberi akhiran "_sz800".
  Nama run default: t{T}_e{E}[_sz{imgsz}]{suffix}[_aug], mis. runs/yolo/t400_e30_clahe_aug, runs/yolo/t400_e30_sz800.
Jika sesi terputus, jalankan perintah yang sama: otomatis melanjutkan dari last.pt.
Run yang sudah selesai (termasuk yang berhenti lebih awal karena early stopping) dilewati.

Contoh:
  python -m scripts.train_yolo --tile 400                 # 30 epoch -> runs/yolo/t400_e30 (konfigurasi utama)
  python -m scripts.train_yolo --tile 640 --epochs 10     # opsional, uji pendahuluan -> runs/yolo/t640_e10
  python -m scripts.train_yolo --tile 400 --epochs 1 --fraction 0.05 --name t400_smoke   # uji cepat
  python -m scripts.train_yolo --tile 400 --data-suffix _clahe --degrees 10 --hsv-v 0.5 --mixup 0.1
                                                          # -> runs/yolo/t400_e30_clahe_aug
  python -m scripts.train_yolo --tile 400 --imgsz 800     # -> runs/yolo/t400_e30_sz800
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

RUNS = C.ROOT / "runs" / "yolo"
# Augmentasi yang bisa diatur lewat flag; nilai default = yang dipakai run baseline (t400_e30).
AUG_DEFAULTS = {"degrees": 0.0, "hsv_v": 0.4, "scale": 0.25, "mixup": 0.0}


def _finished(last: Path) -> bool:
    """True bila last.pt adalah checkpoint akhir (Ultralytics menandai epoch = -1 setelah training selesai,
    termasuk bila berhenti lebih awal karena early stopping) -> tidak boleh di-resume."""
    import torch
    return torch.load(last, map_location="cpu", weights_only=False).get("epoch") == -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, required=True)
    ap.add_argument("--model", default="yolov8s")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0, help="porsi data latih (uji cepat)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None, help="0 (CUDA), mps, cpu; default otomatis")
    ap.add_argument("--patience", type=int, default=10, help="early stopping: epoch tanpa perbaikan mAP val")
    ap.add_argument("--name", default=None)
    ap.add_argument("--data-suffix", default="", help='mis. "_clahe" -> data/yolo/t{T}_clahe/data.yaml')
    ap.add_argument("--degrees", type=float, default=AUG_DEFAULTS["degrees"], help="rotasi acak (+/- derajat)")
    ap.add_argument("--hsv-v", type=float, default=AUG_DEFAULTS["hsv_v"], help="variasi kecerahan (fraksi)")
    ap.add_argument("--scale", type=float, default=AUG_DEFAULTS["scale"],
                    help="variasi skala (0,25 = baseline; 0,5 bisa mengecilkan MA 8 px hingga hilang)")
    ap.add_argument("--mixup", type=float, default=AUG_DEFAULTS["mixup"], help="peluang mixup")
    a = ap.parse_args()

    from ultralytics import YOLO
    aug = {"degrees": a.degrees, "hsv_v": a.hsv_v, "scale": a.scale, "mixup": a.mixup}
    tag = "_aug" if aug != AUG_DEFAULTS else ""
    # run 10 & 30 epoch / CLAHE / augmentasi / imgsz lain tidak saling menimpa atau melanjutkan
    sz = "" if a.imgsz == 640 else f"_sz{a.imgsz}"
    name = a.name or f"t{a.tile}_e{a.epochs}{sz}{a.data_suffix}{tag}"
    last = RUNS / name / "weights" / "last.pt"
    results = RUNS / name / "results.csv"
    done_rows = results.exists() and len(results.read_text().strip().splitlines()) - 1 >= a.epochs
    if done_rows or (last.exists() and _finished(last)):
        print(f"[skip] {name} sudah selesai (maks {a.epochs} epoch / early stop) -> {RUNS / name / 'weights' / 'best.pt'}")
        return
    if last.exists():
        print(f"[resume] melanjutkan dari {last}")
        YOLO(str(last)).train(resume=True)
        return

    data = C.DATA_DIR / "yolo" / f"t{a.tile}{a.data_suffix}" / "data.yaml"
    hint = " --clahe" if a.data_suffix == "_clahe" else ""
    print(f"[train] {name} | data {data} | augmentasi {aug}")
    assert data.exists(), f"{data} belum ada: jalankan python -m scripts.make_yolo_tiles --tiles {a.tile}{hint}"
    local = C.MODELS_DIR / "yolov8" / f"{a.model}.pt"
    model = YOLO(str(local) if local.exists() else f"{a.model}.pt")   # bobot COCO
    model.train(
        data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, fraction=a.fraction,
        workers=a.workers, device=a.device, seed=0, project=str(RUNS), name=name, exist_ok=True,
        flipud=0.5, fliplr=0.5, plots=True, patience=a.patience, **aug,
        warmup_epochs=a.epochs / 10, close_mosaic=max(1, round(a.epochs / 3)),
    )


if __name__ == "__main__":
    main()
