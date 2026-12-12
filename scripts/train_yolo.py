"""Latih YOLOv8 (4 kelas lesi: MA, HE, EX, SE) pada dataset tile.

File: scripts/train_yolo.py
Butuh: data/yolo/t{T}/data.yaml (dari scripts/make_yolo_tiles.py)
Hasil: runs/yolo/t{T}/weights/best.pt (+ results.csv, grafik loss/mAP)

Hiperparameter (sama untuk semua ukuran tile agar perbandingan adil):
  - yolov8s pretrained COCO, imgsz 640, 30 epoch, seed 0
  - scale=0.25 (default 0.5 bisa mengecilkan MA 8 px hingga hilang), flipud=0.5, augmentasi warna default
Jika sesi terputus, jalankan perintah yang sama: otomatis melanjutkan dari last.pt.

Contoh:
  python -m scripts.train_yolo --tile 640
  python -m scripts.train_yolo --tile 640 --epochs 1 --fraction 0.05 --name t640_smoke   # uji cepat
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

RUNS = C.ROOT / "runs" / "yolo"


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
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    from ultralytics import YOLO
    name = a.name or f"t{a.tile}"
    last = RUNS / name / "weights" / "last.pt"
    results = RUNS / name / "results.csv"
    if results.exists() and len(results.read_text().strip().splitlines()) - 1 >= a.epochs:
        print(f"[skip] {name} sudah selesai {a.epochs} epoch -> {RUNS / name / 'weights' / 'best.pt'}")
        return
    if last.exists():
        print(f"[resume] melanjutkan dari {last}")
        YOLO(str(last)).train(resume=True)
        return

    data = C.DATA_DIR / "yolo" / f"t{a.tile}" / "data.yaml"
    assert data.exists(), f"{data} belum ada: jalankan python -m scripts.make_yolo_tiles --tiles {a.tile}"
    local = C.MODELS_DIR / "yolov8" / f"{a.model}.pt"
    model = YOLO(str(local) if local.exists() else f"{a.model}.pt")   # bobot COCO
    model.train(
        data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, fraction=a.fraction,
        workers=a.workers, device=a.device, seed=0, project=str(RUNS), name=name, exist_ok=True,
        scale=0.25, flipud=0.5, fliplr=0.5, plots=True, patience=100,
    )


if __name__ == "__main__":
    main()
