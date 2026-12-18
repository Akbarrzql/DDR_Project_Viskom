"""Latih YOLOv8s pada dataset tile; bila terputus, dilanjutkan dari last.pt."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

RUNS = C.ROOT / "runs" / "yolo"
# nilai bawaan = run baseline t400_e30; nilai lain menambah akhiran _aug
AUG_DEFAULTS = {"degrees": 0.0, "hsv_v": 0.4, "scale": 0.25, "mixup": 0.0}


def _finished(last: Path) -> bool:
    """Ultralytics menandai epoch = -1 bila training selesai (termasuk early stopping)."""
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
    ap.add_argument("--patience", type=int, default=10, help="epoch tanpa perbaikan sebelum berhenti")
    ap.add_argument("--name", default=None)
    ap.add_argument("--data-suffix", default="", help='mis. "_clahe" untuk data/yolo/t{T}_clahe')
    ap.add_argument("--degrees", type=float, default=AUG_DEFAULTS["degrees"], help="rotasi acak (+/- derajat)")
    ap.add_argument("--hsv-v", type=float, default=AUG_DEFAULTS["hsv_v"], help="variasi kecerahan (fraksi)")
    ap.add_argument("--scale", type=float, default=AUG_DEFAULTS["scale"],
                    help="variasi skala")
    ap.add_argument("--mixup", type=float, default=AUG_DEFAULTS["mixup"], help="peluang mixup")
    a = ap.parse_args()

    from ultralytics import YOLO
    aug = {"degrees": a.degrees, "hsv_v": a.hsv_v, "scale": a.scale, "mixup": a.mixup}
    tag = "_aug" if aug != AUG_DEFAULTS else ""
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
