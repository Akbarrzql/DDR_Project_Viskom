"""Unduh bobot pretrained yang dipakai project ke folder models/.

  - Grounding DINO (utama, open-vocabulary)  : IDEA-Research/grounding-dino-tiny & -base (HF transformers)
  - YOLOv8 s/m (pembanding closed-set)        : yolov8s.pt, yolov8m.pt (COCO pretrained, Ultralytics)

Contoh:
  python -m scripts.download_models                 # semua
  python -m scripts.download_models --only gdino-tiny yolov8s
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

GDINO = {
    "gdino-tiny": "IDEA-Research/grounding-dino-tiny",   # Swin-T, ~172M param
    "gdino-base": "IDEA-Research/grounding-dino-base",   # Swin-B, ~233M param
}
YOLO = ["yolov8s", "yolov8m"]


def download_gdino(key: str) -> Path:
    from huggingface_hub import snapshot_download
    dst = C.MODELS_DIR / key
    snapshot_download(GDINO[key], local_dir=dst,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md"])
    return dst


def download_yolo(name: str) -> Path:
    from ultralytics.utils.downloads import attempt_download_asset
    dst = C.MODELS_DIR / "yolov8" / f"{name}.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    attempt_download_asset(dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(GDINO) + YOLO, choices=list(GDINO) + YOLO)
    args = ap.parse_args()
    for k in args.only:
        p = download_gdino(k) if k in GDINO else download_yolo(k)
        size = sum(f.stat().st_size for f in ([p] if p.is_file() else p.rglob("*") if p.is_dir() else []) if f.is_file())
        print(f"[ok] {k:12s} -> {p.relative_to(C.ROOT)}  ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
