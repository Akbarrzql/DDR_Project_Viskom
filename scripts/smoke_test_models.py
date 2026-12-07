"""Smoke test: pastikan model yang diunduh bisa dimuat & inferensi pada satu citra DDR.

  - Grounding DINO zero-shot dengan prompt nama lesi (proposal: query "nama lesi")
  - YOLOv8 load + forward (bobot COCO, belum dilatih untuk lesi — hanya cek pipeline)

Hasil visual disimpan ke reports/smoke_test/.

  python -m scripts.smoke_test_models --model gdino-tiny --split test --image-id 007-4033-200
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import data_utils as D  # noqa: E402


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_gdino(model_key: str, split: str, image_id: str, box_thr: float, text_thr: float):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    path = C.MODELS_DIR / model_key
    dev = device()
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(dev).eval()

    img = Image.open(D.image_path(split, image_id)).convert("RGB")
    # Grounding DINO: frasa dipisah titik, huruf kecil
    prompt = ". ".join(C.CLASS_FULL_NAME[c] for c in C.CLASSES) + "."
    inputs = processor(images=img, text=prompt, return_tensors="pt").to(dev)

    with torch.no_grad():
        for _ in range(3):  # warm-up (kernel MPS pertama lambat)
            model(**inputs)
        if dev == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        out = model(**inputs)
        if dev == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0

    res = processor.post_process_grounded_object_detection(
        out, inputs.input_ids, threshold=box_thr, text_threshold=text_thr,
        target_sizes=[img.size[::-1]])[0]
    labels = res.get("text_labels", res.get("labels"))
    boxes = []
    for b, s, lab in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), labels):
        # GDINO bisa menggabungkan beberapa frasa jadi satu label -> ambil kelas pertama yang disebut
        hits = sorted((lab.find(v), k) for k, v in C.CLASS_FULL_NAME.items() if v in lab)
        boxes.append((hits[0][1] if hits else "?", *map(int, b)))
    print(f"[gdino] device={dev} input={tuple(inputs.pixel_values.shape)} infer={dt * 1000:.0f} ms "
          f"prompt='{prompt}' -> {len(boxes)} kotak (thr={box_thr})")
    for lab in sorted(set(labels)):
        print(f"         {lab!r}: {sum(1 for x in labels if x == lab)}")

    gt = [(r.cls, r.x, r.y, r.x + r.w, r.y + r.h) for r in _gt(split, image_id)]
    vis = np.concatenate([D.draw_boxes(np.array(img), gt, 6), D.draw_boxes(np.array(img), boxes, 6)], axis=1)
    out_dir = C.REPORTS_DIR / "smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{model_key}_{image_id}.jpg"
    Image.fromarray(vis).resize((vis.shape[1] // 3, vis.shape[0] // 3)).save(p, quality=90)
    print(f"         GT={len(gt)} kotak | visual (kiri GT, kanan prediksi): {p.relative_to(C.ROOT)}")


def _gt(split, image_id):
    import pandas as pd
    df = pd.read_csv(C.PROCESSED_DIR / "instances_mask.csv")
    return df[(df.split == split) & (df.image_id == image_id)].itertuples()


def run_yolo(name: str, split: str, image_id: str):
    from ultralytics import YOLO
    m = YOLO(str(C.MODELS_DIR / "yolov8" / f"{name}.pt"))
    r = m.predict(str(D.image_path(split, image_id)), imgsz=640, device=device(), verbose=False)[0]
    print(f"[{name}] ok — {len(m.names)} kelas COCO, {len(r.boxes)} deteksi, "
          f"speed={ {k: round(v, 1) for k, v in r.speed.items()} } ms (belum dilatih untuk lesi)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gdino-tiny", choices=["gdino-tiny", "gdino-base"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--image-id", default="007-4033-200")
    ap.add_argument("--box-thr", type=float, default=0.25)
    ap.add_argument("--text-thr", type=float, default=0.2)
    ap.add_argument("--yolo", default="yolov8s")
    a = ap.parse_args()
    run_gdino(a.model, a.split, a.image_id, a.box_thr, a.text_thr)
    run_yolo(a.yolo, a.split, a.image_id)


if __name__ == "__main__":
    main()
