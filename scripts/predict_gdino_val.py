"""Inferensi Grounding DINO (fine-tune) pada citra val UTUH lewat tiling + AP50 (src/evaluation.py).
Alur sama dengan scripts/predict_yolo_val.py -> angka sebanding dengan tabel YOLO di dokumen Bagian 8.

Contoh:
  python -m scripts.predict_gdino_val --limit 3     # uji cepat
  python -m scripts.predict_gdino_val               # val penuh (149 citra)
Split test dikunci (butuh --final).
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
from src import evaluation as E  # noqa: E402
from src.gdino_infer import DEFAULT_CKPT, GDino  # noqa: E402

OUT_DIR = C.REPORTS_DIR / "gdino" / "preds"
YOLO_AP = {"MA": 0.249, "HE": 0.386, "EX": 0.294, "SE": 0.521}      # YOLOv8 tile 400 imgsz 800 (val, citra utuh)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--name", default="gdino_ep3")
    ap.add_argument("--tile", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--min-fov", type=float, default=0.02)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--split", default="val")
    ap.add_argument("--final", action="store_true", help="wajib untuk split test (evaluasi akhir saja)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        sys.exit("Split test dikunci. Pilih konfigurasi di val dulu, lalu jalankan dengan --final.")

    g = GDino(a.ckpt)
    print("checkpoint epoch:", g.epoch)
    ids = D.list_image_ids(a.split)[: a.limit]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if a.limit is None else f"_n{a.limit}"
    name = f"{a.split}_{a.name}_t{a.tile}{suffix}"

    rows, times = [], []
    for iid in tqdm(ids, desc=name):
        img = D.load_image(a.split, iid)
        _sync(); t0 = time.perf_counter()
        B, S, K, nt = g.predict_image(img, a.tile, a.overlap, a.min_fov, a.batch)
        _sync(); dt = time.perf_counter() - t0
        rows += [(iid, C.CLASSES[k], *np.round(b, 1), round(float(s), 4)) for b, s, k in zip(B, S, K)]
        times.append((iid, nt, round(dt, 3)))

    preds = pd.DataFrame(rows, columns=["image_id", "cls", "x1", "y1", "x2", "y2", "score"])
    t = pd.DataFrame(times, columns=["image_id", "n_tiles", "seconds"])
    preds.to_csv(OUT_DIR / f"{name}.csv", index=False)
    t.to_csv(OUT_DIR / f"{name}_time.csv", index=False)
    print(f"[done] {name}: {len(preds)} kotak | {t.seconds.median():.2f} s/citra (median) | {t.n_tiles.mean():.1f} tile/citra")
    if a.no_eval:
        return

    if a.limit is None:
        res = E.summarize(a.split, preds, t, thr=0.2)
        apc = {c: res[f"AP50_{c}"] for c in C.CLASSES}
        print(res)
    else:
        apc = E.ap50_per_class(a.split, preds, image_ids=ids)
    print("GDINO AP50 : " + " | ".join(f"{c} {apc[c]:.3f}" for c in C.CLASSES)
          + f" || mAP50 {np.nanmean(list(apc.values())):.3f}")
    print("YOLO sz800 (val): " + " | ".join(f"{c} {YOLO_AP[c]:.3f}" for c in C.CLASSES) + " || mAP50 0.362")


if __name__ == "__main__":
    main()