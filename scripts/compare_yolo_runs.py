"""Bandingkan dua run YOLOv8 di split val: AP50 per kelas + mAP50 (citra utuh, src/evaluation.ap50_per_class).

File: scripts/compare_yolo_runs.py
Butuh: reports/yolo/preds/val_yolo_<run>.csv untuk kedua run (dari scripts/predict_yolo_val.py)
Hasil: tabel berdampingan di layar + reports/yolo/compare_<out>.csv

AP50 tidak bergantung pada threshold skor, jadi perbandingan adil tanpa memilih threshold baru.
Hanya split val (split test tetap dikunci sampai evaluasi akhir).

Contoh:
  python -m scripts.compare_yolo_runs                       # t400_e30 vs t400_e30_clahe_aug
  python -m scripts.compare_yolo_runs --base t400_e30 --new t640_e30 --out t400_vs_t640
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import evaluation as E  # noqa: E402

PRED_DIR = C.REPORTS_DIR / "yolo" / "preds"


def ap_row(run: str) -> dict[str, float]:
    path = PRED_DIR / f"val_yolo_{run}.csv"
    if not path.exists():
        sys.exit(f"Error: {path} belum ada. Jalankan scripts.predict_yolo_val untuk run '{run}' dulu.")
    ap = E.ap50_per_class("val", pd.read_csv(path, dtype={"image_id": str}))
    return {**ap, "mAP50": sum(ap.values()) / len(ap)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="t400_e30", help="run baseline (nama file val_yolo_<base>.csv)")
    ap.add_argument("--new", default="t400_e30_clahe_aug", help="run eksperimen")
    ap.add_argument("--out", default="clahe_aug", help="-> reports/yolo/compare_<out>.csv")
    a = ap.parse_args()

    tab = pd.DataFrame({a.base: ap_row(a.base), a.new: ap_row(a.new)})
    tab["selisih"] = tab[a.new] - tab[a.base]
    tab.index.name = "AP50"
    print(f"== AP50 val (IoU 0,5, citra utuh): {a.base} vs {a.new}")
    print(tab.round(4).to_string())
    better = tab.loc["mAP50", "selisih"] > 0
    print(f"\nmAP50 {'NAIK' if better else 'TIDAK naik'} {tab.loc['mAP50', 'selisih']:+.4f} "
          f"({tab.loc['mAP50', a.base]:.4f} -> {tab.loc['mAP50', a.new]:.4f})")
    out = C.REPORTS_DIR / "yolo" / f"compare_{a.out}.csv"
    tab.to_csv(out)
    print("tersimpan:", out)


if __name__ == "__main__":
    main()
