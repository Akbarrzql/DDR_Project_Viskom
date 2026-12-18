"""Hitung Precision / Recall / F1 per kelas dari CSV prediksi citra utuh (IoU 0.5).
Format CSV sama untuk GDINO dan YOLO: image_id, cls, x1, y1, x2, y2, score.

Contoh:
  python -m scripts.f1_from_preds --csv reports/gdino/preds/val_gdino_ep3_t400.csv
  python -m scripts.f1_from_preds --csv ... --thr 0.25 0.2 0.2 0.15   # threshold tetap (urutan MA HE EX SE), mis. untuk test
Tanpa --thr: threshold dipilih per kelas yang memaksimalkan F1 pada split itu (hanya untuk val).

GT = kotak turunan mask (src/evaluation.load_gt, data/processed/instances_mask.csv), SAMA dengan AP50, label training
YOLO, dan threshold di notebooks/03. Versi lama memakai kotak XML deteksi DDR, yang bergeser +1 px di keempat sisi
(konvensi Pascal VOC 1-based). Untuk lesi kecil itu fatal: di val, 26% MA dan 24% EX punya IoU < 0,5 dengan kotak
mask lesi yang sama, sehingga prediksi yang benar terhitung salah dan threshold F1 bias.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import data_utils as D  # noqa: E402
from src import evaluation as E  # noqa: E402


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--thr", type=float, nargs=4, default=None, help="threshold tetap MA HE EX SE")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.split == "test":
        print("[perhatian] split test: pakai --thr dari val, jangan cari threshold di test.")
        if a.thr is None:
            sys.exit("Untuk test wajib beri --thr (threshold hasil val).")

    df = pd.read_csv(a.csv, dtype={"image_id": str})
    ids = D.list_image_ids(a.split)[: a.limit]
    groups = {k: g for k, g in df.groupby(["image_id", "cls"])}
    gt_df = E.load_gt(a.split).astype({"image_id": str})
    gt_groups = {k: g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32) for k, g in gt_df.groupby(["image_id", "cls"])}

    stat = {c: dict(score=[], tp=[], n_gt=0) for c in C.CLASSES}
    for iid in ids:
        for c in C.CLASSES:
            gt = gt_groups.get((iid, c), np.zeros((0, 4), np.float32))
            stat[c]["n_gt"] += len(gt)
            g = groups.get((iid, c))
            if g is None:
                continue
            g = g.sort_values("score", ascending=False)
            pb = g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
            ps = g["score"].to_numpy(np.float32)
            used = np.zeros(len(gt), bool)
            tp = np.zeros(len(pb), bool)
            if len(gt):
                iou = iou_matrix(pb, gt)
                for i in range(len(pb)):            # greedy menurut skor
                    row = np.where(used, -1, iou[i])
                    j = int(row.argmax())
                    if row[j] >= a.iou:
                        used[j] = True
                        tp[i] = True
            stat[c]["score"].append(ps)
            stat[c]["tp"].append(tp)

    rows = []
    for k, c in enumerate(C.CLASSES):
        s = np.concatenate(stat[c]["score"]) if stat[c]["score"] else np.zeros(0)
        t = np.concatenate(stat[c]["tp"]) if stat[c]["tp"] else np.zeros(0, bool)
        n_gt = stat[c]["n_gt"]

        def prf(thr):
            m = s >= thr
            TP = int((t & m).sum()); FP = int(m.sum()) - TP; FN = n_gt - TP
            P = TP / max(TP + FP, 1); R = TP / max(n_gt, 1)
            return P, R, (2 * P * R / (P + R) if P + R > 0 else 0.0), TP, FP, FN

        if a.thr is None:
            thr = max(np.round(np.arange(0.02, 0.95, 0.01), 2), key=lambda x: prf(x)[2])
        else:
            thr = a.thr[k]
        P, R, F1, TP, FP, FN = prf(thr)
        rows.append(dict(cls=c, thr=thr, precision=round(P, 3), recall=round(R, 3), f1=round(F1, 3),
                         TP=TP, FP=FP, FN=FN, n_gt=n_gt))

    r = pd.DataFrame(rows)
    print(r.to_string(index=False))
    print(f"\nmacro-F1 = {r.f1.mean():.3f} | macro-P = {r.precision.mean():.3f} | macro-R = {r.recall.mean():.3f}")
    out = Path(a.csv).with_name(Path(a.csv).stem + "_f1.csv")
    r.to_csv(out, index=False)
    print("tersimpan:", out)


if __name__ == "__main__":
    main()