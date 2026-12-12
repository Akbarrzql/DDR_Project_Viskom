"""Metrik evaluasi deteksi lesi: AP50 per kelas, recall, dan false positive.

File: src/evaluation.py
Dipakai oleh: notebooks/02_zeroshot_val.ipynb

Ground truth = kotak turunan mask (data/processed/instances_mask.csv), sama dengan
data/processed/coco/<split>.json.

Definisi singkat
- AP50   : luas di bawah kurva precision-recall bila prediksi dianggap benar jika IoU >= 0,5
           (cara COCO/pycocotools). Tidak bergantung pada satu threshold skor.
- Recall : bagian lesi GT yang "ditemukan" (dipasangkan ke prediksi dengan IoU >= iou)
           di antara prediksi dengan skor >= threshold.
- FP     : prediksi dengan skor >= threshold yang tidak berpasangan dengan lesi GT mana pun.
Pemasangan bersifat satu-satu, serakah menurut skor tertinggi, per citra per kelas.
"""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pandas as pd

from . import config as C

PRED_DIR = C.REPORTS_DIR / "zeroshot" / "preds"


# ----------------------------------------------------------------------------- loading
def load_gt(split: str) -> pd.DataFrame:
    g = pd.read_csv(C.PROCESSED_DIR / "instances_mask.csv")
    g = g[g.split == split].copy()
    g["x1"], g["y1"] = g.x.astype(float), g.y.astype(float)
    g["x2"], g["y2"] = g.x1 + g.w, g.y1 + g.h
    g["side"] = np.sqrt(g.w * g.h)
    return g.reset_index(drop=True)


def load_preds(split: str, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(prediksi, waktu) satu konfigurasi dari reports/zeroshot/preds/."""
    return (pd.read_csv(PRED_DIR / f"{split}_{name}.csv"),
            pd.read_csv(PRED_DIR / f"{split}_{name}_time.csv"))


def combine(parts: list[tuple[pd.DataFrame, pd.DataFrame, list[str]]]):
    """Gabungkan beberapa run (dua skala): ambil kelas tertentu dari tiap run,
    waktu per citra dijumlahkan."""
    preds = pd.concat([p[p.cls.isin(cls)] for p, _, cls in parts], ignore_index=True)
    t = pd.concat([t for _, t, _ in parts]).groupby("image_id", as_index=False)[["n_tiles", "seconds"]].sum()
    return preds, t


# ----------------------------------------------------------------------------- AP50
def ap50_per_class(split: str, preds: pd.DataFrame, max_det: int = 1000,
                   image_ids: list[str] | None = None) -> dict[str, float]:
    """AP pada IoU 0,5 per kelas dengan pycocotools (maxDets diperbesar ke 1000 karena
    satu citra DDR bisa berisi >400 lesi)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt_json = json.loads((C.PROCESSED_DIR / "coco" / f"{split}.json").read_text())
    stem2id = {im["file_name"].split("/")[-1].rsplit(".", 1)[0]: im["id"] for im in gt_json["images"]}
    code2cat = {c["code"]: c["id"] for c in gt_json["categories"]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_json
        coco_gt.createIndex()
    dets = [dict(image_id=stem2id[r.image_id], category_id=code2cat[r.cls],
                 bbox=[r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1], score=r.score)
            for r in preds.itertuples()]
    if not dets:
        return {c: 0.0 for c in C.CLASSES}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [100, 300, max_det]
        if image_ids is not None:  # evaluasi subset citra (uji cepat)
            ev.params.imgIds = [stem2id[i] for i in image_ids]
        ev.evaluate(); ev.accumulate()
    prec = ev.eval["precision"][0, :, :, 0, -1]  # IoU=0.5, semua recall, semua kelas, area=all, maxDet terbesar
    out = {}
    for c in C.CLASSES:
        k = ev.params.catIds.index(code2cat[c])
        p = prec[:, k]
        out[c] = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
    return out


# ----------------------------------------------------------------------------- matching
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU antar dua kumpulan kotak xyxy: (N,4) x (M,4) -> (N,M)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(gt: pd.DataFrame, preds: pd.DataFrame, thr: float, iou: float = 0.5):
    """Pasangkan prediksi (skor >= thr) ke GT. Kembalikan (gt dengan kolom 'found', preds dengan kolom 'tp')."""
    gt = gt.copy(); gt["found"] = False
    p = preds[preds.score >= thr].sort_values("score", ascending=False).copy(); p["tp"] = False
    for (iid, c), pg in p.groupby(["image_id", "cls"]):
        gg = gt[(gt.image_id == iid) & (gt.cls == c)]
        if gg.empty:
            continue
        M = _iou(pg[["x1", "y1", "x2", "y2"]].to_numpy(), gg[["x1", "y1", "x2", "y2"]].to_numpy())
        used = np.zeros(len(gg), bool)
        for i in range(len(pg)):          # urut skor tertinggi dulu
            m = np.where(used, -1, M[i])
            j = int(m.argmax())
            if m[j] >= iou:
                used[j] = True
                p.loc[pg.index[i], "tp"] = True
        gt.loc[gg.index[used], "found"] = True
    return gt, p


def counts_at(gt: pd.DataFrame, preds: pd.DataFrame, thr: float, iou: float = 0.5) -> pd.DataFrame:
    """Tabel per kelas: n_GT, TP, FP, recall, precision pada threshold skor tertentu."""
    g, p = match(gt, preds, thr, iou)
    rows = {}
    for c in C.CLASSES:
        gc, pc = g[g.cls == c], p[p.cls == c]
        tp, fp = int(pc.tp.sum()), int((~pc.tp).sum())
        rows[c] = dict(n_GT=len(gc), TP=tp, FP=fp,
                       recall=tp / max(len(gc), 1), precision=tp / max(tp + fp, 1))
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- ringkasan
def summarize(split: str, preds: pd.DataFrame, times: pd.DataFrame, thr: float = 0.3,
              gt: pd.DataFrame | None = None) -> dict:
    """Satu baris ringkasan untuk tabel perbandingan konfigurasi:
    AP50 per kelas + rata-rata (mAP50), recall MA & FP pada threshold skor `thr`, waktu per citra."""
    gt = load_gt(split) if gt is None else gt
    ap = ap50_per_class(split, preds)
    cnt = counts_at(gt, preds, thr)
    n_img = gt.image_id.nunique()
    return {**{f"AP50_{c}": ap[c] for c in C.CLASSES},
            "mAP50": float(np.nanmean(list(ap.values()))),
            f"recall_MA@{thr}": cnt.loc["MA", "recall"],
            f"FP@{thr}": int(cnt.FP.sum()),
            "FP/citra": cnt.FP.sum() / n_img,
            "detik/citra (median)": times.seconds.median(),  # median: citra pertama tiap bentuk input
            "detik/citra (rata2)": times.seconds.mean(),     # memicu kompilasi kernel MPS (lonjakan)
            "tile/citra": times.n_tiles.mean()}
