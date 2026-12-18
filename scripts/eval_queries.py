"""Evaluasi query atribut geometri: Acc@IoU 0,5 (satu kotak) dan precision/recall (himpunan kotak).

File: scripts/eval_queries.py
Cara kerja per kalimat: ambil kotak PREDIKSI model untuk kelas itu (skor >= threshold kelas), jalankan aturan
atribut yang sama (src/queries.py), lalu bandingkan dengan kotak jawaban GT pada IoU 0,5.
Tanpa --preds, gunakan --oracle: kotak GT dipakai sebagai "prediksi" -> harus 100% (uji kewarasan pipeline).

Contoh:
  python -m scripts.eval_queries --oracle
  python -m scripts.eval_queries --preds reports/yolo/preds/val_yolo_t400_e30_sz800.csv --thr-json <json> --name yolo_sz800
  python -m scripts.eval_queries --preds <csv> --thr-json reports/gdino/thresholds.json --name gdino
Split test (8.6) dikunci: butuh --final, dijalankan SEKALI di akhir setelah epoch dan threshold dibekukan dari val.
  python -m scripts.eval_queries --split test --final --preds <csv test> --thr-json <threshold beku> --name gdino_ep12
  python -m scripts.eval_queries --split test --oracle     # boleh tanpa --final: hanya kotak GT, tanpa model
Format CSV prediksi (sama dengan scripts/predict_yolo_val.py): image_id, cls, x1, y1, x2, y2, score.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import queries as Q  # noqa: E402
from scripts.make_queries import OUT_DIR, load_gt_boxes  # noqa: E402

# Threshold per kelas TIDAK punya nilai bawaan lagi: dulu bawaannya threshold YOLO imgsz 640, yang diam-diam salah
# untuk model lain. Threshold beku tiap model ada di reports/final/config.json (evaluasi akhir: scripts/eval_final.py).
IOU = 0.5


def match_count(pred: np.ndarray, gt: np.ndarray) -> int:
    """Banyak pasangan prediksi-GT yang cocok (IoU >= 0,5), serakah per IoU tertinggi, satu-satu."""
    m = Q.iou_matrix(pred, gt)
    tp = 0
    while m.size and m.max() >= IOU:
        i, j = np.unravel_index(m.argmax(), m.shape)
        tp += 1
        m[i, :], m[:, j] = 0, 0
    return tp


def evaluate(queries: pd.DataFrame, preds: pd.DataFrame, thr: dict[str, float]) -> pd.DataFrame:
    keep = preds.score.to_numpy() >= preds.cls.map(thr).to_numpy()
    preds = preds[keep]
    by = {k: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for k, g in preds.groupby(["image_id", "cls"])}
    rows = []
    for q in queries.itertuples():
        hw = (q.img_h, q.img_w)
        gt = np.array(json.loads(q.answer), dtype=float).reshape(-1, 4)
        cand = by.get((q.image_id, q.cls), np.zeros((0, 4)))
        sel = cand[Q.select(cand, q.attribute, hw)]
        tp = match_count(sel, gt)
        rows.append(dict(query_id=q.query_id, style=q.style, attribute=q.attribute, kind=q.kind,
                         n_pred=len(sel), n_gt=len(gt), tp=tp,
                         correct=int(q.kind == "single" and tp == 1)))
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        if g.kind.iloc[0] == "single":
            return pd.Series(dict(n=len(g), metrik="Acc@IoU0.5", nilai=g.correct.mean()))
        p, r = g.tp.sum() / max(g.n_pred.sum(), 1), g.tp.sum() / max(g.n_gt.sum(), 1)
        return pd.Series(dict(n=len(g), metrik="F1(P,R)", nilai=2 * p * r / max(p + r, 1e-9)))
    return res.groupby(["attribute", "style"]).apply(agg, include_groups=False).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--queries", default=None)
    ap.add_argument("--preds", default=None)
    ap.add_argument("--oracle", action="store_true", help="pakai kotak GT sebagai prediksi (harus 100%%)")
    ap.add_argument("--thr-json", default=None, help="JSON threshold per kelas {\"MA\": .., ...}; wajib dengan --preds")
    ap.add_argument("--name", default=None)
    ap.add_argument("--final", action="store_true", help="wajib untuk split test dengan prediksi model (8.6, sekali saja)")
    a = ap.parse_args()
    # --oracle hanya memakai kotak GT (tanpa model), jadi aman untuk memeriksa soal test tanpa membuka test.
    if a.split == "test" and not a.final and not a.oracle:
        sys.exit("Split test dikunci. Evaluasi model di test hanya pada tahap 8.6 dengan --final "
                 "(setelah epoch dan threshold dibekukan dari val). Untuk uji soal tanpa model: --oracle.")

    qpath = Path(a.queries or OUT_DIR / f"queries_{a.split}.csv")
    # image_id sebagai teks: sebagian id DDR berupa angka saja dan bisa terbaca sebagai bilangan oleh pandas
    queries = pd.read_csv(qpath, dtype={"image_id": str})
    if a.preds and not a.thr_json:
        sys.exit("Beri --thr-json (threshold beku per kelas untuk model ini), mis. dari reports/final/config.json.")
    thr = json.loads(Path(a.thr_json).read_text()) if a.thr_json else {}
    if a.oracle:
        preds, thr, name = load_gt_boxes(a.split).assign(score=1.0), {c: 0.0 for c in C.CLASSES}, a.name or "oracle"
    elif a.preds:
        preds, name = pd.read_csv(a.preds, dtype={"image_id": str}), a.name or Path(a.preds).stem
    else:
        sys.exit("Isi --preds <csv> atau pakai --oracle.")

    res = evaluate(queries, preds, thr)
    tab = summarize(res)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_DIR / f"acc_{a.split}_{name}.csv", index=False)

    wide = tab.pivot(index="attribute", columns="style", values="nilai").reindex(Q.ATTRIBUTES)
    wide.insert(0, "metrik", tab.drop_duplicates("attribute").set_index("attribute").metrik.reindex(Q.ATTRIBUTES))
    print(f"== {name} | {a.split} | {len(queries)} kalimat | threshold {thr}")
    print(wide.round(3).to_string())
    one = res[res.kind == "single"]
    print(f"\nRata-rata Acc@IoU0.5 (atribut satu-kotak): awam {one[one["style"] == 'awam'].correct.mean():.3f} | "
          f"baku {one[one["style"] == 'baku'].correct.mean():.3f}")


if __name__ == "__main__":
    main()
