"""scripts/probe_gdino_queries.py — diagnosis zero-shot Grounding DINO (dipakai di notebook 02, bagian 7).

Pertanyaan: apakah model sebenarnya punya kotak seukuran lesi di antara 900 query-nya,
tetapi skornya rendah sehingga terbuang oleh min_score=0.05 / topk=300?
Caranya: ambil satu tile 400 di sekitar kumpulan MA/EX pada N citra val, ambil SEMUA 900 query
(min_score=0, topk=900), lalu hitung berapa GT yang tertangkap IoU >= 0.5 oleh query mana pun.

Ringan, bisa di laptop (MPS/CPU):  python scripts/probe_gdino_queries.py --n 3
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data_utils as D, evaluation as E  # noqa: E402
from src.zeroshot import GDinoZeroShot  # noqa: E402


def iou_mat(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None] - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="jumlah citra val (yang MA-nya terbanyak)")
    ap.add_argument("--tile", type=int, default=400)
    args = ap.parse_args()
    T = args.tile
    gt = E.load_gt("val")
    model = GDinoZeroShot("gdino-tiny")
    for iid in gt[gt.cls == "MA"].image_id.value_counts().index[: args.n]:
        img = D.load_image("val", iid)
        g = gt[(gt.image_id == iid) & gt.cls.isin(["MA", "EX"])]
        x0, y0 = max(int(g.x1.median()) - T // 2, 0), max(int(g.y1.median()) - T // 2, 0)
        crop = img[y0:y0 + T, x0:x0 + T]
        gg = g[(g.x1 >= x0) & (g.y1 >= y0) & (g.x2 <= x0 + T) & (g.y2 <= y0 + T)]
        G = gg[["x1", "y1", "x2", "y2"]].values - [x0, y0, x0, y0]
        b, s, _ = model.predict_crops([Image.fromarray(crop)], ["MA", "EX"], min_score=0.0, topk=900)[0]
        B, s = np.asarray(b) * T, np.asarray(s)           # urut skor menurun
        side = np.sqrt((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]))
        I = iou_mat(B, G)
        hit = I.max(1) >= 0.5
        print(f"\n{iid}: {len(G)} GT MA+EX di tile (median sisi "
              f"{np.median(np.sqrt((G[:, 2] - G[:, 0]) * (G[:, 3] - G[:, 1]))):.1f} px)")
        print(f"  {len(B)} query: median sisi {np.median(side):.0f} px, sisi<32 px: {int((side < 32).sum())}, "
              f"skor maks {s.max():.3f}")
        print(f"  GT tertangkap query mana pun: IoU>=0.5 {int((I.max(0) >= .5).sum())}/{len(G)}, "
              f"IoU>=0.3 {int((I.max(0) >= .3).sum())}/{len(G)}")
        if hit.any():
            print(f"  skor tertinggi query yang kena: {s[hit].max():.3f} (peringkat ke-{int(np.where(hit)[0].min()) + 1})")


if __name__ == "__main__":
    main()
