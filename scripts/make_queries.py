"""Generator kalimat perintah atribut geometri (tahap 8.4) dari kotak GT (turunan mask).

File: scripts/make_queries.py
Hasil: reports/queries/queries_{split}.csv        (satu baris per kalimat; jawaban = kotak GT)
       reports/queries/queries_{split}_check.csv  (sampel untuk diperiksa manual, kolom `benar_manual` kosong)
       reports/queries/check/*.jpg                (gambar jawaban untuk pemeriksaan manual; opsional --render;
                                                   folder check_{split}/ untuk split selain val)
Cache: data/processed/gt_boxes_{split}.csv (kotak GT dari mask; tidak masuk git)

Aturan (src/queries.py): kalimat hanya dibuat bila jawabannya tegas (tidak ambigu).
Setiap pasangan (citra, kelas, atribut) menghasilkan DUA kalimat: gaya `awam` ("pendarahan terbesar")
dan gaya `baku` ("hemorrhage terbesar") agar nama lesi vs istilah awam bisa dibandingkan pada jawaban yang sama.

Contoh:
  python -m scripts.make_queries --split val
  python -m scripts.make_queries --split val --per-image 6 --render 12
Split test dikunci (butuh --final) sampai evaluasi akhir (tahap 8.6).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import data_utils as D  # noqa: E402
from src import queries as Q  # noqa: E402

OUT_DIR = C.REPORTS_DIR / "queries"


def load_gt_boxes(split: str) -> pd.DataFrame:
    """Kotak GT per citra (xyxy) dari mask: kolom image_id, cls, x1, y1, x2, y2, img_h, img_w."""
    cache = C.PROCESSED_DIR / f"gt_boxes_{split}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for iid in tqdm(D.list_image_ids(split), desc=f"kotak GT {split}"):
        w, h = Image.open(D.image_path(split, iid)).size
        for cls in C.CLASSES:
            if not D.mask_path(split, iid, cls).exists():
                continue
            for c in D.mask_to_instances(D.load_mask(split, iid, cls)):
                rows.append((iid, cls, c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"], h, w))
    df = pd.DataFrame(rows, columns=["image_id", "cls", "x1", "y1", "x2", "y2", "img_h", "img_w"])
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


# Banyak nama awam per kelas pada rilis pertama 8.4 (sebelum kosakata dipindah ke src/config.py).
# `rng.choice` atas daftar sepanjang ini tetap dipanggil agar urutan acak, yaitu SOAL yang terpilih
# (dan hasil pemeriksaan manualnya), tidak berubah walau isi config diedit. Nama pada kalimat dipilih
# dengan `name_rng` terpisah dari config.
LEGACY_N_AWAM = {"MA": 1, "HE": 2, "EX": 2, "SE": 2}


def build(gt: pd.DataFrame, per_image: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    name_rng = random.Random(seed + 1000)
    out = []
    for iid, g in gt.groupby("image_id"):
        hw = (int(g.img_h.iloc[0]), int(g.img_w.iloc[0]))
        pool = []                                            # kandidat (kelas, atribut) yang jawabannya tegas
        for cls in C.CLASSES:
            boxes = g[g.cls == cls][["x1", "y1", "x2", "y2"]].to_numpy(float)
            for attr in Q.ATTRIBUTES:
                if Q.is_clear(boxes, attr, hw):
                    pool.append((cls, attr, boxes))
        for cls, attr, boxes in rng.sample(pool, min(per_image, len(pool))):
            ans = boxes[Q.select(boxes, attr, hw)]
            rng.choice(range(LEGACY_N_AWAM[cls]))            # jaga urutan acak (lihat LEGACY_N_AWAM)
            for style, name in (("awam", name_rng.choice(Q.AWAM_NAMES[cls])), ("baku", Q.BAKU_NAMES[cls])):
                out.append(dict(image_id=iid, query=Q.make_sentence(name, attr), style=style, cls=cls,
                                attribute=attr, kind="single" if attr in Q.SINGLE else "set",
                                n_cand=len(boxes), img_h=hw[0], img_w=hw[1],
                                answer=json.dumps(np.round(ans, 1).tolist())))
    df = pd.DataFrame(out)
    df.insert(0, "query_id", [f"q{i:05d}" for i in range(len(df))])
    return df


def render(df: pd.DataFrame, split: str, n: int, seed: int):
    """Simpan n gambar jawaban (kotak jawaban hijau, kotak lain kelas itu abu-abu) untuk dicek manual."""
    d = OUT_DIR / ("check" if split == "val" else f"check_{split}")   # nomor soal tiap split mulai dari q00000
    d.mkdir(parents=True, exist_ok=True)
    gt = load_gt_boxes(split)
    rows = df[df["style"] == "awam"].sample(min(n, (df["style"] == "awam").sum()), random_state=seed)
    for r in rows.itertuples():
        img = cv2.cvtColor(np.array(Image.open(D.image_path(split, r.image_id)).convert("RGB")), cv2.COLOR_RGB2BGR)
        for b in gt[(gt.image_id == r.image_id) & (gt.cls == r.cls)][["x1", "y1", "x2", "y2"]].to_numpy(int):
            cv2.rectangle(img, tuple(b[:2] - 4), tuple(b[2:] + 4), (160, 160, 160), 3)
        for b in np.array(json.loads(r.answer), dtype=int):
            cv2.rectangle(img, tuple(b[:2] - 8), tuple(b[2:] + 8), (0, 220, 0), 6)
        s = 1100 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.putText(img, f"{r.query_id}: {r.query}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imwrite(str(d / f"{r.query_id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--final", action="store_true", help="wajib untuk split test (evaluasi akhir saja)")
    ap.add_argument("--per-image", type=int, default=6, help="maks. pasangan (kelas, atribut) per citra")
    ap.add_argument("--check", type=float, default=0.05, help="porsi sampel untuk pemeriksaan manual")
    ap.add_argument("--render", type=int, default=0, help="jumlah gambar pemeriksaan manual yang dibuat")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        sys.exit("Split test dikunci. Buat kalimat test hanya di evaluasi akhir (tahap 8.6) dengan --final.")

    gt = load_gt_boxes(a.split)
    df = build(gt, a.per_image, a.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"queries_{a.split}.csv", index=False)
    chk = df[df["style"] == "awam"].sample(frac=a.check, random_state=a.seed)[["query_id", "image_id", "query", "attribute", "n_cand"]]
    chk.assign(benar_manual="").to_csv(OUT_DIR / f"queries_{a.split}_check.csv", index=False)
    if a.render:
        render(df, a.split, a.render, a.seed)

    print(f"{a.split}: {gt.image_id.nunique()} citra berlesi -> {len(df)} kalimat "
          f"({(df["style"] == 'awam').sum()} awam + {(df["style"] == 'baku').sum()} baku)")
    print(df[df["style"] == "awam"].groupby("attribute").size().reindex(Q.ATTRIBUTES).to_string())
    print(f"sampel pemeriksaan manual: {len(chk)} kalimat -> queries_{a.split}_check.csv")
    print(f"Tersimpan di {OUT_DIR}")


if __name__ == "__main__":
    main()
