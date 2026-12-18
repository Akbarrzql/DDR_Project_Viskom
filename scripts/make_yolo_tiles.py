"""Buat dataset YOLO berbasis tile dari citra DDR + kotak turunan mask.

File: scripts/make_yolo_tiles.py
Hasil (per ukuran tile T):
  data/yolo/t{T}/images/{train,val}/<image_id>_<x>_<y>.jpg   tile citra
  data/yolo/t{T}/labels/{train,val}/<image_id>_<x>_<y>.txt   label YOLO: kelas cx cy w h (0..1)
  data/yolo/t{T}/train.txt  daftar tile latih (tile ber-SE ditulis 3x = oversampling)
  data/yolo/t{T}/val.txt    daftar tile validasi
  data/yolo/t{T}/data.yaml  konfigurasi dataset untuk Ultralytics

Aturan (sama dengan run zero-shot agar adil): overlap 128 px, tile < 2% fundus dibuang.
  - Kotak GT dipotong ke batas tile, dipakai bila >= 50% luasnya ada di tile.
  - Komponen mask <= 2 px (noise) tidak dijadikan label latih.
  - Tile tanpa lesi (negatif) hanya diambil 20% (acak, seed tetap per citra).
Split test TIDAK diproses.

Opsi --clahe: CLAHE (src/preprocess.py) diterapkan pada citra utuh tepat setelah dibaca, SEBELUM tiling.
  Hasil ditulis ke data/yolo/t{T}_clahe/ (data.yaml, train.txt, val.txt menunjuk folder baru);
  dataset tanpa CLAHE (data/yolo/t{T}/) tidak tersentuh. Oversampling SE 3x tetap sama.

Contoh:
  python -m scripts.make_yolo_tiles                       # tile 400, 512, 640 (Colab, ±5-10 menit)
  python -m scripts.make_yolo_tiles --tiles 640 --limit 2 # uji cepat di laptop
  python -m scripts.make_yolo_tiles --tiles 400 --clahe   # -> data/yolo/t400_clahe/
"""
from __future__ import annotations

import argparse
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import data_utils as D  # noqa: E402
from src.preprocess import apply_clahe_rgb  # noqa: E402
from src.tiling import windows_for_image  # noqa: E402

YOLO_DIR = C.DATA_DIR / "yolo"
CLS_ID = {c: i for i, c in enumerate(C.CLASSES)}   # MA=0, HE=1, EX=2, SE=3
SE_REPEAT = 3


def tile_labels(boxes: np.ndarray, cls: np.ndarray, win, min_keep: float = 0.5):
    """Potong kotak GT (xyxy, piksel citra) ke jendela tile -> list (kelas, cx, cy, w, h) ternormalisasi."""
    x, y, w, h = win
    cx1, cy1 = np.clip(boxes[:, 0], x, x + w), np.clip(boxes[:, 1], y, y + h)
    cx2, cy2 = np.clip(boxes[:, 2], x, x + w), np.clip(boxes[:, 3], y, y + h)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    inter = (cx2 - cx1) * (cy2 - cy1)
    keep = (inter > 0) & (inter >= min_keep * area)
    out = []
    for k in np.flatnonzero(keep):
        bx1, by1, bx2, by2 = cx1[k] - x, cy1[k] - y, cx2[k] - x, cy2[k] - y
        out.append((CLS_ID[cls[k]], (bx1 + bx2) / 2 / w, (by1 + by2) / 2 / h, (bx2 - bx1) / w, (by2 - by1) / h))
    return out


def dataset_dir(T: int, clahe: bool = False) -> Path:
    """data/yolo/t{T} (default) atau data/yolo/t{T}_clahe (--clahe)."""
    return YOLO_DIR / f"t{T}{'_clahe' if clahe else ''}"


def process_image(args):
    """Satu citra -> tile untuk semua ukuran T (citra cukup dibaca sekali)."""
    split, iid, gt, tiles, overlap, min_fov, neg_keep, clahe = args
    img = D.load_image(split, iid)
    if clahe:                                                    # citra utuh, sebelum tiling
        img = apply_clahe_rgb(img)
    rng = np.random.default_rng(zlib.crc32(iid.encode()))       # deterministik per citra
    boxes, cls = gt[["x1", "y1", "x2", "y2"]].to_numpy(float), gt.cls.to_numpy()
    records = []
    for T in tiles:
        wins, _ = windows_for_image(img, T, overlap, min_fov)   # src/tiling.py (sama dengan zero-shot)
        root = dataset_dir(T, clahe)
        for win in wins:
            labels = tile_labels(boxes, cls, win)
            if not labels and rng.random() >= neg_keep:
                continue
            x, y, w, h = win
            stem = f"{iid}_{x}_{y}"
            p_img = root / "images" / split / f"{stem}.jpg"
            cv2.imwrite(str(p_img), cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            (root / "labels" / split / f"{stem}.txt").write_text(
                "".join(f"{k} {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for k, a, b, c, d in labels))
            records.append(dict(T=T, split=split, path=str(p_img.resolve()), n=len(labels),
                                has_SE=any(k == CLS_ID["SE"] for k, *_ in labels)))
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", nargs="*", type=int, default=[400, 512, 640])
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--min-fov", type=float, default=0.02)
    ap.add_argument("--neg-keep", type=float, default=0.2, help="porsi tile tanpa lesi yang diambil")
    ap.add_argument("--min-area", type=int, default=3, help="komponen mask lebih kecil = noise, tidak dilabel")
    ap.add_argument("--limit", type=int, default=None, help="hanya N citra per split (uji cepat)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--clahe", action="store_true", help="CLAHE pada citra utuh sebelum tiling -> data/yolo/t{T}_clahe/")
    a = ap.parse_args()
    assert "test" not in a.splits, "Split test tidak dipakai untuk membuat data latih/validasi."

    inst = pd.read_csv(C.PROCESSED_DIR / "instances_mask.csv")
    inst = inst[inst.area >= a.min_area]
    inst = inst.assign(x1=inst.x, y1=inst.y, x2=inst.x + inst.w, y2=inst.y + inst.h)
    for T in a.tiles:
        for sp in a.splits:
            (dataset_dir(T, a.clahe) / "images" / sp).mkdir(parents=True, exist_ok=True)
            (dataset_dir(T, a.clahe) / "labels" / sp).mkdir(parents=True, exist_ok=True)

    jobs = []
    for sp in a.splits:
        g = inst[inst.split == sp]
        for iid in D.list_image_ids(sp)[: a.limit]:
            jobs.append((sp, iid, g[g.image_id == iid], a.tiles, a.overlap, a.min_fov, a.neg_keep, a.clahe))
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in tqdm(ex.map(process_image, jobs), total=len(jobs), desc="tiling"):
            recs += r
    df = pd.DataFrame(recs)

    for T in a.tiles:
        root, d = dataset_dir(T, a.clahe), df[df["T"] == T]
        tr, va = d[d.split == "train"], d[d.split == "val"]
        train_list = list(tr.path) + list(tr[tr.has_SE].path) * (SE_REPEAT - 1)   # oversampling SE
        (root / "train.txt").write_text("\n".join(train_list) + "\n")
        (root / "val.txt").write_text("\n".join(va.path) + "\n")
        names = "\n".join(f"  {i}: {c}" for i, c in enumerate(C.CLASSES))
        # as_posix(): path dengan "/" juga di Windows (backslash bisa bermasalah di YAML)
        (root / "data.yaml").write_text(f"path: {root.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n")
        print(f"[{root.name}] train: {len(tr)} tile ({(tr.n > 0).sum()} berlesi, {tr.has_SE.sum()} ber-SE x{SE_REPEAT}) "
              f"-> {len(train_list)} baris | val: {len(va)} tile | {root / 'data.yaml'}")


if __name__ == "__main__":
    main()
