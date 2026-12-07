"""Bangun tabel anotasi terproses dari dataset DDR.

Output (data/processed/):
  images.csv          : metadata per citra (ukuran, statistik warna, ringkasan lesi)
  instances_mask.csv  : instance lesi hasil connected-components dari mask (kotak diturunkan dari mask)
  instances_xml.csv   : kotak dari anotasi Pascal-VOC resmi (lesion_detection), dengan flag duplikat
  coco/{split}.json   : anotasi format COCO (dari mask, duplikat XML tidak dipakai) untuk fine-tuning

Jalankan dari root project:
  python -m scripts.build_annotations
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import data_utils as D  # noqa: E402


def process_one(args):
    split, image_id = args
    img = D.load_image(split, image_id)
    h, w = img.shape[:2]
    fov = D.fov_mask(img)
    pix = img[fov]
    rec = dict(split=split, image_id=image_id, file_name=f"{image_id}{C.IMAGE_EXT}", width=w, height=h,
               fov_frac=float(fov.mean()),
               mean_r=float(pix[:, 0].mean()), mean_g=float(pix[:, 1].mean()), mean_b=float(pix[:, 2].mean()),
               std_gray=float(pix.mean(1).std()))
    insts = []
    for cls in C.CLASSES:
        p = D.mask_path(split, image_id, cls)
        if not p.exists():
            rec[f"has_mask_{cls}"] = False
            rec[f"n_{cls}"] = 0
            rec[f"px_{cls}"] = 0
            continue
        m = D.load_mask(split, image_id, cls)
        if m.shape != (h, w):
            rec["shape_mismatch"] = True
        rec[f"has_mask_{cls}"] = True
        rec[f"px_{cls}"] = int(m.sum())
        comps = D.mask_to_instances(m)
        rec[f"n_{cls}"] = len(comps)
        for c in comps:
            insts.append(dict(split=split, image_id=image_id, cls=cls, img_w=w, img_h=h, **c))

    xml_rows = []
    xp = D.xml_path(split, image_id)
    rec["has_xml"] = xp.exists()
    if xp.exists():
        x = D.parse_det_xml(split, image_id)
        rec["xml_w"], rec["xml_h"] = x["width"], x["height"]
        for o in x["objects"]:
            xml_rows.append(dict(split=split, image_id=image_id, img_w=w, img_h=h, **o))
    return rec, insts, xml_rows


def to_coco(split: str, imgs: pd.DataFrame, inst: pd.DataFrame) -> dict:
    cats = [dict(id=i + 1, name=C.CLASS_FULL_NAME[c], code=c) for i, c in enumerate(C.CLASSES)]
    cat_id = {c: i + 1 for i, c in enumerate(C.CLASSES)}
    im = imgs[imgs.split == split].reset_index(drop=True)
    id_map = {r.image_id: i + 1 for i, r in im.iterrows()}
    images = [dict(id=id_map[r.image_id], file_name=f"{C.SEG_IMAGE_SPLIT_DIR[split]}/{r.file_name}",
                   width=int(r.width), height=int(r.height)) for r in im.itertuples()]
    anns = []
    for k, r in enumerate(inst[inst.split == split].itertuples(), start=1):
        anns.append(dict(id=k, image_id=id_map[r.image_id], category_id=cat_id[r.cls],
                         bbox=[r.x, r.y, r.w, r.h], area=int(r.area), iscrowd=0))
    return dict(info=dict(description=f"DDR lesion ({split}) - boxes derived from masks"),
                images=images, annotations=anns, categories=cats)


def main(workers: int = 4):
    jobs = [(s, i) for s in C.SPLITS for i in D.list_image_ids(s)]
    print(f"Memproses {len(jobs)} citra dengan {workers} worker ...")
    with Pool(workers) as pool:
        results = list(tqdm(pool.imap(process_one, jobs, chunksize=4), total=len(jobs)))

    imgs = pd.DataFrame([r[0] for r in results])
    inst = pd.DataFrame([x for r in results for x in r[1]])
    xml = pd.DataFrame([x for r in results for x in r[2]])

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    imgs.to_csv(C.PROCESSED_DIR / "images.csv", index=False)
    inst.to_csv(C.PROCESSED_DIR / "instances_mask.csv", index=False)
    xml.to_csv(C.PROCESSED_DIR / "instances_xml.csv", index=False)

    coco_dir = C.PROCESSED_DIR / "coco"
    coco_dir.mkdir(exist_ok=True)
    for s in C.SPLITS:
        (coco_dir / f"{s}.json").write_text(json.dumps(to_coco(s, imgs, inst)))

    print(f"images: {len(imgs)} | mask instances: {len(inst)} | xml boxes: {len(xml)}")
    print(f"Tersimpan di {C.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
