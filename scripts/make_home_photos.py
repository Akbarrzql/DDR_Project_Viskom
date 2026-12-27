"""Siapkan foto retina asli untuk Beranda dari split val DDR (CC BY-NC-SA 4.0).

    python -m scripts.make_home_photos

Hasil di frontend/static/retina/: tiga foto untuk "Mencari lesi dengan kalimat", empat potongan lesi, dan
boxes.json berisi kotak penanda asli dataset (diturunkan dari mask) dalam skala 0-400.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

OUT = C.ROOT / "frontend" / "static" / "retina"
SCENES = {"kuning-kiri": ("007-5844-300", ["EX"]), "titik-merah": ("20170527183435821", ["MA", "HE"]),
          "putih-atas": ("007-6240-300", ["SE"])}
CROPS = {"MA": ("007-5843-300", 2.2), "HE": ("20170627170652393", 0.9), "EX": ("007-6907-400", 0.9),
         "SE": ("007-6240-300", 0.9)}
UNIT = 400  # sama dengan viewBox di home.html


def fundus_square(image: Image.Image) -> tuple[int, int, int, int]:
    """Persegi yang membungkus lingkaran retina, berpusat di tengah citra (dasar 'kiri' dan 'atas')."""
    bright = np.asarray(image.convert("L").resize((400, round(400 * image.height / image.width)))) > 25
    columns = np.flatnonzero(bright.mean(axis=0) > 0.05)
    scale = image.width / 400
    half = min(max(200 - columns[0], columns[-1] - 200) * scale, image.width / 2)
    cx, cy = image.width / 2, image.height / 2
    return tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    photos = {p.name: p for p in (C.ROOT / "data" / "DDR").resolve().rglob("*.jpg")}
    boxes = pd.read_csv(C.ROOT / "data" / "processed" / "instances_mask.csv")
    scenes = {}
    for name, (image_id, classes) in SCENES.items():
        image = Image.open(photos[f"{image_id}.jpg"]).convert("RGB")
        left, top, right, bottom = fundus_square(image)
        image.crop((left, top, right, bottom)).resize((720, 720), Image.LANCZOS).save(OUT / f"{name}.webp", quality=84)
        k = UNIT / (right - left)
        rows = boxes[(boxes.image_id == image_id) & boxes.cls.isin(classes)]
        scenes[name] = [{"label": r.cls, "box": [round((r.x - left) * k, 1), round((r.y - top) * k, 1),
                                                 round(r.w * k, 1), round(r.h * k, 1)]} for r in rows.itertuples()]
    (OUT / "boxes.json").write_text(json.dumps(scenes, indent=1), encoding="utf-8")
    for code, (image_id, zoom) in CROPS.items():
        rows = boxes[(boxes.image_id == image_id) & (boxes.cls == code)]
        r = rows.loc[rows[["w", "h"]].max(axis=1).idxmax()]
        half = max(r.w, r.h) * zoom
        area = tuple(round(v) for v in (r.cx - half, r.cy - half, r.cx + half, r.cy + half))
        image = Image.open(photos[f"{image_id}.jpg"]).convert("RGB")
        image.crop(area).resize((200, 200), Image.LANCZOS).save(OUT / f"{code.lower()}.webp", quality=86)
    print({name: len(items) for name, items in scenes.items()}, sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
