"""Prediksi zero-shot Grounding DINO untuk beberapa ukuran tile."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import data_utils as D  # noqa: E402
from src.zeroshot import GDinoZeroShot  # noqa: E402

ALL = ["MA", "HE", "EX", "SE"]
# nama -> (ukuran tile, None = citra utuh; kelas di prompt)
CONFIGS = {
    "full_4cls": (None, ALL),
    "t640_4cls": (640, ALL),
    "t512_4cls": (512, ALL),
    "t400_4cls": (400, ALL),
    # dua skala: lesi kecil di tile kecil, lesi besar di tile besar
    "t400_MA-EX": (400, ["MA", "EX"]),
    "t640_HE-SE": (640, ["HE", "SE"]),
    "full_HE-SE": (None, ["HE", "SE"]),
}
OUT_DIR = C.REPORTS_DIR / "zeroshot" / "preds"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--split", default="val")
    ap.add_argument("--final", action="store_true", help="wajib untuk split test")
    ap.add_argument("--model", default="gdino-tiny")
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=1)  # di RAM 8 GB batch >1 malah lebih lambat
    ap.add_argument("--limit", type=int, default=None, help="hanya N citra pertama")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        sys.exit("Split test dikunci. Pilih konfigurasi di val dulu, lalu jalankan dengan --final.")

    ids = D.list_image_ids(a.split)[: a.limit]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gd = GDinoZeroShot(a.model)
    print(f"device={gd.dev} model={a.model} split={a.split} n_citra={len(ids)}")

    # pemanasan supaya waktu citra pertama tidak ikut terukur
    img0 = D.load_image(a.split, ids[0])
    gd.predict_image(img0[:640, :640], ALL, tile=None)

    for name in a.configs:
        tile, classes = CONFIGS[name]
        suffix = "" if a.limit is None else f"_n{a.limit}"
        p_pred = OUT_DIR / f"{a.split}_{name}{suffix}.csv"
        p_time = OUT_DIR / f"{a.split}_{name}{suffix}_time.csv"
        if p_pred.exists():
            print(f"[skip] {p_pred.name} sudah ada")
            continue
        # disimpan per citra ke .partial supaya bisa dilanjutkan bila terhenti
        part_pred, part_time = p_pred.with_suffix(".partial"), p_time.with_suffix(".partial")
        done = set(pd.read_csv(part_time).image_id) if part_time.exists() else set()
        if not part_time.exists():
            part_pred.write_text("image_id,cls,x1,y1,x2,y2,score\n")
            part_time.write_text("image_id,n_tiles,seconds\n")
        for iid in tqdm([i for i in ids if i not in done], desc=name):
            img = D.load_image(a.split, iid)
            r = gd.predict_image(img, classes, tile=tile, overlap=a.overlap, batch_size=a.batch_size)
            with part_pred.open("a") as f:
                for (x1, y1, x2, y2), s, c in zip(r["boxes"], r["scores"], r["cls"]):
                    f.write(f"{iid},{c},{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f},{s:.4f}\n")
            with part_time.open("a") as f:
                f.write(f"{iid},{r['n_tiles']},{r['seconds']:.3f}\n")
        part_pred.rename(p_pred); part_time.rename(p_time)
        t = pd.read_csv(p_time)
        print(f"[done] {name}: {t.seconds.mean():.2f} s/citra, {t.n_tiles.mean():.1f} tile/citra", flush=True)

if __name__ == "__main__":
    main()
