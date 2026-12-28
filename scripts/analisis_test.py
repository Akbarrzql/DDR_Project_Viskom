"""Analisis tambahan hasil test: interval bootstrap per citra dan AP50 per ukuran lesi (konfigurasi tetap beku)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys

import numpy as np
import pandas as pd

from src import config as C

FINAL = C.REPORTS_DIR / "final"
NAMES = {"yolo": "YOLOv8 (sz800)", "gdino": "Grounding DINO ep12", "gabungan": "Gabungan"}
# sisi kotak = sqrt(w*h) dalam piksel citra asli; batas digeser 0,5 karena rentang COCO inklusif di kedua ujung
AREAS = {"semua": (0, 1e10), "kecil (<10 px)": (0, 99.5), "sedang (10-32 px)": (99.5, 1023.5),
         "besar (>=32 px)": (1023.5, 1e10)}
REC_THRS = np.linspace(0, 1, 101)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pred_path(split: str, key: str, cfg: dict):
    f = C.ROOT / cfg["models"][key]["preds"].format(split=split)
    alt = FINAL / f"{key}_preds" / f.name  # lokasi unduhan dari Drive
    return f if f.exists() else alt


def gt_coco(split: str):
    from pycocotools.coco import COCO
    d = json.loads((C.PROCESSED_DIR / "coco" / f"{split}.json").read_text())
    for a in d["annotations"]:  # area kotak, bukan area mask, agar sama dengan deteksi
        a["area"] = a["bbox"][2] * a["bbox"][3]
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO(); g.dataset = d; g.createIndex()
    return g


def evaluate(coco_gt, preds: pd.DataFrame):
    """Matching IoU 0,5 per citra, kelas, dan rentang ukuran (sekali saja)."""
    from pycocotools.cocoeval import COCOeval
    stem2id = {im["file_name"].split("/")[-1].rsplit(".", 1)[0]: im["id"] for im in coco_gt.dataset["images"]}
    code2cat = {c["code"]: c["id"] for c in coco_gt.dataset["categories"]}
    dets = [dict(image_id=stem2id[r.image_id], category_id=code2cat[r.cls],
                 bbox=[r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1], score=r.score) for r in preds.itertuples()]
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.params.maxDets = [1000]
        ev.params.areaRng = list(AREAS.values())
        ev.params.areaRngLbl = list(AREAS)
        ev.evaluate()
    p = ev.params
    img_idx = {i: k for k, i in enumerate(p.imgIds)}
    nA, nI = len(p.areaRng), len(p.imgIds)
    out = {}
    for ci, cat in enumerate(p.catIds):
        code = next(c["code"] for c in coco_gt.dataset["categories"] if c["id"] == cat)
        for ai, lbl in enumerate(p.areaRngLbl):
            sc, tp, ign, im = [], [], [], []
            ngt = np.zeros(nI)
            for ii in range(nI):
                e = ev.evalImgs[ci * nA * nI + ai * nI + ii]
                if e is None:
                    continue
                ngt[ii] = int((~np.asarray(e["gtIgnore"], bool)).sum())
                sc.append(np.asarray(e["dtScores"])); tp.append(e["dtMatches"][0] > 0)
                ign.append(e["dtIgnore"][0].astype(bool)); im.append(np.full(len(e["dtScores"]), img_idx[e["image_id"]]))
            sc, tp, ign, im = (np.concatenate(x) if x else np.zeros(0) for x in (sc, tp, ign, im))
            o = np.argsort(-sc, kind="mergesort")
            out[(code, lbl)] = dict(tp=tp[o].astype(bool), ign=ign[o].astype(bool), img=im[o].astype(int), ngt=ngt)
    return out, nI


def ap_weighted(m: dict, w: np.ndarray) -> float:
    """AP50 ala pycocotools (101 titik recall) dengan bobot per citra; w = jumlah kemunculan citra dalam resample."""
    npig = float((w * m["ngt"]).sum())
    if npig == 0:
        return np.nan
    wd = w[m["img"]] * ~m["ign"]
    tps = np.cumsum(wd * m["tp"]); fps = np.cumsum(wd * ~m["tp"])
    keep = wd > 0  # deteksi dari citra yang tidak terambil tidak membentuk titik PR
    tps, fps = tps[keep], fps[keep]
    if len(tps) == 0:
        return 0.0
    rc = tps / npig
    pr = np.maximum.accumulate((tps / (tps + fps + np.spacing(1)))[::-1])[::-1]
    idx = np.searchsorted(rc, REC_THRS, side="left")
    q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
    return float(q.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = json.loads((FINAL / "config.json").read_text())
    man = json.loads((FINAL / "test" / "manifest.json").read_text())
    hf = cfg["hybrid_from"]
    out = FINAL / "analisis"; out.mkdir(exist_ok=True)

    ev, n_img = {}, {}
    for split in ("val", "test"):
        coco_gt = gt_coco(split)
        for key in ("yolo", "gdino"):
            f = pred_path(split, key, cfg)
            if not f.exists():
                sys.exit(f"File prediksi tidak ada: {f}")
            if split == "test" and sha256(f) != man["file_prediksi"][key]["sha256"]:
                sys.exit(f"sha256 {f} tidak sama dengan manifest test")
            print(f"[{split}] {key}: {f.relative_to(C.ROOT)}")
            ev[split, key], n_img[split] = evaluate(coco_gt, pd.read_csv(f, dtype={"image_id": str}))

    def model_ev(split, key, cls):
        return ev[split, hf[cls] if key == "gabungan" else key]

    # AP50 per ukuran (val dan test) + jumlah GT per ukuran
    rows = []
    for split in ("val", "test"):
        ones = np.ones(n_img[split])
        for key in NAMES:
            for lbl in AREAS:
                apc = {c: ap_weighted(model_ev(split, key, c)[c, lbl], ones) for c in C.CLASSES}
                ngt = {f"n_{c}": int(model_ev(split, key, c)[c, lbl]["ngt"].sum()) for c in C.CLASSES}
                rows.append({"split": split, "model": NAMES[key], "ukuran": lbl, **apc,
                             "mAP50": float(np.nanmean(list(apc.values()))), **ngt})
    size = pd.DataFrame(rows)
    size.to_csv(out / "ap50_ukuran.csv", index=False)

    # cek: AP "semua" harus sama dengan reports/final/test/ap50.csv
    ref = pd.read_csv(FINAL / "test" / "ap50.csv").set_index("model")
    chk = size[(size.split == "test") & (size.ukuran == "semua")].set_index("model")
    dev = float((chk[C.CLASSES + ["mAP50"]] - ref.loc[chk.index, C.CLASSES + ["mAP50"]]).abs().max().max())
    print(f"selisih maks dengan ap50.csv test: {dev:.2e}")
    if dev > 1e-6:
        sys.exit("AP hasil analisis tidak sama dengan eval_final; periksa file prediksi")

    # bootstrap per citra (test), resample berpasangan untuk semua model
    rng = np.random.default_rng(a.seed)
    boot = {(k, c, l): np.empty(a.n_boot) for k in NAMES for c in C.CLASSES + ["mAP50"] for l in AREAS}
    for b in range(a.n_boot):
        w = np.bincount(rng.integers(0, n_img["test"], n_img["test"]), minlength=n_img["test"]).astype(float)
        for lbl in AREAS:
            per = {k: {c: ap_weighted(model_ev("test", k, c)[c, lbl], w) for c in C.CLASSES} for k in ("yolo", "gdino")}
            per["gabungan"] = {c: per[hf[c]][c] for c in C.CLASSES}
            for k in NAMES:
                for c in C.CLASSES:
                    boot[k, c, lbl][b] = per[k][c]
                boot[k, "mAP50", lbl][b] = np.nanmean(list(per[k].values()))
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}")

    def lohi(x):
        return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)

    ci = []
    for k in NAMES:
        for c in C.CLASSES + ["mAP50"]:
            for lbl in AREAS:
                est = size[(size.split == "test") & (size.model == NAMES[k]) & (size.ukuran == lbl)][c].item()
                lo, hi = lohi(boot[k, c, lbl])
                ci.append({"model": NAMES[k], "kelas": c, "ukuran": lbl, "AP50": est, "ci_lo": lo, "ci_hi": hi})
    ci = pd.DataFrame(ci)
    ci.to_csv(out / "bootstrap_ci.csv", index=False)

    pairs = [("gabungan", "yolo"), ("gabungan", "gdino"), ("gdino", "yolo")]
    diff = []
    for x, y in pairs:
        for c in C.CLASSES + ["mAP50"]:
            d = boot[x, c, "semua"] - boot[y, c, "semua"]
            if np.allclose(d, 0):
                continue  # kelas yang diambil dari model yang sama
            est = (ci.query("model == @NAMES[@x] and kelas == @c and ukuran == 'semua'").AP50.item()
                   - ci.query("model == @NAMES[@y] and kelas == @c and ukuran == 'semua'").AP50.item())
            lo, hi = lohi(d)
            diff.append({"perbandingan": f"{NAMES[x]} - {NAMES[y]}", "kelas": c, "selisih": est,
                         "ci_lo": lo, "ci_hi": hi, "p_selisih_le0": float(np.mean(d <= 0))})
    diff = pd.DataFrame(diff)
    diff.to_csv(out / "bootstrap_selisih.csv", index=False)

    # ringkasan
    f3 = lambda v: f"{v:.3f}"
    lines = [f"# Analisis tambahan split test",
             "",
             f"Konfigurasi beku tidak diubah. Bootstrap: {a.n_boot} resample citra test (n={n_img['test']}), "
             f"seed {a.seed}, interval persentil 95%. Resample berpasangan untuk semua model.",
             "", "## AP50 test dengan interval 95%", "",
             "| model | " + " | ".join(C.CLASSES + ["mAP50"]) + " |", "|---" * 6 + "|"]
    for k in NAMES:
        s = ci[(ci.model == NAMES[k]) & (ci.ukuran == "semua")].set_index("kelas")
        lines.append(f"| {NAMES[k]} | " + " | ".join(
            f"{f3(s.AP50[c])} [{f3(s.ci_lo[c])}, {f3(s.ci_hi[c])}]" for c in C.CLASSES + ["mAP50"]) + " |")
    lines += ["", "## Selisih AP50 (bootstrap berpasangan)", "",
              "| perbandingan | kelas | selisih | 95% CI | P(selisih≤0) |", "|---|---|---|---|---|"]
    for r in diff.itertuples():
        lines.append(f"| {r.perbandingan} | {r.kelas} | {r.selisih:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                     f"{r.p_selisih_le0:.3f} |")
    lines += ["", "## AP50 per ukuran lesi (sisi kotak GT)", "",
              "Rentang ukuran mengikuti COCO: GT di luar rentang diabaikan, deteksi tak cocok di luar rentang diabaikan.", ""]
    for split in ("val", "test"):
        lines += [f"### {split}", "", "| model | ukuran | " + " | ".join(C.CLASSES) + " | mAP50 |", "|---" * 7 + "|"]
        for r in size[size.split == split].itertuples():
            lines.append(f"| {r.model} | {r.ukuran} | " + " | ".join(
                "–" if np.isnan(getattr(r, c)) else f3(getattr(r, c)) for c in C.CLASSES) + f" | {f3(r.mAP50)} |")
        lines.append("")
    lines += ["### Jumlah lesi GT per ukuran", "", "| split | ukuran | " + " | ".join(C.CLASSES) + " |", "|---" * 6 + "|"]
    g = size[size.model == NAMES["yolo"]]
    for r in g.itertuples():
        lines.append(f"| {r.split} | {r.ukuran} | " + " | ".join(str(getattr(r, f"n_{c}")) for c in C.CLASSES) + " |")
    (out / "ringkasan.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
