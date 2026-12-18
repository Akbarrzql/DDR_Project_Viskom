"""Evaluasi akhir (tahap 8.6): YOLO, Grounding DINO, dan mode gabungan dengan konfigurasi BEKU.

File: scripts/eval_final.py
Konfigurasi: reports/final/config.json (model, file prediksi, threshold per kelas, pembagian mode gabungan).
Semua nilai dipilih di val. Skrip ini TIDAK memilih apa pun; ia hanya menghitung metrik dengan nilai beku.

Yang dihitung per model (yolo, gdino, gabungan):
  1. AP50 per kelas + mAP50 (citra utuh, pycocotools; sama dengan src/evaluation.ap50_per_class)
  2. Precision / recall / F1 per kelas pada threshold BEKU (IoU 0,5; GT mask; pencocokan serakah menurut skor)
  3. Query atribut geometri (scripts/eval_queries.evaluate): Acc@IoU0,5 atribut satu-kotak, F1 atribut himpunan

Cara pakai:
  python -m scripts.eval_final                        # val: uji kewarasan. Angka harus sama dengan hasil val
                                                      # yang sudah dilaporkan (mis. mAP50 YOLO 0,362).
  python -m scripts.eval_final --split test --final   # evaluasi akhir, SEKALI saja

Masukan (dari predict_yolo_val.py / predict_gdino_val.py, lihat notebooks/colab_eval_test_final.ipynb):
  reports/yolo/preds/<split>_yolo_t400_e30_sz800.csv, reports/gdino/preds/<split>_gdino_ep12_t400.csv
Keluaran: reports/final/<split>/
  ap50.csv, prf_threshold_beku.csv, query_per_atribut.csv, query_ringkas.csv, ringkasan.md,
  manifest.json (commit git, waktu, sha256 file prediksi, konfigurasi)
Untuk test, folder keluaran yang sudah berisi hasil tidak akan ditimpa (kecuali --overwrite, dengan alasan tertulis).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import evaluation as E  # noqa: E402
from scripts.eval_queries import evaluate as eval_queries  # noqa: E402
from scripts.make_queries import OUT_DIR as QUERY_DIR  # noqa: E402

CONFIG = C.REPORTS_DIR / "final" / "config.json"
NAMES = {"yolo": "YOLOv8 (sz800)", "gdino": "Grounding DINO ep12", "gabungan": "Gabungan"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=C.ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "ada_perubahan_belum_commit": bool(run("status", "--porcelain"))}


def check_app(cfg: dict) -> list[str]:
    """Konfigurasi beku harus sama dengan yang dipakai aplikasi web. Kembalikan daftar perbedaan."""
    try:
        import app.app as A
    except Exception as e:                                  # mis. library aplikasi tidak terpasang di Colab
        return [f"(app/app.py tidak bisa diimpor untuk diperiksa: {type(e).__name__})"]
    diff = []
    for key, app_thr in (("yolo", A.THRESH), ("gdino", A.GDINO_THRESH)):
        if {c: float(v) for c, v in app_thr.items()} != cfg["models"][key]["thr"]:
            diff.append(f"threshold {key}: app {app_thr} vs config {cfg['models'][key]['thr']}")
    if dict(A.HYBRID_FROM) != cfg["hybrid_from"]:
        diff.append(f"hybrid_from: app {A.HYBRID_FROM} vs config {cfg['hybrid_from']}")
    if "sz800" in cfg["models"]["yolo"]["preds"] and (A.IMGSZ != 800 or "sz800" not in str(A.WEIGHTS)):
        diff.append(f"YOLO aplikasi: IMGSZ {A.IMGSZ}, WEIGHTS {A.WEIGHTS}")
    return diff


def md_table(df: pd.DataFrame) -> str:
    """Tabel markdown sederhana (tanpa library tambahan); angka dibulatkan 3 desimal."""
    d = df.reset_index()
    cell = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def prf(gt: pd.DataFrame, preds: pd.DataFrame, thr: dict[str, float]) -> pd.DataFrame:
    """Precision/recall/F1 per kelas pada threshold per kelas (prediksi di bawah threshold dibuang dulu)."""
    keep = preds.score.to_numpy() >= preds.cls.map(thr).to_numpy()
    cnt = E.counts_at(gt, preds[keep], 0.0)
    n_img = gt.image_id.nunique()
    rows = []
    for c in C.CLASSES:
        k = cnt.loc[c]
        tp, fp, n = int(k.TP), int(k.FP), int(k.n_GT)
        p, r = tp / max(tp + fp, 1), tp / max(n, 1)
        rows.append(dict(kelas=c, thr=thr[c], precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0,
                         TP=tp, FP=fp, FN=n - tp, n_GT=n, FP_per_citra=fp / n_img))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="wajib untuk split test (evaluasi akhir, sekali saja)")
    ap.add_argument("--overwrite", default=None, metavar="ALASAN",
                    help="timpa hasil test yang sudah ada; alasan dicatat di manifest.json")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        sys.exit("Split test dikunci. Jalankan dengan --final hanya setelah konfigurasi dibekukan (reports/final/config.json).")

    cfg = json.loads(CONFIG.read_text())
    out = C.REPORTS_DIR / "final" / a.split
    if a.split == "test" and (out / "manifest.json").exists() and not a.overwrite:
        sys.exit(f"Hasil test sudah ada di {out}. Evaluasi test hanya sekali. "
                 "Bila memang harus diulang (mis. file prediksi rusak), pakai --overwrite \"<alasan>\".")

    diff = check_app(cfg)
    if diff:
        print("PERINGATAN: konfigurasi beku berbeda dengan app/app.py:\n  " + "\n  ".join(diff))

    # ---------------------------------------------------------------- prediksi + threshold per model
    preds, thr, files = {}, {}, {}
    for key, m in cfg["models"].items():
        f = C.ROOT / m["preds"].format(split=a.split)
        if not f.exists():
            sys.exit(f"File prediksi tidak ada: {f}\nJalankan prediksi {a.split} dulu (lihat docstring).")
        preds[key] = pd.read_csv(f, dtype={"image_id": str})
        thr[key] = {c: float(v) for c, v in m["thr"].items()}
        files[key] = {"path": str(f.relative_to(C.ROOT)), "sha256": _sha256(f), "n_kotak": len(preds[key])}
    hf = cfg["hybrid_from"]
    preds["gabungan"] = pd.concat([preds[src][preds[src].cls == c] for c, src in hf.items()], ignore_index=True)
    thr["gabungan"] = {c: thr[src][c] for c, src in hf.items()}

    gt = E.load_gt(a.split).astype({"image_id": str})
    queries = pd.read_csv(QUERY_DIR / f"queries_{a.split}.csv", dtype={"image_id": str})
    n_img, n_ids = gt.image_id.nunique(), len(set(preds["yolo"].image_id) | set(preds["gdino"].image_id))
    print(f"== {a.split}: {n_img} citra dengan lesi, {len(gt)} lesi GT, {len(queries)} kalimat query | "
          f"citra di file prediksi: {n_ids}")

    # ---------------------------------------------------------------- 1) AP50, 2) PRF threshold beku, 3) query
    ap_rows, prf_tabs, q_att, q_sum = [], [], [], []
    for key in ("yolo", "gdino", "gabungan"):
        apc = E.ap50_per_class(a.split, preds[key])
        ap_rows.append({"model": NAMES[key], **apc, "mAP50": float(np.nanmean(list(apc.values())))})

        t = prf(gt, preds[key], thr[key]).assign(model=NAMES[key])
        prf_tabs.append(t)

        res = eval_queries(queries, preds[key], thr[key])
        one, many = res[res.kind == "single"], res[res.kind != "single"]
        p = many.tp.sum() / max(many.n_pred.sum(), 1); r = many.tp.sum() / max(many.n_gt.sum(), 1)
        q_sum.append({"model": NAMES[key],
                      "Acc@IoU0.5 satu-kotak (baku)": one[one["style"] == "baku"].correct.mean(),
                      "Acc@IoU0.5 satu-kotak (awam)": one[one["style"] == "awam"].correct.mean(),
                      "F1 himpunan (semua)": 2 * p * r / max(p + r, 1e-9),
                      "n kalimat": len(res)})
        att = {}
        for (attr, kind), d in res.groupby(["attribute", "kind"]):   # satu-kotak: Acc; himpunan: F1 = 2TP/(nPred+nGT)
            att[(attr, kind)] = d.correct.mean() if kind == "single" else 2 * d.tp.sum() / max(d.n_pred.sum() + d.n_gt.sum(), 1)
        q_att.append(pd.Series(att, name=NAMES[key]).rename_axis(["attribute", "kind"]))

    ap_df = pd.DataFrame(ap_rows).set_index("model")
    prf_df = pd.concat(prf_tabs).set_index(["model", "kelas"])
    macro = prf_df.groupby(level="model", sort=False)[["precision", "recall", "f1"]].mean()
    q_sum_df = pd.DataFrame(q_sum).set_index("model")
    q_att_df = pd.concat(q_att, axis=1).reset_index().rename(columns={"attribute": "atribut", "kind": "jenis"})
    q_att_df["metrik"] = np.where(q_att_df.jenis == "single", "Acc@IoU0.5", "F1(P,R)")

    # ---------------------------------------------------------------- simpan
    out.mkdir(parents=True, exist_ok=True)
    ap_df.to_csv(out / "ap50.csv")
    prf_df.to_csv(out / "prf_threshold_beku.csv")
    q_att_df.to_csv(out / "query_per_atribut.csv", index=False)
    q_sum_df.to_csv(out / "query_ringkas.csv")
    fmt = md_table
    md = [f"# Evaluasi akhir: split {a.split}", "",
          f"Konfigurasi beku: `reports/final/config.json`. Dibuat {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.", "",
          "## AP50 per kelas (citra utuh)", fmt(ap_df), "",
          "## Precision / recall / F1 pada threshold beku (IoU 0,5)", fmt(prf_df.drop(columns=["FN"])), "",
          "### Macro (rata-rata 4 kelas)", fmt(macro), "",
          "## Query atribut geometri", fmt(q_sum_df), "", fmt(q_att_df.set_index(["atribut", "metrik"]).drop(columns="jenis")), ""]
    (out / "ringkasan.md").write_text("\n".join(md), encoding="utf-8")
    manifest = {"split": a.split, "waktu_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git": _git(), "file_prediksi": files, "config": cfg, "beda_dengan_app": diff,
                "overwrite_alasan": a.overwrite}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n== AP50\n", ap_df.round(3).to_string())
    print("\n== Precision / recall / F1 pada threshold beku\n", prf_df.round(3).to_string())
    print("\n== Macro\n", macro.round(3).to_string())
    print("\n== Query\n", q_sum_df.round(3).to_string())
    print(f"\nTersimpan di {out}")


if __name__ == "__main__":
    main()
