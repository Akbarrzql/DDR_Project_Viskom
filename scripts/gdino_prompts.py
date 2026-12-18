"""8.5e: evaluasi AP50 val dengan beberapa gaya prompt + uji apakah visual grounding benar-benar bekerja.

Jalankan: python -m scripts.gdino_prompts --eval-n 600 --ckpt models/gdino-ft/final_ep12.pt
          python -m scripts.gdino_prompts --eval-n 600 --grounding --out grounding_ep12     # uji grounding lengkap
Keluaran: tabel di terminal + reports/gdino/<out>.csv (default prompt_eval_ep<epoch>.csv)
          dengan --grounding juga reports/gdino/<out>_satu_frasa.csv (matriks frasa x kelas GT)

Pertanyaan yang diuji: apakah model membaca TEKS prompt, atau hanya menghafal POSISI frasa
(frasa ke-1 = MA, ke-2 = HE, dst., karena fine-tune selalu memakai prompt yang sama)?
  1. Gaya prompt (nama_lesi, awam_*, sinonim_medis): urutan frasa tetap MA, HE, EX, SE.
  2. Urutan diacak (acak_1, acak_2, tidak ada kelas di posisi aslinya). AP dihitung dua cara:
       ikut_teks   = kotak diberi kelas sesuai ARTI frasa (benar bila model membaca teks)
       ikut_posisi = kotak diberi kelas sesuai POSISI frasa (benar bila model hanya menghafal posisi)
     Grounding nyata  -> ikut_teks tinggi (dekat nama_lesi), ikut_posisi rendah.
     Hafal posisi     -> kebalikannya.
  3. Kontrol (ngawur, sama): frasa tanpa arti medis / empat frasa identik. AP harus jatuh bila teks dipakai.
  4. Satu frasa per prompt (seperti pengguna bertanya satu jenis lesi): kotak dari prompt "hemorrhage ."
     dinilai terhadap GT tiap kelas. Diagonal harus dominan. Bila model hafal posisi, semua prompt satu frasa
     akan mirip MA (posisi pertama).
"""
from __future__ import annotations
import argparse, contextlib, io, random, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "yolo" / "t400"
OUT = ROOT / "reports" / "gdino"
CLASSES = ["MA", "HE", "EX", "SE"]
dev = "cuda" if torch.cuda.is_available() else "cpu"     # MPS sengaja tidak dipakai (hasil tidak konsisten)

NAMA = {"MA": "microaneurysm", "HE": "hemorrhage", "EX": "hard exudate", "SE": "soft exudate"}


def ordered(names: dict[str, str], order: list[str]) -> tuple[str, list[str]]:
    """Susun prompt dari frasa per kelas dengan urutan tertentu -> (prompt, kelas tiap posisi frasa)."""
    return " . ".join(names[c] for c in order) + " .", order


# nama -> (prompt, kelas per posisi frasa). Urutan standar = CLASSES.
SETS = {
    "nama_lesi": ordered(NAMA, CLASSES),
    "awam_en": ("small red dot . red blot . yellow patch . white fluffy patch .", CLASSES),
    "awam_en2": ("red dot . bleeding . yellow spot . cotton wool spot .", CLASSES),
    "awam_id": ("titik merah kecil . pendarahan . bercak kuning . bercak putih .", CLASSES),
}
GROUNDING_SETS = {
    "sinonim_medis": ("microaneurysms . retinal haemorrhage . exudates . cotton wool spots .", CLASSES),
    "acak_1": ordered(NAMA, ["HE", "SE", "MA", "EX"]),
    "acak_2": ordered(NAMA, ["SE", "EX", "HE", "MA"]),
    "kontrol_ngawur": ("cat . car . tree . house .", CLASSES),
    "kontrol_sama": ("object . object . object . object .", CLASSES),
}

ap = argparse.ArgumentParser()
ap.add_argument("--eval-n", type=int, default=600, help="jumlah tile val; 0 = semua")
ap.add_argument("--ckpt", default="models/gdino-ft/final_ep12.pt")
ap.add_argument("--prompt", default=None, help='prompt tambahan: "a . b . c . d ." (4 frasa: MA, HE, EX, SE)')
ap.add_argument("--grounding", action="store_true",
                help="tambah uji sinonim, urutan acak, kontrol, dan satu frasa per prompt")
ap.add_argument("--only", default=None, help="hanya set ini, dipisah koma (mis. nama_lesi,acak_1)")
ap.add_argument("--batch", type=int, default=8, help="tile per forward")
ap.add_argument("--out", default=None, help="nama file hasil tanpa .csv (default prompt_eval_ep<epoch>)")
a = ap.parse_args()
if a.prompt:
    SETS["custom"] = (a.prompt, CLASSES)
if a.grounding:
    SETS.update(GROUNDING_SETS)
SINGLE = {f"satu_{c}": (f"{NAMA[c]} .", [c]) for c in CLASSES} if a.grounding else {}
if a.only:
    keep = set(a.only.split(","))
    SETS = {k: v for k, v in SETS.items() if k in keep}
    SINGLE = {k: v for k, v in SINGLE.items() if k in keep}

proc = AutoProcessor.from_pretrained(ROOT / "models" / "gdino-tiny")
model = AutoModelForZeroShotObjectDetection.from_pretrained(ROOT / "models" / "gdino-tiny").to(dev)
ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
cur = dict(model.named_parameters())
with torch.no_grad():
    for n, v in ck["model"].items():
        cur[n].copy_(v)
model.eval()
print("checkpoint epoch:", ck.get("epoch"), "| device:", dev)

tok = proc.tokenizer
DOT = tok.convert_tokens_to_ids(".")
SKIP = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}


def phrase_map(ids, L, n):
    """Matriks (n, L): rata-rata token tiap frasa (dipisah titik) -> skor per posisi frasa."""
    m = torch.zeros(n, L, device=dev)
    k = 0
    for i, t in enumerate(ids.tolist()):
        if t == DOT:
            k += 1
        elif t not in SKIP and k < n:
            m[k, i] = 1
    return m / m.sum(1, keepdim=True).clamp(min=1)

# ---------------------------------------------------------------- data val + GT (sekali)
imgs = {p.stem: p for p in (D / "images" / "val").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
stems = sorted(imgs)
if a.eval_n and a.eval_n < len(stems):
    stems = random.Random(0).sample(stems, a.eval_n)          # subset sama dengan evaluasi sebelumnya

gt = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
aid = 0
for iid, s in enumerate(stems):
    W, H = Image.open(imgs[s]).size
    gt["images"].append({"id": iid, "width": W, "height": H, "file_name": imgs[s].name})
    p = D / "labels" / "val" / f"{s}.txt"
    if p.exists() and p.stat().st_size > 0:
        r = np.loadtxt(p, ndmin=2)
        r = r[(r[:, 3] > 0) & (r[:, 4] > 0)] if r.size else np.zeros((0, 5))
        for c, cx, cy, w, h in r:
            aid += 1
            gt["annotations"].append({"id": aid, "image_id": iid, "category_id": int(c) + 1, "iscrowd": 0,
                                      "area": float(w * W * h * H),
                                      "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H]})


def ap50(dets):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not dets:
        return {c: 0.0 for c in CLASSES}
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(); cg.dataset = gt; cg.createIndex()
        ev = COCOeval(cg, cg.loadRes(dets), "bbox")
        ev.params.maxDets = [10, 100, 300]
        ev.evaluate(); ev.accumulate()
    prec = ev.eval["precision"][0, :, :, 0, -1]
    out = {}
    for k, c in enumerate(CLASSES):
        p = prec[:, k]
        out[c] = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
    return out


@torch.no_grad()
def predict(prompt, n_phrase):
    """Deteksi mentah: list (image_id, posisi frasa, skor, bbox xywh). Kelas ditentukan belakangan."""
    raw, pm = [], None
    for b in range(0, len(stems), a.batch):
        chunk = list(enumerate(stems))[b:b + a.batch]
        ims = [Image.open(imgs[s]).convert("RGB") for _, s in chunk]
        groups = {}                                                # tile tepi bisa berukuran beda
        for j, im in enumerate(ims):
            groups.setdefault(im.size, []).append(j)
        for js in groups.values():
            inp = proc(images=[ims[j] for j in js], text=[prompt] * len(js), return_tensors="pt").to(dev)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                o = model(**inp)
            if pm is None:
                pm = phrase_map(inp["input_ids"][0], o.logits.shape[-1], n_phrase)
                print("  token per frasa:", (pm > 0).sum(1).tolist(), flush=True)
            sc = o.logits.float().sigmoid() @ pm.T                 # (n, 900, n_phrase)
            for r, j in enumerate(js):
                iid = chunk[j][0]
                W, H = ims[j].size
                bx = o.pred_boxes.float()[r]
                val, idx = sc[r].flatten().topk(min(300, sc[r].numel()))
                for v, t in zip(val.tolist(), idx.tolist()):
                    if v < 0.01:
                        break
                    q, k = divmod(t, n_phrase)
                    cx, cy, w, h = bx[q].tolist()
                    raw.append((iid, k, v, [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H]))
    return raw


def label(raw, cls_of_slot):
    """Beri kelas tiap kotak: cls_of_slot[posisi frasa] -> format deteksi COCO."""
    return [{"image_id": i, "category_id": CLASSES.index(cls_of_slot[k]) + 1, "score": v, "bbox": bb}
            for i, k, v, bb in raw]


def with_map(r):
    return {**{c: round(r[c], 3) for c in CLASSES}, "mAP50": round(float(np.nanmean([r[c] for c in CLASSES])), 3)}


rows = []
for name, (prompt, order) in SETS.items():
    print(f"[{name}] {prompt}", flush=True)
    raw = predict(prompt, len(order))
    rows.append({"prompt": name, "teks": prompt, "kelas_dari": "teks", **with_map(ap50(label(raw, order)))})
    print("  ", rows[-1], flush=True)
    if order != CLASSES:                                           # urutan acak: bandingkan dengan hipotesis posisi
        rows.append({"prompt": name, "teks": prompt, "kelas_dari": "posisi", **with_map(ap50(label(raw, CLASSES)))})
        print("  ", rows[-1], flush=True)

ep = ck.get("epoch")
out = a.out or f"prompt_eval_ep{ep}"
OUT.mkdir(parents=True, exist_ok=True)
if rows:
    df = pd.DataFrame(rows).set_index("prompt")
    if "nama_lesi" in df.index:
        df["selisih_mAP50"] = (df.mAP50 - df.loc["nama_lesi", "mAP50"]).round(3)
    print(f"\n=== AP50 val menurut prompt (model epoch {ep}, {len(stems)} tile) ===\n",
          df.drop(columns="teks").to_string())
    df.to_csv(OUT / f"{out}.csv")
    print("\nDisimpan:", OUT / f"{out}.csv")

# ---------------------------------------------------------------- satu frasa per prompt: matriks frasa x GT
if SINGLE:
    mat = {}
    for name, (prompt, (c_asked,)) in SINGLE.items():
        print(f"[{name}] {prompt}", flush=True)
        raw = predict(prompt, 1)
        # kotak yang sama dinilai terhadap GT tiap kelas: AP baris c_asked kolom g = seberapa cocok dengan lesi g
        mat[c_asked] = {g: round(ap50(label(raw, [g]))[g], 3) for g in CLASSES}
        print("  ", mat[c_asked], flush=True)
    m = pd.DataFrame(mat).T.rename_axis("frasa_diminta")
    m.columns.name = "AP50 terhadap GT"
    diag = float(np.nanmean([m.loc[c, c] for c in m.index]))
    off = float(np.nanmean([m.loc[r, g] for r in m.index for g in CLASSES if g != r]))
    print(f"\n=== Satu frasa per prompt (baris = frasa diminta, kolom = kelas GT) ===\n{m.to_string()}"
          f"\nrata-rata diagonal {diag:.3f} | luar diagonal {off:.3f}"
          f"\n(grounding nyata: diagonal jauh lebih tinggi; hafal posisi: semua baris mirip baris MA)")
    m.to_csv(OUT / f"{out}_satu_frasa.csv")
    print("Disimpan:", OUT / f"{out}_satu_frasa.csv")
