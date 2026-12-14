"""8.5e: evaluasi AP50 val dengan beberapa gaya prompt (nama lesi vs istilah awam).
Jalankan: python -m scripts.gdino_prompts --eval-n 600 --ckpt models/gdino-ft/final_ep12.pt
Keluaran: tabel di terminal + reports/gdino/prompt_eval_ep<epoch>.csv
Urutan frasa HARUS tetap MA, HE, EX, SE.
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
dev = "cuda"

SETS = {
    "nama_lesi": "microaneurysm . hemorrhage . hard exudate . soft exudate .",
    "awam_en": "small red dot . red blot . yellow patch . white fluffy patch .",
    "awam_en2": "red dot . bleeding . yellow spot . cotton wool spot .",
    "awam_id": "titik merah kecil . pendarahan . bercak kuning . bercak putih .",
}

ap = argparse.ArgumentParser()
ap.add_argument("--eval-n", type=int, default=600, help="jumlah tile val; 0 = semua")
ap.add_argument("--ckpt", default="models/gdino-ft/final_ep12.pt")
ap.add_argument("--prompt", default=None, help='prompt tambahan: "a . b . c . d ." (4 frasa: MA, HE, EX, SE)')
a = ap.parse_args()
if a.prompt:
    SETS["custom"] = a.prompt

proc = AutoProcessor.from_pretrained(ROOT / "models" / "gdino-tiny")
model = AutoModelForZeroShotObjectDetection.from_pretrained(ROOT / "models" / "gdino-tiny").to(dev)
ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
cur = dict(model.named_parameters())
with torch.no_grad():
    for n, v in ck["model"].items():
        cur[n].copy_(v)
model.eval()
print("checkpoint epoch:", ck.get("epoch"))

tok = proc.tokenizer
DOT = tok.convert_tokens_to_ids(".")
SKIP = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}

def phrase_map(ids, L):
    m = torch.zeros(len(CLASSES), L, device=dev)
    k = 0
    for i, t in enumerate(ids.tolist()):
        if t == DOT:
            k += 1
        elif t not in SKIP and k < len(CLASSES):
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
def evaluate(prompt):
    dets, pm = [], None
    for iid, s in enumerate(stems):
        img = Image.open(imgs[s]).convert("RGB")
        W, H = img.size
        inp = proc(images=img, text=prompt, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(**inp)
        if pm is None:
            pm = phrase_map(inp["input_ids"][0], o.logits.shape[-1])
            print("  token per frasa (MA,HE,EX,SE):", (pm > 0).sum(1).tolist())
        sc = (o.logits.float().sigmoid()[0] @ pm.T).flatten()
        bx = o.pred_boxes.float()[0]
        val, idx = sc.topk(min(300, sc.numel()))
        for v, t in zip(val.tolist(), idx.tolist()):
            if v < 0.01:
                break
            q, k = divmod(t, len(CLASSES))
            cx, cy, w, h = bx[q].tolist()
            dets.append({"image_id": iid, "category_id": k + 1, "score": v,
                         "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H]})
    return ap50(dets)

rows = []
for name, prompt in SETS.items():
    print(f"[{name}] {prompt}", flush=True)
    r = evaluate(prompt)
    r["mAP50"] = float(np.nanmean([r[c] for c in CLASSES]))
    rows.append({"prompt": name, **{c: round(r[c], 3) for c in CLASSES}, "mAP50": round(r["mAP50"], 3)})
    print("  ", rows[-1], flush=True)

df = pd.DataFrame(rows).set_index("prompt")
df["selisih_mAP50"] = (df.mAP50 - df.loc["nama_lesi", "mAP50"]).round(3)
ep = ck.get("epoch")
print(f"\n=== AP50 val menurut gaya prompt (model epoch {ep}) ===\n", df.to_string())
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / f"prompt_eval_ep{ep}.csv")
print("\nDisimpan:", OUT / f"prompt_eval_ep{ep}.csv")