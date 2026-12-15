"""Analisis kualitatif dan kegagalan Grounding DINO (val, tile 400).
Jalankan: python -m scripts.gdino_qualitative --n 300 --ckpt models/gdino-ft/final_ep12.pt --out reports/gdino_ep12
Keluaran (folder --out, bawaan reports/gdino): qualitative/*.jpg, failure_summary.csv, failure_by_size.csv,
                           failure_confusion.csv, thresholds.json
"""
from __future__ import annotations
import argparse, json, random, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw
from torchvision.ops import batched_nms
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "yolo" / "t400"
CLASSES = ["MA", "HE", "EX", "SE"]
COLOR = {0: (230, 25, 75), 1: (245, 130, 48), 2: (255, 225, 25), 3: (70, 240, 240)}
PROMPT = "microaneurysm . hemorrhage . hard exudate . soft exudate ."
dev = "cuda"

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300, help="jumlah tile val yang dianalisis")
ap.add_argument("--ckpt", default="models/gdino-ft/final_ep12.pt")
ap.add_argument("--nms", type=float, default=0.5, help="IoU NMS per kelas; 0 = tanpa NMS")
ap.add_argument("--gallery", type=int, default=6, help="jumlah gambar per kategori galeri")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="reports/gdino", help="folder keluaran (relatif ke root project)")
a = ap.parse_args()
OUT = ROOT / a.out
(OUT / "qualitative").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- model
proc = AutoProcessor.from_pretrained(ROOT / "models" / "gdino-tiny")
model = AutoModelForZeroShotObjectDetection.from_pretrained(ROOT / "models" / "gdino-tiny").to(dev)
ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
cur = dict(model.named_parameters())
with torch.no_grad():
    for n, v in ck["model"].items():
        cur[n].copy_(v)
print("checkpoint epoch:", ck.get("epoch"))
model.eval()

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

@torch.no_grad()
def predict(img):
    """Kembalikan array (m, 6): kelas, skor, x1, y1, x2, y2 (piksel tile)."""
    inp = proc(images=img, text=PROMPT, return_tensors="pt").to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = model(**inp)
    pm = phrase_map(inp["input_ids"][0], o.logits.shape[-1])
    sc = (o.logits.float().sigmoid()[0] @ pm.T).flatten()          # (900*4,)
    bx = o.pred_boxes.float()[0]
    val, idx = sc.topk(300)
    keep = val >= 0.02
    val, idx = val[keep], idx[keep]
    if len(val) == 0:
        return np.zeros((0, 6))
    q, k = idx // len(CLASSES), idx % len(CLASSES)
    W, H = img.size
    cx, cy, w, h = bx[q].unbind(-1)
    xyxy = torch.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], -1)
    if a.nms > 0:
        kp = batched_nms(xyxy, val, k, a.nms)
        xyxy, val, k = xyxy[kp], val[kp], k[kp]
    return torch.cat([k[:, None].float(), val[:, None], xyxy], 1).cpu().numpy()


# ---------------------------------------------------------------- data
def read_gt(stem, W, H):
    p = D / "labels" / "val" / f"{stem}.txt"
    if not p.exists() or p.stat().st_size == 0:
        return np.zeros((0, 5))
    r = np.loadtxt(p, ndmin=2)
    if r.size == 0:
        return np.zeros((0, 5))
    r = r[(r[:, 3] > 0) & (r[:, 4] > 0)]
    c, cx, cy, w, h = r.T
    return np.stack([c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], 1)

def iou(A, B):
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)

imgs = {p.stem: p for p in (D / "images" / "val").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
stems = random.Random(a.seed).sample(sorted(imgs), min(a.n, len(imgs)))
data = []                                                     # (stem, gt, pred)
for i, s in enumerate(stems):
    img = Image.open(imgs[s]).convert("RGB")
    data.append((s, read_gt(s, *img.size), predict(img)))
    if (i + 1) % 50 == 0:
        print(f"inferensi {i+1}/{len(stems)}", flush=True)


# ---------------------------------------------------------------- threshold per kelas (maks. F1)
GRID = [0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]

def f1_at(c, t):
    tp = fp = fn = 0
    for _, gt, pr in data:
        g = gt[gt[:, 0] == c]
        p = pr[(pr[:, 0] == c) & (pr[:, 1] >= t)]
        p = p[np.argsort(-p[:, 1])]
        used = np.zeros(len(g), bool); m = 0
        if len(g) and len(p):
            M = iou(p[:, 2:6], g[:, 1:5])
            for i in range(len(p)):
                cand = np.where(used, -1, M[i]); j = int(cand.argmax())
                if cand[j] >= 0.5:
                    used[j] = True; m += 1
        tp += m; fp += len(p) - m; fn += len(g) - m
    return 2 * tp / max(2 * tp + fp + fn, 1)

thr = {}
for c in range(4):
    best = max(GRID, key=lambda t: f1_at(c, t))
    thr[c] = best
    print(f"{CLASSES[c]}: threshold {best} (F1 {f1_at(c, best):.3f})")
(OUT / "thresholds.json").write_text(json.dumps({CLASSES[c]: t for c, t in thr.items()}, indent=1))


# ---------------------------------------------------------------- klasifikasi kesalahan
def analyse(gt, pr):
    """sgt: 1 = ditemukan, 0 = terlewat (tak ada prediksi), 2 = terlewat (salah kelas).
       spr: 1 = benar, 0 = FP latar, 2 = FP salah kelas."""
    pr = pr[[r[1] >= thr[int(r[0])] for r in pr]] if len(pr) else pr
    n, m = len(gt), len(pr)
    sgt, spr = np.zeros(n, int), np.zeros(m, int)
    conf = []
    if n and m:
        M = iou(pr[:, 2:6], gt[:, 1:5])
        used = np.zeros(n, bool)
        for i in np.argsort(-pr[:, 1]):
            cand = np.where((gt[:, 0] == pr[i, 0]) & ~used, M[i], -1)
            j = int(cand.argmax())
            if cand[j] >= 0.5:
                used[j] = True; spr[i] = 1; sgt[j] = 1
        for i in range(m):
            if spr[i] == 0:
                oth = gt[:, 0] != pr[i, 0]
                if oth.any() and (M[i][oth] >= 0.5).any():
                    spr[i] = 2
        for j in range(n):
            if sgt[j] == 0:
                oth = pr[:, 0] != gt[j, 0]
                if oth.any() and (M[oth, j] >= 0.5).any():
                    sgt[j] = 2
                    i = int(np.where(oth, M[:, j], -1).argmax())
                    conf.append((int(gt[j, 0]), int(pr[i, 0])))
    return pr, sgt, spr, conf

rows, size_rows, conf_all, tiles = [], [], [], []
tot = {c: dict(TP=0, FN_terlewat=0, FN_salah_kelas=0, FP_latar=0, FP_salah_kelas=0) for c in range(4)}
for s, gt, pr in data:
    prf, sgt, spr, conf = analyse(gt, pr)
    conf_all += conf
    for g, st in zip(gt, sgt):
        c = int(g[0]); side = float(np.sqrt((g[3] - g[1]) * (g[4] - g[2])))
        size_rows.append((c, side, int(st == 1)))
        tot[c]["TP" if st == 1 else ("FN_terlewat" if st == 0 else "FN_salah_kelas")] += 1
    for p, st in zip(prf, spr):
        if st == 0: tot[int(p[0])]["FP_latar"] += 1
        elif st == 2: tot[int(p[0])]["FP_salah_kelas"] += 1
    tiles.append(dict(stem=s, gt=gt, pr=prf, sgt=sgt, spr=spr, n_gt=len(gt),
                      fn=int((sgt != 1).sum()), fp=int((spr != 1).sum())))

summ = pd.DataFrame(tot).T
summ.index = CLASSES
summ["n_GT"] = summ.TP + summ.FN_terlewat + summ.FN_salah_kelas
summ["recall"] = (summ.TP / summ.n_GT.clip(lower=1)).round(3)
summ["precision"] = (summ.TP / (summ.TP + summ.FP_latar + summ.FP_salah_kelas).clip(lower=1)).round(3)
summ["threshold"] = [thr[c] for c in range(4)]
print("\n=== Ringkasan kesalahan per kelas ===\n", summ.to_string())
summ.to_csv(OUT / "failure_summary.csv")

sz = pd.DataFrame(size_rows, columns=["cls", "side", "found"])
sz["ukuran_px"] = pd.cut(sz.side, [0, 8, 16, 32, 1e9], labels=["<8", "8-16", "16-32", ">=32"], right=False)
sz["kelas"] = sz.cls.map(lambda c: CLASSES[c])
by = sz.groupby(["kelas", "ukuran_px"], observed=True).found.agg(["count", "mean"]).round(3)
by.columns = ["n_GT", "recall"]
print("\n=== Recall menurut ukuran lesi (sisi, px pada tile 400) ===\n", by.to_string())
by.to_csv(OUT / "failure_by_size.csv")

cf = pd.DataFrame(0, index=[f"GT {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
for g, p in conf_all:
    cf.iloc[g, p] += 1
print("\n=== Salah kelas (lesi GT -> kelas prediksi yang menimpanya) ===\n", cf.to_string())
cf.to_csv(OUT / "failure_confusion.csv")


# ---------------------------------------------------------------- galeri
def draw(stem, t, path):
    img = Image.open(imgs[stem]).convert("RGB")
    s = 2; W, H = img.size
    L = img.resize((W * s, H * s)); R = L.copy()
    dl, dr = ImageDraw.Draw(L), ImageDraw.Draw(R)
    for g, st in zip(t["gt"], t["sgt"]):
        dl.rectangle([v * s for v in g[1:5]], outline=COLOR[int(g[0])], width=1 if st == 1 else 3)
    for p, st in zip(t["pr"], t["spr"]):
        col = {1: (0, 255, 0), 0: (255, 255, 255), 2: (255, 0, 255)}[int(st)]
        dr.rectangle([v * s for v in p[2:6]], outline=col, width=2)
    cv = Image.new("RGB", (W * s * 2, H * s + 36), (20, 20, 20))
    cv.paste(L, (0, 0)); cv.paste(R, (W * s, 0))
    ImageDraw.Draw(cv).text((8, H * s + 10),
        "kiri: GT (MA merah, HE oranye, EX kuning, SE cyan; garis tebal = terlewat) | "
        "kanan: hijau = benar, putih = FP latar, magenta = salah kelas", fill=(255, 255, 255))
    cv.save(path, quality=90)

g = a.gallery
good = sorted([t for t in tiles if t["n_gt"] >= 3], key=lambda t: (t["fn"] + t["fp"], -t["n_gt"]))[:g]
missed = sorted([t for t in tiles if t["fn"] > 0], key=lambda t: -t["fn"])[:g]
fpheavy = sorted([t for t in tiles if t["fp"] > 0], key=lambda t: -t["fp"])[:g]
for name, lst in [("benar", good), ("terlewat", missed), ("fp", fpheavy)]:
    for i, t in enumerate(lst, 1):
        draw(t["stem"], t, OUT / "qualitative" / f"{name}_{i:02d}_{t['stem']}.jpg")
print(f"\nGambar disimpan di {OUT / 'qualitative'}")