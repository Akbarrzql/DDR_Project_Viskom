"""Fine-tune Grounding DINO tiny pada tile DDR (t400) + evaluasi AP50 val per kelas.
Latih : python -m scripts.gdino_train --epochs 12
Eval  : python -m scripts.gdino_train --eval-only --eval-n 0
"""
from __future__ import annotations
import argparse, contextlib, io, random, time, warnings
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "yolo" / "t400"
CLASSES = ["MA", "HE", "EX", "SE"]
PROMPT = "microaneurysm . hemorrhage . hard exudate . soft exudate ."   # urutan = kelas 0..3
YOLO_AP = {"MA": .177, "HE": .385, "EX": .324, "SE": .515}              # patokan YOLOv8 t400 (val)
dev = "cuda"

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--accum", type=int, default=8, help="tile per update (batch efektif)")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--neg", type=float, default=0.2, help="jumlah tile tanpa lesi per epoch = neg x jumlah tile berlesi")
ap.add_argument("--max-train", type=int, default=0, help="batasi tile per epoch (uji cepat); 0 = semua")
ap.add_argument("--eval-n", type=int, default=600, help="jumlah tile val untuk eval; 0 = semua")
ap.add_argument("--out", default="models/gdino-ft")
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--ckpt", default=None, help="default: <out>/best.pt")
a = ap.parse_args()
out_dir = ROOT / a.out
out_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- data
def list_images(split):
    return {p.stem: p for p in (D / "images" / split).iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")}

def read_label(split, stem):
    p = D / "labels" / split / f"{stem}.txt"
    if not p.exists() or p.stat().st_size == 0:
        return np.zeros((0, 5))
    r = np.loadtxt(p, ndmin=2)
    if r.size == 0:
        return np.zeros((0, 5))
    return r[(r[:, 3] > 0) & (r[:, 4] > 0)]                  # buang kotak kosong

def make_target(r):
    return {"class_labels": torch.tensor(r[:, 0], dtype=torch.long, device=dev),
            "boxes": torch.tensor(r[:, 1:5], dtype=torch.float32, device=dev)}   # cx cy w h (0-1)


# ---------------------------------------------------------------- model
proc = AutoProcessor.from_pretrained(ROOT / "models" / "gdino-tiny")
model = AutoModelForZeroShotObjectDetection.from_pretrained(ROOT / "models" / "gdino-tiny").to(dev)
for n, p in model.named_parameters():
    p.requires_grad = "backbone" not in n                    # Swin + BERT dibekukan
params = [p for p in model.parameters() if p.requires_grad]
print(f"trainable {sum(p.numel() for p in params)/1e6:.1f} M dari {sum(p.numel() for p in model.parameters())/1e6:.1f} M")

def trainable_state():
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}

def load_trainable(sd):
    cur = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in sd.items():
            cur[n].copy_(v)

tok = proc.tokenizer
DOT = tok.convert_tokens_to_ids(".")
SKIP = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}

def phrase_map(ids, L):
    """Matriks (4, L): rata-rata token tiap frasa (dipisah titik) -> skor per kelas."""
    m = torch.zeros(len(CLASSES), L, device=dev)
    k = 0
    for i, t in enumerate(ids.tolist()):
        if t == DOT:
            k += 1
        elif t not in SKIP and k < len(CLASSES):
            m[k, i] = 1
    return m / m.sum(1, keepdim=True).clamp(min=1)


# ---------------------------------------------------------------- evaluasi (tingkat tile, seperti val YOLO)
@torch.no_grad()
def evaluate(n):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    model.eval()
    imgs = list_images("val")
    stems = sorted(imgs)
    if n and n < len(stems):
        stems = random.Random(0).sample(stems, n)            # subset tetap (seed 0)
    gt = {"images": [], "annotations": [],
          "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
    dets, aid = [], 0
    for iid, s in enumerate(stems):
        img = Image.open(imgs[s]).convert("RGB")
        W, H = img.size
        gt["images"].append({"id": iid, "width": W, "height": H, "file_name": imgs[s].name})
        for c, cx, cy, w, h in read_label("val", s):
            aid += 1
            gt["annotations"].append({"id": aid, "image_id": iid, "category_id": int(c) + 1, "iscrowd": 0,
                                      "area": float(w * W * h * H),
                                      "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H]})
        inp = proc(images=img, text=PROMPT, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(**inp)
        if iid == 0:
            pm = phrase_map(inp["input_ids"][0], o.logits.shape[-1])
            print("token per frasa (MA,HE,EX,SE):", (pm > 0).sum(1).tolist())
        sc = (o.logits.float().sigmoid()[0] @ pm.T).flatten()          # (900*4,)
        bx = o.pred_boxes.float()[0]
        val, idx = sc.topk(min(300, sc.numel()))
        for v, t in zip(val.tolist(), idx.tolist()):
            if v < 0.01:
                break
            q, k = divmod(t, len(CLASSES))
            cx, cy, w, h = bx[q].tolist()
            dets.append({"image_id": iid, "category_id": k + 1, "score": v,
                         "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H]})
    if not dets:
        return {c: 0.0 for c in CLASSES}
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(); cg.dataset = gt; cg.createIndex()
        ev = COCOeval(cg, cg.loadRes(dets), "bbox")
        ev.params.maxDets = [10, 100, 300]
        ev.evaluate(); ev.accumulate()
    prec = ev.eval["precision"][0, :, :, 0, -1]                         # IoU 0.5, area all, maxDet terbesar
    res = {}
    for k, c in enumerate(CLASSES):
        p = prec[:, k]
        res[c] = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
    return res

def report(res, tag):
    m = float(np.nanmean(list(res.values())))
    print(f"[{tag}] AP50 " + " | ".join(f"{c} {res[c]:.3f}" for c in CLASSES) +
          f" || mAP50 {m:.3f}  (YOLO t400: 0.350)", flush=True)
    return m


# ---------------------------------------------------------------- hanya evaluasi
if a.eval_only:
    ck = torch.load(ROOT / (a.ckpt or f"{a.out}/best.pt"), map_location="cpu", weights_only=False)
    load_trainable(ck["model"])
    print("checkpoint epoch:", ck.get("epoch"))
    res = evaluate(a.eval_n)
    report(res, "val")
    print("selisih vs YOLO:", {c: round(res[c] - YOLO_AP[c], 3) for c in CLASSES})
    raise SystemExit


# ---------------------------------------------------------------- training
tr = list_images("train")
pos, neg = [], []
for s in sorted(tr):
    (pos if len(read_label("train", s)) else neg).append(s)
print(f"train: {len(pos)} tile berlesi, {len(neg)} tile kosong")

opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)

def fwd(stem):
    img = Image.open(tr[stem]).convert("RGB")
    inp = proc(images=img, text=PROMPT, return_tensors="pt").to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**inp, labels=[make_target(read_label("train", stem))]).loss

use_neg = a.neg > 0 and len(neg) > 0
if use_neg:                                                  # uji: apakah tile tanpa lesi aman untuk loss?
    try:
        model.train(); fwd(neg[0]).backward(); opt.zero_grad(set_to_none=True)
    except Exception as e:
        print("PERINGATAN: tile kosong tidak didukung loss, dilewati ->", repr(e)[:200])
        use_neg = False

start, best = 0, -1.0
last = out_dir / "last.pt"
if last.exists():
    ck = torch.load(last, map_location="cpu", weights_only=False)
    load_trainable(ck["model"]); opt.load_state_dict(ck["opt"])
    start, best = ck["epoch"], ck.get("best", -1.0)
    print(f"RESUME dari epoch {start}")

for ep in range(start, a.epochs):
    lr = a.lr * (0.1 if ep >= int(0.7 * a.epochs) else 1.0)  # turun 10x di 30% epoch terakhir
    for g in opt.param_groups:
        g["lr"] = lr
    rng = random.Random(1000 + ep)
    lst = pos + (rng.sample(neg, min(len(neg), int(a.neg * len(pos)))) if use_neg else [])
    rng.shuffle(lst)
    if a.max_train:
        lst = lst[:a.max_train]
    model.train()
    t0, run, nrun = time.time(), 0.0, 0
    for i, s in enumerate(lst):
        loss = fwd(s)
        if not torch.isfinite(loss):
            print("loss NaN/inf, tile dilewati:", s); continue
        (loss / a.accum).backward()
        run += loss.item(); nrun += 1
        if (i + 1) % a.accum == 0 or i + 1 == len(lst):
            torch.nn.utils.clip_grad_norm_(params, 0.1)
            opt.step(); opt.zero_grad(set_to_none=True)
        if i == 19 or (i + 1) % 200 == 0:
            sp = (i + 1) / (time.time() - t0)
            print(f"ep {ep+1}/{a.epochs} tile {i+1}/{len(lst)} loss {run/max(nrun,1):.2f} | {sp:.2f} tile/dtk "
                  f"| sisa epoch ~{(len(lst)-i-1)/sp/60:.0f} mnt | VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GB",
                  flush=True)
            run, nrun = 0.0, 0
    res = evaluate(a.eval_n)
    m = report(res, f"val ep{ep+1}")
    if m > best:
        best = m
        torch.save({"epoch": ep + 1, "model": trainable_state(), "ap50": res}, out_dir / "best.pt")
    torch.save({"epoch": ep + 1, "model": trainable_state(), "opt": opt.state_dict(), "best": best}, last)
    print(f"epoch {ep+1} selesai ({(time.time()-t0)/60:.1f} mnt), best mAP50 {best:.3f}", flush=True)