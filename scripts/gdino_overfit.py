"""Uji overfit Grounding DINO tiny: latih 4 tile berlesi ~100 langkah. Loss harus turun tajam."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "microaneurysm . hemorrhage . hard exudate . soft exudate ."   # urutan = kelas YOLO 0..3 (MA,HE,EX,SE)

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--micro", type=int, default=2, help="tile per forward (turunkan ke 1 bila OOM)")
a = ap.parse_args()

dev = "cuda"
D = ROOT / "data" / "yolo" / "t400"
labels = sorted((D / "labels" / "train").glob("*.txt"))
picked = [p for p in labels if len(np.loadtxt(p, ndmin=2)) >= 3][:4]      # 4 tile dengan >= 3 lesi
assert len(picked) == 4, "tile berlesi kurang"
imgs, tg = [], []
for p in picked:
    f = next((D / "images" / "train").glob(p.stem + ".*"))
    imgs.append(Image.open(f).convert("RGB"))
    r = np.loadtxt(p, ndmin=2)                                           # kelas cx cy w h (0-1)
    tg.append({"class_labels": torch.tensor(r[:, 0], dtype=torch.long, device=dev),
               "boxes": torch.tensor(r[:, 1:], dtype=torch.float32, device=dev)})
print("tile:", [p.stem for p in picked], "| lesi:", [len(t["boxes"]) for t in tg])

proc = AutoProcessor.from_pretrained(ROOT / "models" / "gdino-tiny")
model = AutoModelForZeroShotObjectDetection.from_pretrained(ROOT / "models" / "gdino-tiny").to(dev)
for n, p in model.named_parameters():
    if "backbone" in n:                                                  # Swin + BERT dibekukan
        p.requires_grad = False
params = [p for p in model.parameters() if p.requires_grad]
print(f"trainable {sum(p.numel() for p in params)/1e6:.1f} M dari {sum(p.numel() for p in model.parameters())/1e6:.1f} M")
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)

batches = []
for i in range(0, 4, a.micro):
    inp = proc(images=imgs[i:i + a.micro], text=[PROMPT] * len(imgs[i:i + a.micro]), return_tensors="pt").to(dev)
    batches.append((inp, tg[i:i + a.micro]))

model.train()
for step in range(a.steps):
    tot = 0.0
    for inp, t in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inp, labels=t).loss / len(batches)
        loss.backward(); tot += loss.item()
    torch.nn.utils.clip_grad_norm_(params, 0.1)
    opt.step(); opt.zero_grad()
    if step % 10 == 0:
        print(f"step {step:3d} loss {tot:.3f} | VRAM puncak {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)

# Cek ukuran kotak prediksi (px pada tile 400) vs kotak GT
model.eval(); inp, t = batches[0]
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model(**inp)
sc = out.logits.float().sigmoid().max(-1).values[0]
top = sc.topk(20).indices
pb = out.pred_boxes.float()[0][top] * 400
gb = t[0]["boxes"] * 400
print("median sisi kotak prediksi (px):", round(float(pb[:, 2:].median()), 1), "| median sisi GT (px):", round(float(gb[:, 2:].median()), 1))