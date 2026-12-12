"""Inferensi zero-shot Grounding DINO dengan tiling.

File: src/zeroshot.py
Dipakai oleh: scripts/run_zeroshot_val.py (menjalankan inferensi) dan
notebooks/02_zeroshot_val.ipynb (visualisasi contoh).

Alur per citra:
  1. Citra dipotong menjadi tile T x T dengan overlap (default 128 px). Tile di luar
     area fundus (FOV) dilewati. tile=None berarti citra utuh tanpa tiling.
  2. Setiap tile di-resize processor ke 800 px (sisi pendek), jadi lesi diperbesar 800/T kali.
  3. Skor kelas per kotak = sigmoid logit maksimum di token-token frasa kelas itu
     (lebih stabil daripada mem-parsing label teks hasil post-processing HF).
  4. Kotak dipetakan kembali ke koordinat citra asli, lalu digabung dengan NMS per kelas.
     Pasca-proses (tanpa melihat GT): (a) buang kotak selebar/setinggi >80% crop,
     (b) buang kotak kecil terpotong tepi tile, (c) buang kotak berpusat di luar fundus.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from . import config as C


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sync(dev: str):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def build_prompt(classes: list[str]) -> str:
    """['MA','EX'] -> 'microaneurysm. hard exudate.' (format frasa Grounding DINO)."""
    return ". ".join(C.CLASS_FULL_NAME[c] for c in classes) + "."


# ----------------------------------------------------------------------------- tiling
def tile_origins(H: int, W: int, tile: int | None, overlap: int) -> list[tuple[int, int, int, int]]:
    """Daftar jendela (x0, y0, w, h). Tile terakhir digeser agar menempel tepi citra
    (tanpa padding), sehingga semua tile berukuran sama."""
    if tile is None:
        return [(0, 0, W, H)]
    stride = tile - overlap

    def starts(L):
        if L <= tile:
            return [0]
        s = list(range(0, L - tile + 1, stride))
        if s[-1] + tile < L:
            s.append(L - tile)
        return s

    return [(x, y, min(tile, W), min(tile, H)) for y in starts(H) for x in starts(W)]


def fov_small(img: np.ndarray, f: int = 8, thresh: int = 15) -> np.ndarray:
    """Mask FOV pada resolusi 1/f (cepat), untuk membuang tile hitam."""
    small = cv2.resize(img[..., 0], None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    m = cv2.morphologyEx((small > thresh).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m.astype(bool)


# ----------------------------------------------------------------------------- model
class GDinoZeroShot:
    def __init__(self, model_key: str = "gdino-tiny", dev: str | None = None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.dev = dev or device()
        path = C.MODELS_DIR / model_key
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(self.dev).eval()

    def _token_spans(self, prompt: str, classes: list[str]) -> list[list[int]]:
        """Indeks token untuk setiap frasa kelas di prompt."""
        enc = self.processor.tokenizer(prompt, return_offsets_mapping=True)
        spans = []
        for c in classes:
            name = C.CLASS_FULL_NAME[c]
            a = prompt.index(name)
            b = a + len(name)
            idx = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s >= a and e <= b]
            spans.append(idx)
        return spans

    @torch.no_grad()
    def predict_crops(self, crops: list[Image.Image], classes: list[str], min_score: float, topk: int):
        """Satu batch crop -> list (boxes_norm_xyxy, scores, cls_idx) per crop."""
        prompt = build_prompt(classes)
        spans = self._token_spans(prompt, classes)
        inputs = self.processor(images=crops, text=[prompt] * len(crops), return_tensors="pt",
                                padding=True).to(self.dev)
        out = self.model(**inputs)
        prob = out.logits.sigmoid()                                           # (B, Q, T)
        cls_prob = torch.stack([prob[..., s].max(-1).values for s in spans], -1)  # (B, Q, K)
        score, k = cls_prob.max(-1)                                           # (B, Q)
        cx, cy, w, h = out.pred_boxes.unbind(-1)                              # normalisasi 0..1
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1)
        res = []
        for b in range(len(crops)):
            s = score[b]
            keep = torch.nonzero(s >= min_score).flatten()
            keep = keep[s[keep].argsort(descending=True)[:topk]]
            res.append((boxes[b, keep].float().cpu().numpy(), s[keep].float().cpu().numpy(),
                        k[b, keep].cpu().numpy()))
        return res

    def predict_image(self, img: np.ndarray, classes: list[str], tile: int | None, overlap: int = 128,
                      batch_size: int = 4, min_score: float = 0.05, topk: int = 300,
                      nms_iou: float = 0.5, max_det: int = 1000, min_fov: float = 0.02) -> dict:
        """Prediksi satu citra RGB (H, W, 3). Kembalikan kotak dalam piksel citra asli."""
        _sync(self.dev)
        t0 = time.perf_counter()
        H, W = img.shape[:2]
        wins = tile_origins(H, W, tile, overlap)
        fov, f = fov_small(img), 8
        if tile is not None:  # buang tile yang hampir seluruhnya di luar fundus
            wins = [w for w in wins if fov[w[1] // f:(w[1] + w[3]) // f, w[0] // f:(w[0] + w[2]) // f].mean() >= min_fov]

        all_b, all_s, all_k = [], [], []
        for i in range(0, len(wins), batch_size):
            chunk = wins[i:i + batch_size]
            crops = [Image.fromarray(img[y:y + h, x:x + w]) for x, y, w, h in chunk]
            for (x, y, w, h), (bn, s, k) in zip(chunk, self.predict_crops(crops, classes, min_score, topk)):
                if len(s) == 0:
                    continue
                bp = bn * np.array([w, h, w, h], np.float32)
                bw, bh = bp[:, 2] - bp[:, 0], bp[:, 3] - bp[:, 1]
                # (a) buang kotak yang lebar ATAU tingginya > 80% crop: zero-shot sering mengotaki
                #     tepi lingkaran fundus / latar hitam. Lesi terbesar (p99) ~190 px, jauh di bawahnya.
                ok = ~((bw > 0.8 * w) | (bh > 0.8 * h))
                # (c) buang kotak yang pusatnya di luar FOV (lesi selalu di dalam fundus)
                gx = np.clip(((bp[:, 0] + bp[:, 2]) / 2 + x) // f, 0, fov.shape[1] - 1).astype(int)
                gy = np.clip(((bp[:, 1] + bp[:, 3]) / 2 + y) // f, 0, fov.shape[0] - 1).astype(int)
                ok &= fov[gy, gx]
                # (b) buang kotak kecil yang menyentuh tepi dalam tile: karena overlap 128 px,
                #     lesi itu muncul utuh di tile tetangga (hindari kotak terpotong = FP ganda)
                if tile is not None:
                    m = 2
                    touch = ((bp[:, 0] <= m) & (x > 0)) | ((bp[:, 1] <= m) & (y > 0)) | \
                            ((bp[:, 2] >= w - m) & (x + w < W)) | ((bp[:, 3] >= h - m) & (y + h < H))
                    ok &= ~(touch & (np.maximum(bw, bh) < overlap))
                bp = bp[ok] + np.array([x, y, x, y], np.float32)
                all_b.append(bp); all_s.append(s[ok]); all_k.append(k[ok])

        if all_b:
            B = torch.from_numpy(np.concatenate(all_b)); S = torch.from_numpy(np.concatenate(all_s))
            K = torch.from_numpy(np.concatenate(all_k)).long()
            keep = batched_nms(B, S, K, nms_iou)[:max_det]
            B, S, K = B[keep].numpy(), S[keep].numpy(), K[keep].numpy()
        else:
            B, S, K = np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        _sync(self.dev)
        return dict(boxes=B, scores=S, cls=[classes[i] for i in K], n_tiles=len(wins),
                    seconds=time.perf_counter() - t0)
