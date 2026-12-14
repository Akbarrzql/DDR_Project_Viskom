"""Inferensi Grounding DINO (hasil fine-tune) untuk citra utuh lewat tiling.

File: src/gdino_infer.py
Dipakai oleh: scripts/predict_gdino_val.py (evaluasi) dan, nanti, aplikasi web.
Tiling dan pasca-proses sama dengan YOLO (src/tiling.py) agar perbandingan adil.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from . import config as C
from .tiling import filter_tile_boxes, merge_tile_predictions, windows_for_image

PROMPT = "microaneurysm . hemorrhage . hard exudate . soft exudate ."   # urutan = C.CLASSES
DEFAULT_CKPT = C.MODELS_DIR / "gdino-ft" / "final_ep12.pt"


class GDino:
    def __init__(self, ckpt=DEFAULT_CKPT, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        base = C.MODELS_DIR / "gdino-tiny"
        self.proc = AutoProcessor.from_pretrained(base)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(base).to(self.dev)
        ck = torch.load(Path(ckpt), map_location="cpu", weights_only=False)
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for n, v in ck["model"].items():
                params[n].copy_(v)
        self.model.eval()
        self.epoch = ck.get("epoch")
        tok = self.proc.tokenizer
        self._dot = tok.convert_tokens_to_ids(".")
        self._skip = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
        self._pm = None

    def _phrase_map(self, ids, L):
        """Matriks (4, L): rata-rata token tiap frasa (dipisah titik) -> skor per kelas."""
        m = torch.zeros(len(C.CLASSES), L, device=self.dev)
        k = 0
        for i, t in enumerate(ids.tolist()):
            if t == self._dot:
                k += 1
            elif t not in self._skip and k < len(C.CLASSES):
                m[k, i] = 1
        return m / m.sum(1, keepdim=True).clamp(min=1)

    @torch.no_grad()
    def _run(self, crops, min_score, topk):
        """crops: list PIL berukuran sama. Kembalikan list (kotak xyxy px, skor, kelas) per crop."""
        inp = self.proc(images=crops, text=[PROMPT] * len(crops), return_tensors="pt").to(self.dev)
        with torch.autocast(device_type=self.dev.split(":")[0], dtype=torch.bfloat16,
                            enabled=self.dev.startswith("cuda")):
            o = self.model(**inp)
        if self._pm is None:
            self._pm = self._phrase_map(inp["input_ids"][0], o.logits.shape[-1])
        sc = o.logits.float().sigmoid() @ self._pm.T                    # (n, 900, 4)
        bx = o.pred_boxes.float()
        res = []
        for i, im in enumerate(crops):
            W, H = im.size
            flat = sc[i].flatten()
            val, idx = flat.topk(min(topk, flat.numel()))
            keep = val >= min_score
            val, idx = val[keep], idx[keep]
            q, k = idx // len(C.CLASSES), idx % len(C.CLASSES)
            cx, cy, w, h = bx[i][q].unbind(-1)
            xyxy = torch.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], -1)
            res.append((xyxy.cpu().numpy().astype(np.float32),
                        val.cpu().numpy().astype(np.float32),
                        k.cpu().numpy().astype(int)))
        return res

    def predict_image(self, img, tile=400, overlap=128, min_fov=0.02, batch=4,
                      min_score=0.01, topk=300, nms_iou=0.5):
        """img: RGB uint8 (H, W, 3). Kembalikan (kotak xyxy, skor, indeks kelas, jumlah tile)."""
        H, W = img.shape[:2]
        wins, fov = windows_for_image(img, tile, overlap, min_fov)
        all_b, all_s, all_k = [], [], []
        for i in range(0, len(wins), batch):
            chunk = wins[i:i + batch]
            crops = [Image.fromarray(np.ascontiguousarray(img[y:y + h, x:x + w])) for x, y, w, h in chunk]
            if len({c.size for c in crops}) == 1:
                outs = self._run(crops, min_score, topk)
            else:                                    # ukuran berbeda: proses satu per satu
                outs = [self._run([c], min_score, topk)[0] for c in crops]
            for (x, y, w, h), (bp, s, k) in zip(chunk, outs):
                if len(s) == 0:
                    continue
                ok = filter_tile_boxes(bp, (x, y, w, h), (H, W), fov, tile, overlap)
                all_b.append(bp[ok] + np.array([x, y, x, y], np.float32))
                all_s.append(s[ok])
                all_k.append(k[ok])
        B, S, K = merge_tile_predictions(all_b, all_s, all_k, nms_iou=nms_iou, max_det=1000)
        return B, S, K, len(wins)