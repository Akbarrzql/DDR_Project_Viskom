"""Grounding DINO zero-shot dengan tiling."""
from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from . import config as C
from .tiling import filter_tile_boxes, merge_tile_predictions, tile_origins, fov_small, windows_for_image  # noqa: F401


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
    """['MA', 'EX'] -> 'microaneurysm. hard exudate.'"""
    return ". ".join(C.CLASS_FULL_NAME[c] for c in classes) + "."


class GDinoZeroShot:
    def __init__(self, model_key: str = "gdino-tiny", dev: str | None = None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.dev = dev or device()
        path = C.MODELS_DIR / model_key
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(self.dev).eval()

    def _token_spans(self, prompt: str, classes: list[str]) -> list[list[int]]:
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
        """Batch crop -> list (kotak xyxy ternormalisasi, skor, kelas) per crop."""
        prompt = build_prompt(classes)
        spans = self._token_spans(prompt, classes)
        inputs = self.processor(images=crops, text=[prompt] * len(crops), return_tensors="pt",
                                padding=True).to(self.dev)
        out = self.model(**inputs)
        prob = out.logits.sigmoid()                                           # (B, Q, T)
        cls_prob = torch.stack([prob[..., s].max(-1).values for s in spans], -1)  # (B, Q, K)
        score, k = cls_prob.max(-1)                                           # (B, Q)
        cx, cy, w, h = out.pred_boxes.unbind(-1)                              # 0..1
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
        _sync(self.dev)
        t0 = time.perf_counter()
        H, W = img.shape[:2]
        wins, fov = windows_for_image(img, tile, overlap, min_fov)

        all_b, all_s, all_k = [], [], []
        for i in range(0, len(wins), batch_size):
            chunk = wins[i:i + batch_size]
            crops = [Image.fromarray(img[y:y + h, x:x + w]) for x, y, w, h in chunk]
            for (x, y, w, h), (bn, s, k) in zip(chunk, self.predict_crops(crops, classes, min_score, topk)):
                if len(s) == 0:
                    continue
                bp = bn * np.array([w, h, w, h], np.float32)
                ok = filter_tile_boxes(bp, (x, y, w, h), (H, W), fov, tile, overlap)
                all_b.append(bp[ok] + np.array([x, y, x, y], np.float32)); all_s.append(s[ok]); all_k.append(k[ok])

        B, S, K = merge_tile_predictions(all_b, all_s, all_k, nms_iou, max_det)
        _sync(self.dev)
        return dict(boxes=B, scores=S, cls=[classes[i] for i in K], n_tiles=len(wins),
                    seconds=time.perf_counter() - t0)
