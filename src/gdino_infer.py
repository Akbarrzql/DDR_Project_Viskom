"""Inferensi Grounding DINO (hasil fine-tune) untuk citra utuh lewat tiling.

File: src/gdino_infer.py
Dipakai oleh: scripts/predict_gdino_val.py (evaluasi) dan, nanti, aplikasi web.
Tiling dan pasca-proses sama dengan YOLO (src/tiling.py) agar perbandingan adil.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from . import config as C
from .tiling import filter_tile_boxes, merge_tile_predictions, windows_for_image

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

    def _phrase_map(self, ids, token_count, class_count):
        """Petakan token dari prompt ini ke frasa kelas, dipisahkan titik."""
        m = torch.zeros(class_count, token_count, device=self.dev)
        k = 0
        for i, t in enumerate(ids.tolist()):
            if t == self._dot:
                k += 1
            elif t not in self._skip and k < class_count:
                m[k, i] = 1
        return m / m.sum(1, keepdim=True).clamp(min=1)

    @torch.no_grad()
    def _forward(self, crops, prompt):
        # GroundingDINO interprets a flat list of strings without periods as
        # candidate labels for one image, even when there are several crops.
        caption = prompt if "." in prompt else f"{prompt}."
        inputs = self.proc(images=crops, text=[caption] * len(crops), return_tensors="pt").to(self.dev)
        with torch.autocast(device_type=self.dev.split(":")[0], dtype=torch.bfloat16,
                            enabled=self.dev.startswith("cuda")):
            output = self.model(**inputs)
        return inputs, output

    def _run(self, crops, min_score, topk, prompt, class_ids):
        """Kembalikan kotak xyxy, skor, dan kelas per potongan citra."""
        inp, o = self._forward(crops, prompt)
        class_count = len(class_ids)
        phrase_map = self._phrase_map(inp["input_ids"][0], o.logits.shape[-1], class_count)
        sc = o.logits.float().sigmoid() @ phrase_map.T
        bx = o.pred_boxes.float()
        res = []
        for i, im in enumerate(crops):
            W, H = im.size
            flat = sc[i].flatten()
            val, idx = flat.topk(min(topk, flat.numel()))
            keep = val >= min_score
            val, idx = val[keep], idx[keep]
            q, k = idx // class_count, class_ids[idx % class_count]
            cx, cy, w, h = bx[i][q].unbind(-1)
            xyxy = torch.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], -1)
            res.append((xyxy.cpu().numpy().astype(np.float32),
                        val.cpu().numpy().astype(np.float32),
                        k.cpu().numpy().astype(int)))
        return res

    def predict_image(self, img, tile=400, overlap=128, min_fov=0.02, batch=4,
                      min_score=0.01, topk=300, nms_iou=0.5, *, labels=None):
        """img: RGB uint8 (H, W, 3). Kembalikan (kotak xyxy, skor, indeks kelas, jumlah tile)."""
        labels = C.CLASSES if labels is None else labels
        if not labels:
            raise ValueError("Pilih minimal satu kelas untuk prompt Grounding DINO.")
        prompt = " . ".join(C.CLASS_FULL_NAME[label] for label in labels) + " ."
        class_ids = torch.tensor([C.CLASSES.index(label) for label in labels], device=self.dev)
        predict = partial(self._run, min_score=min_score, topk=topk, prompt=prompt, class_ids=class_ids)
        predictions, n_tiles = self._tiled_predictions(img, predict, tile, overlap, min_fov, batch)
        all_b, all_s, all_k = zip(*predictions) if predictions else ([], [], [])
        B, S, K = merge_tile_predictions(all_b, all_s, all_k, nms_iou=nms_iou, max_det=1000)
        return B, S, K, n_tiles

    def _run_prompt(self, crops, prompt, threshold):
        inputs, output = self._forward(crops, prompt)
        results = self.proc.post_process_grounded_object_detection(
            output, inputs.input_ids, threshold=threshold, text_threshold=threshold,
            target_sizes=[(crop.height, crop.width) for crop in crops],
        )
        return [
            (
                result["boxes"].float().cpu().numpy(),
                result["scores"].float().cpu().numpy(),
                np.asarray(result["text_labels"]),
            )
            for result in results
        ]

    def predict_prompt(self, img, prompt, tile=400, overlap=128, min_fov=0.02,
                       batch=4, threshold=0.25, nms_iou=0.5):
        """Gunakan deskripsi langsung dan pertahankan frasa yang cocok untuk tiap kotak."""
        predict = partial(self._run_prompt, prompt=prompt, threshold=threshold)
        predictions, n_tiles = self._tiled_predictions(img, predict, tile, overlap, min_fov, batch)
        if not predictions:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=str), n_tiles

        all_boxes, all_scores, all_phrases = zip(*predictions)
        boxes = np.concatenate(all_boxes).astype(np.float32)
        scores = np.concatenate(all_scores).astype(np.float32)
        phrases = np.concatenate(all_phrases)
        keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores), nms_iou)[:1000].numpy()
        return boxes[keep], scores[keep], phrases[keep], n_tiles

    def _tiled_predictions(self, img, predict, tile, overlap, min_fov, batch):
        H, W = img.shape[:2]
        wins, fov = windows_for_image(img, tile, overlap, min_fov)
        predictions = []
        for i in range(0, len(wins), batch):
            chunk = wins[i:i + batch]
            crops = [Image.fromarray(np.ascontiguousarray(img[y:y + h, x:x + w])) for x, y, w, h in chunk]
            if len({crop.size for crop in crops}) == 1:
                outputs = predict(crops)
            else:
                outputs = [predict([crop])[0] for crop in crops]
            for (x, y, w, h), (boxes, scores, labels) in zip(chunk, outputs):
                if not len(scores):
                    continue
                keep = filter_tile_boxes(boxes, (x, y, w, h), (H, W), fov, tile, overlap)
                if keep.any():
                    predictions.append((boxes[keep] + np.array([x, y, x, y], np.float32),
                                        scores[keep], labels[keep]))
        return predictions, len(wins)
