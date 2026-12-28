"""Membaca citra, mask, dan anotasi XML dataset DDR."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import config as C


def image_path(split: str, image_id: str) -> Path:
    return C.SEG_DIR / "images" / C.SEG_IMAGE_SPLIT_DIR[split] / f"{image_id}{C.IMAGE_EXT}"


def mask_path(split: str, image_id: str, cls: str) -> Path:
    return C.SEG_DIR / "annotations" / C.SEG_MASK_SPLIT_DIR[split] / cls / f"{image_id}{C.MASK_EXT}"


def xml_path(split: str, image_id: str) -> Path:
    return C.DET_DIR / C.DET_SPLIT_DIR[split] / f"{image_id}.xml"


def list_image_ids(split: str) -> list[str]:
    d = C.SEG_DIR / "images" / C.SEG_IMAGE_SPLIT_DIR[split]
    return sorted(p.stem for p in d.glob(f"*{C.IMAGE_EXT}"))


def load_image(split: str, image_id: str) -> np.ndarray:
    """RGB uint8 (H, W, 3)."""
    return np.array(Image.open(image_path(split, image_id)).convert("RGB"))


def load_mask(split: str, image_id: str, cls: str) -> np.ndarray:
    p = mask_path(split, image_id, cls)
    return np.array(Image.open(p)) > 0


def fov_mask(img_rgb: np.ndarray, thresh: int = 15) -> np.ndarray:
    """Perkiraan area fundus dari kanal merah."""
    m = img_rgb[..., 0] > thresh
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    return m.astype(bool)


def mask_to_instances(mask: np.ndarray, connectivity: int = 8, min_area: int = 1) -> list[dict]:
    """Komponen terhubung -> list dict {x, y, w, h, area, cx, cy}."""
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    out = []
    for i in range(1, n):  # 0 = latar
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        out.append(dict(x=int(x), y=int(y), w=int(w), h=int(h), area=int(area),
                        cx=float(cents[i][0]), cy=float(cents[i][1])))
    return out


def parse_det_xml(split: str, image_id: str) -> dict:
    """Anotasi Pascal VOC. Kotak yang persis sama ditandai duplicate=True."""
    root = ET.parse(xml_path(split, image_id)).getroot()
    size = root.find("size")
    width, height = int(size.findtext("width")), int(size.findtext("height"))
    seen, objs = set(), []
    for o in root.iter("object"):
        bb = o.find("bndbox")
        cls = C.XML_LABEL_TO_CLASS.get(o.findtext("name").strip().lower(), o.findtext("name"))
        box = tuple(int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
        key = (cls, *box)
        objs.append(dict(cls=cls, xmin=box[0], ymin=box[1], xmax=box[2], ymax=box[3],
                         duplicate=key in seen))
        seen.add(key)
    return dict(filename=root.findtext("filename"), width=width, height=height, objects=objs)


def overlay_masks(img: np.ndarray, masks: dict[str, np.ndarray], alpha: float = 0.55) -> np.ndarray:
    out = img.copy().astype(np.float32)
    for cls, m in masks.items():
        color = np.array(C.CLASS_COLOR[cls], np.float32)
        out[m] = out[m] * (1 - alpha) + color * alpha
    return out.clip(0, 255).astype(np.uint8)


def draw_boxes(img: np.ndarray, boxes: list[tuple[str, int, int, int, int]], thickness: int = 4) -> np.ndarray:
    out = img.copy()
    for cls, x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), C.CLASS_COLOR.get(cls, (255, 255, 255)), thickness)
    return out
