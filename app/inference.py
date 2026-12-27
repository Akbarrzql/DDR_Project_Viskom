"""Jembatan pipeline deteksi lokal ke format JSON editor Fundus."""

from dataclasses import dataclass
from gc import collect
from pathlib import Path
import re
from threading import Lock

import numpy as np

from src import config as C, queries
from src.config import CLASSES
from src.tiling import filter_tile_boxes, merge_tile_predictions, windows_for_image

MODELS = {"yolo": "YOLOv8", "gdino": "Grounding DINO"}
TILE, OVERLAP, MIN_FOV = 400, 128, 0.02
BATCH = 16


@dataclass(frozen=True)
class YoloProfile:
    weights: Path
    imgsz: int
    thresholds: dict[str, float]


YOLO_800 = YoloProfile(
    C.ROOT / "runs/yolo/t400_e30_sz800/weights/best.pt",
    800,
    {"MA": 0.10, "HE": 0.13, "EX": 0.17, "SE": 0.39},
)
# Profil eksplisit untuk notebook evaluasi lama.
YOLO_640 = YoloProfile(
    C.ROOT / "runs/yolo/t400_e30/weights/best.pt",
    640,
    {"MA": 0.10, "HE": 0.20, "EX": 0.15, "SE": 0.50},
)
# Grounding DINO epoch 12: threshold F1-terbaik di val (reports/gdino/f1_val_ep12.csv).
GDINO_THRESH = {"MA": 0.26, "HE": 0.23, "EX": 0.27, "SE": 0.22}

# Kandidat untuk membandingkan threshold: kotak yang skornya di bawah threshold bawaan tetapi
# masih >= CANDIDATE_RATIO x threshold, paling banyak MAX_CANDIDATES_PER_CLASS per kelas.
CANDIDATE_RATIO = 0.5
MAX_CANDIDATES_PER_CLASS = 100


def split_by_threshold(B, S, K, thresholds: dict[str, float]):
    """Pisahkan hasil mentah menjadi (kotak, skor, kelas) yang lolos threshold bawaan, kandidat di
    bawahnya, dan batas bawah skor kandidat per kelas."""
    floors = {code: thresholds[code] * CANDIDATE_RATIO for code in CLASSES}
    if not len(S):
        return (B, S, K), (B, S, K), floors
    thr = np.array([thresholds[c] for c in CLASSES])
    keep = S >= thr[K]
    near = ~keep & (S >= thr[K] * CANDIDATE_RATIO)
    chosen = []
    for index, code in enumerate(CLASSES):
        idx = np.flatnonzero(near & (K == index))
        idx = idx[np.argsort(-S[idx])][:MAX_CANDIDATES_PER_CLASS]
        if len(idx) == MAX_CANDIDATES_PER_CLASS:        # dipotong: batas bawah = skor terendah yang dikirim
            floors[code] = max(floors[code], float(S[idx].min()))
        chosen.append(idx)
    cand = np.concatenate(chosen)
    return (B[keep], S[keep], K[keep]), (B[cand], S[cand], K[cand]), floors


_model = None
_model_profile = None


def yolo_profile() -> YoloProfile:
    if YOLO_800.weights.is_file():
        return YOLO_800
    raise FileNotFoundError(
        f"Bobot YOLOv8 belum tersedia. Salin checkpoint tim ke {YOLO_800.weights}."
    )


def get_model(profile: YoloProfile | None = None):
    """Muat ulang YOLO hanya ketika profil checkpoint berubah."""
    global _model, _model_profile

    profile = profile or yolo_profile()
    if _model is None or profile != _model_profile:
        from ultralytics import YOLO

        model = YOLO(str(profile.weights))
        names = [model.names[i] for i in range(len(model.names))]
        if names != CLASSES:
            raise ValueError(f"Bobot bukan model empat kelas lesi: {names}")
        model.predict(np.zeros((TILE, TILE, 3), np.uint8), imgsz=profile.imgsz, verbose=False)
        _model, _model_profile = model, profile
    return _model


def detect_raw(img_rgb: np.ndarray, on_progress=None, *, profile: YoloProfile | None = None):
    """Deteksi YOLO sebelum threshold per kelas. Kembalikan (kotak xyxy, skor, indeks kelas, jumlah tile)."""
    profile = profile or yolo_profile()
    model = get_model(profile)
    H, W = img_rgb.shape[:2]
    wins, fov = windows_for_image(img_rgb, TILE, OVERLAP, MIN_FOV)
    all_b, all_s, all_k = [], [], []
    kw = dict(imgsz=profile.imgsz, conf=0.001, iou=0.6, max_det=300, verbose=False)   # conf rendah, disaring per kelas nanti
    for i in range(0, len(wins), BATCH):
        chunk = wins[i:i + BATCH]
        # Ultralytics menganggap array numpy berformat BGR -> balik kanal (sama seperti skrip Akbar)
        crops = [np.ascontiguousarray(img_rgb[y:y + h, x:x + w, ::-1]) for x, y, w, h in chunk]
        for (x, y, w, h), r in zip(chunk, model.predict(crops, **kw)):
            if len(r.boxes) == 0:
                continue
            bp = r.boxes.xyxy.cpu().numpy()
            ok = filter_tile_boxes(bp, (x, y, w, h), (H, W), fov, TILE, OVERLAP)
            all_b.append(bp[ok] + np.array([x, y, x, y], np.float32))
            all_s.append(r.boxes.conf.cpu().numpy()[ok])
            all_k.append(r.boxes.cls.cpu().numpy().astype(int)[ok])
        if on_progress:
            on_progress(min(i + BATCH, len(wins)), len(wins))
    B, S, K = merge_tile_predictions(all_b, all_s, all_k, nms_iou=0.5, max_det=1000)
    return B, S, K, len(wins)


def detect(img_rgb: np.ndarray, on_progress=None, *, profile: YoloProfile | None = None):
    """Deteksi lesi pada citra utuh. Kembalikan (kotak xyxy, skor, indeks kelas, jumlah tile).
    on_progress(selesai, total) dipanggil setiap satu kelompok tile selesai (untuk bar progres)."""
    profile = profile or yolo_profile()
    B, S, K, tiles = detect_raw(img_rgb, on_progress, profile=profile)
    if len(S):                                              # threshold per kelas
        thr = np.array([profile.thresholds[c] for c in C.CLASSES])
        keep = S >= thr[K]
        B, S, K = B[keep], S[keep], K[keep]
    return B, S, K, tiles


_gdino = None


def get_gdino():
    """Muat Grounding DINO hasil fine-tune sekali saja (bobot dasar models/gdino-tiny + models/gdino-ft/final_ep12.pt)."""
    global _gdino
    if _gdino is None:
        from src.gdino_infer import DEFAULT_CKPT, GDino
        if not DEFAULT_CKPT.exists():
            raise FileNotFoundError(f"Bobot GDINO tidak ditemukan di {DEFAULT_CKPT}. Minta final_ep12.pt dari kelompok.")
        if not (C.MODELS_DIR / "gdino-tiny").exists():
            raise FileNotFoundError("Model dasar belum diunduh. Jalankan: python -m scripts.download_models --only gdino-tiny")
        _gdino = GDino(DEFAULT_CKPT)
    return _gdino


def detect_gdino_raw(img_rgb: np.ndarray, labels: list[str]):
    """Deteksi GDINO sebelum threshold per kelas. Kembalikan (kotak xyxy, skor, indeks kelas, jumlah tile)."""
    return get_gdino().predict_image(
        img_rgb, tile=TILE, overlap=OVERLAP, min_fov=MIN_FOV, labels=labels,
    )


def detect_gdino(img_rgb: np.ndarray, labels: list[str]):
    """Deteksi lesi dengan GDINO untuk kelas `labels`. Kembalikan (kotak xyxy, skor, indeks kelas, jumlah tile)."""
    B, S, K, tiles = detect_gdino_raw(img_rgb, labels)
    if len(S):
        thr = np.array([GDINO_THRESH[c] for c in CLASSES])
        keep = S >= thr[K]
        B, S, K = B[keep], S[keep], K[keep]
    return B, S, K, tiles


LESION_TERMS = {
    code: (C.CLASS_FULL_NAME[code], *C.LAYMAN_TERMS[code])
    for code in CLASSES
}
LESION_TERMS["MA"] += ("mikroaneurisma", "bercak merah kecil", "red spot kecil")

POSITION_PATTERN = re.compile(
    r"\b(paling|di bagian|di sisi|sebelah|separuh|bagian|sisi|di) "
    r"(?:separuh |sebelah )?(kiri|kanan|atas|bawah)\b"
)


SIZE_PATTERN = re.compile(r"\b(terbesar|terkecil)\b")


def prompt_position(query: str) -> str:
    text = query.casefold()
    positions = {
        f"{'paling' if prefix == 'paling' else 'separuh'}_{direction}"
        for prefix, direction in POSITION_PATTERN.findall(text)
    }
    positions |= set(SIZE_PATTERN.findall(text))
    if len(positions) > 1:
        raise InvalidQuery("Tulis satu posisi atau ukuran pada citra per deteksi.")
    return next(iter(positions), "all")


def lesion_codes(text: str) -> set[str]:
    text = text.casefold()
    terms = sorted(
        ((term, code) for code, aliases in LESION_TERMS.items() for term in aliases),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    matches = set()
    for term, code in terms:
        # Match berakhiran -nya, dan jangan baca "bercak merah kecil" dua kali.
        pattern = rf"\b{re.escape(term)}(?:nya)?\b"
        text, count = re.subn(pattern, " ", text)
        if count:
            matches.add(code)
    return matches


def gdino_classes(query: str) -> list[str]:
    """Terjemahkan perintah pengguna menjadi daftar kode kelas untuk GDINO.

    GDINO di-fine-tune dengan nama lesi baku (microaneurysm, hemorrhage, ...), jadi teks pengguna
    tidak dikirim mentah: prompt awam Indonesia menurunkan mAP50 dari 0,21 ke 0,04."""
    general_question = re.search(
        r"\b(?:lesi\s+apa(?:\s+saja)?|apa\s+saja\s+lesi)\b", query, flags=re.IGNORECASE
    )
    generic = any(
        re.search(rf"\b{re.escape(term)}\b", query, flags=re.IGNORECASE)
        for term in (*C.GENERIC_DR_QUERIES, "seluruh lesi", "semua kelas")
    )
    codes = lesion_codes(query)
    if generic or (general_question and not codes):
        return list(CLASSES)
    if not codes:
        raise InvalidQuery("Sebut jenis lesi, mis. pendarahan atau bercak kuning.")
    return [code for code in CLASSES if code in codes]


def select_classes(B, S, K, wanted: list[str]):
    """Sisakan hanya kelas yang diminta."""
    sel = np.isin(K, [C.CLASSES.index(c) for c in wanted])
    return B[sel], S[sel], K[sel]


class InvalidQuery(ValueError):
    """Perintah filter tidak dikenali."""


POSITION_LABELS = {
    "all": "Seluruh citra", "separuh_kiri": "Separuh kiri", "separuh_kanan": "Separuh kanan",
    "separuh_atas": "Separuh atas", "separuh_bawah": "Separuh bawah", "paling_kiri": "Paling kiri",
    "paling_kanan": "Paling kanan", "paling_atas": "Paling atas", "paling_bawah": "Paling bawah",
    "terbesar": "Kotak terbesar", "terkecil": "Kotak terkecil",
}


def explain_query(query: str) -> dict:
    """Jelaskan cara perintah GDINO dibaca, tanpa menjalankan model (untuk visual grounding di editor).

    Memakai aturan yang sama dengan `gdino_classes` dan `prompt_position`, lalu menandai potongan teks
    yang menghasilkan tiap kelas atau posisi agar pengguna melihat kata mana memicu apa."""
    query = query[:160]
    spans = []
    masked = query.casefold()
    if len(masked) != len(query):  # karakter yang berubah panjang saat casefold: lewati penandaan
        masked = query.lower() if len(query.lower()) == len(query) else " " * len(query)
    for term in sorted((*C.GENERIC_DR_QUERIES, "seluruh lesi", "semua kelas"), key=len, reverse=True):
        for match in re.finditer(rf"\b{re.escape(term)}\b", masked):
            spans.append({"start": match.start(), "end": match.end(), "kind": "all"})
            masked = masked[:match.start()] + " " * len(term) + masked[match.end():]
    terms = sorted(((term, code) for code, aliases in LESION_TERMS.items() for term in aliases),
                   key=lambda item: len(item[0]), reverse=True)
    for term, code in terms:
        for match in re.finditer(rf"\b{re.escape(term)}(?:nya)?\b", masked):
            spans.append({"start": match.start(), "end": match.end(), "kind": "lesion", "code": code})
            masked = masked[:match.start()] + " " * (match.end() - match.start()) + masked[match.end():]
    for match in (*POSITION_PATTERN.finditer(masked), *SIZE_PATTERN.finditer(masked)):
        spans.append({"start": match.start(), "end": match.end(), "kind": "position"})
    spans.sort(key=lambda span: span["start"])
    result = {"query": query, "spans": spans, "classes": [], "position": "all",
              "position_label": POSITION_LABELS["all"], "error": None}
    try:
        result["classes"] = gdino_classes(query) if query.strip() else []
        result["position"] = prompt_position(query)
        result["position_label"] = POSITION_LABELS.get(result["position"], result["position"])
    except InvalidQuery as error:
        result["error"] = str(error)
    return result


class Detector:
    def __init__(self, key: str):
        if key not in ("yolo", "gdino"):
            raise ValueError("FUNDUS_MODEL harus yolo atau gdino.")
        self.key = key
        self.ready = False
        self.lock = Lock()

    def load(self) -> None:
        if self.key == "yolo":
            get_model()
        else:
            get_gdino()
        self.ready = True

    def run(
        self, image_path: Path, model: str | None = None, query: str = "", *,
        labels: list[str] | None = None, position: str = "all",
    ) -> dict:
        import cv2

        selected = model or self.key
        uses_prompt = selected == "gdino"
        query = query.strip() if uses_prompt else ""
        position = position if uses_prompt else "all"
        wanted = [] if uses_prompt else [label for label in CLASSES if labels is None or label in labels]
        if uses_prompt and not query:
            raise InvalidQuery("Isi deskripsi lesi untuk Grounding DINO.")
        if uses_prompt:
            gdino_wanted = gdino_classes(query)
            if position == "all":
                position = prompt_position(query)
        if not uses_prompt and not wanted:
            raise InvalidQuery("Pilih setidaknya satu kelas lesi.")

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError("Citra tersimpan tidak bisa dibaca.")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]
        with self.lock:
            self._select_model(selected)
            if uses_prompt:
                raw = detect_gdino_raw(image_rgb, gdino_wanted)
                thresholds = GDINO_THRESH
                gdino = get_gdino()
                variant = f"Epoch {gdino.epoch}" if gdino.epoch is not None else None
            else:
                profile = yolo_profile()
                raw = detect_raw(image_rgb, profile=profile)
                thresholds = profile.thresholds
                variant = f"imgsz {profile.imgsz}"
        tiles = raw[3]
        (boxes, scores, classes), (c_boxes, c_scores, c_classes), floors = split_by_threshold(*raw[:3], thresholds)

        # Perintah satu-kotak ("terbesar", "paling kiri") memilih dari himpunan yang sama persis dengan
        # threshold bawaan, jadi kandidat di bawah threshold tidak bisa dibandingkan secara adil.
        comparable = position == "all" or position.startswith("separuh_")
        if uses_prompt:
            if position != "all":
                keep = queries.select(boxes, position, (height, width))
                boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
                if comparable:
                    keep = queries.select(c_boxes, position, (height, width))
                    c_boxes, c_scores, c_classes = c_boxes[keep], c_scores[keep], c_classes[keep]
            wanted = gdino_wanted
        else:
            boxes, scores, classes = select_classes(boxes, scores, classes, wanted)
            c_boxes, c_scores, c_classes = select_classes(c_boxes, c_scores, c_classes, wanted)
        if not comparable:
            c_boxes, c_scores, c_classes = c_boxes[:0], c_scores[:0], c_classes[:0]

        def payloads(b, s, k):
            codes = [CLASSES[int(i)] for i in k]
            phrases = [C.CLASS_FULL_NAME[c] for c in codes] if uses_prompt else None
            return self._box_payloads(b, s, codes, (height, width), phrases)

        detections = payloads(boxes, scores, classes)
        candidates = payloads(c_boxes, c_scores, c_classes)
        return {
            "model": selected,
            "model_variant": variant,
            "query": query.strip(),
            "requested_labels": wanted,
            "prompt_mode": "mapped" if uses_prompt else "automatic",
            "position": position,
            "width": width,
            "height": height,
            "tile_count": tiles,
            "detections": detections,
            "unlabeled_count": 0,
            "thresholds": {code: thresholds[code] for code in wanted},
            "threshold_floors": {code: round(floors[code], 4) for code in wanted},
            "threshold_scope": "full" if comparable else "raise_only",
            "candidates": candidates,
        }

    @staticmethod
    def _box_payloads(boxes, scores, labels, image_size, phrases=None):
        height, width = image_size
        detections = []
        for index, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            x1, y1, x2, y2 = box.tolist()
            bbox = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
            if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                item = {"label": label, "bbox": bbox, "score": float(score)}
                if phrases is not None:
                    item["phrase"] = str(phrases[index])
                detections.append(item)
        return detections

    def _select_model(self, key: str):
        global _model, _model_profile, _gdino

        if key != self.key:
            self.ready = False
            _model = _model_profile = _gdino = None
            collect()
            self.key = key
        if not self.ready:
            self.load()
