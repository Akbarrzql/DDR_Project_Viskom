"""Konfigurasi global project: path, kelas lesi, dan pemetaan istilah awam."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
DDR_DIR = DATA_DIR / "DDR"
SEG_DIR = DDR_DIR / "lesion_segmentation"
DET_DIR = DDR_DIR / "lesion_detection"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EDA_DIR = REPORTS_DIR / "eda"

# Nama folder di dataset tidak seragam: anotasi test bernama "tet",
# dan val bernama "val" (segmentasi) tetapi "valid" (deteksi).
SPLITS = ["train", "val", "test"]
SEG_IMAGE_SPLIT_DIR = {"train": "train", "val": "val", "test": "test"}
SEG_MASK_SPLIT_DIR = {"train": "train", "val": "val", "test": "tet"}
DET_SPLIT_DIR = {"train": "train", "val": "valid", "test": "test"}

# Urutan kelas = category_id COCO (mulai dari 1)
CLASSES = ["MA", "HE", "EX", "SE"]
CLASS_FULL_NAME = {
    "MA": "microaneurysm",
    "HE": "hemorrhage",
    "EX": "hard exudate",
    "SE": "soft exudate",
}
XML_LABEL_TO_CLASS = {"ma": "MA", "he": "HE", "ex": "EX", "se": "SE"}

# Warna RGB untuk visualisasi
CLASS_COLOR = {
    "MA": (230, 25, 75),    # merah
    "HE": (245, 130, 48),   # oranye
    "EX": (255, 225, 25),   # kuning
    "SE": (70, 240, 240),   # cyan
}

# Istilah awam per kelas, dipakai di query dan aplikasi
LAYMAN_TERMS = {
    "MA": ["titik merah kecil", "bintik merah kecil", "titik merah", "red dot", "small red dot"],
    "HE": ["pendarahan", "bercak merah", "perdarahan", "bleeding", "red blot"],
    "EX": ["bercak kuning", "eksudat keras", "bintik kuning", "yellow spot", "yellow patch"],
    "SE": ["bercak putih", "kapas", "cotton wool spot", "eksudat lunak", "white fluffy patch"],
}

# Perintah umum yang berarti keempat kelas
GENERIC_DR_QUERIES = ["tanda retinopati diabetik", "diabetic retinopathy signs", "semua lesi"]

IMAGE_EXT = ".jpg"
MASK_EXT = ".tif"
