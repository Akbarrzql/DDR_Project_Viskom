"""Ekspor hasil kasus dokter (PRD v2 DOK-08): laporan PDF satu halaman, JSON, dan ZIP semua kasus.

Pemanggil wajib sudah memastikan kepemilikan kasus. Yang diekspor adalah kotak tinjauan yang tersimpan.
"""
import csv
import json
import re
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from io import BytesIO, StringIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from backend import cases

WIB = timezone(timedelta(hours=7))
FONT = Path(__file__).resolve().parents[1] / "frontend" / "static" / "fonts" / "Inter-400.woff2"
COLORS = {"MA": "#ff7189", "HE": "#ff9957", "EX": "#f5da73", "SE": "#83e1ea"}
NAMES = {"MA": "Mikroaneurisma", "HE": "Perdarahan", "EX": "Eksudat keras", "SE": "Eksudat lunak"}
MODELS = {"yolo": "YOLOv8", "gdino": "Grounding DINO"}
PAGE, MARGIN = (1654, 2339), 120  # A4 pada 200 dpi
INK, MUTED, GREEN, AMBER, TINT = "#232323", "#5f6358", "#455a21", "#f9d490", "#f5f7ef"


def local_time(value) -> str:
    """Terima teks UTC dari SQLite atau detik epoch; hasilnya selalu WIB, apa pun zona waktu server."""
    if not value:
        return "—"
    moment = (datetime.fromtimestamp(value, timezone.utc) if isinstance(value, (int, float))
              else datetime.fromisoformat(value).replace(tzinfo=timezone.utc))
    return f"{moment.astimezone(WIB):%d-%m-%Y %H:%M} WIB"


def file_stem(case: dict) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", case["case_code"] or "").strip("-") or f"kasus-{case['id'][:8]}"


def case_data(case: dict) -> dict:
    prediction = cases.latest_prediction(case["id"])
    return {
        "case_code": case["case_code"], "eye": case["eye"], "note": case["note"], "status": case["status"],
        "uploaded_at_utc": case["uploaded_at"], "reviewed_at_utc": case["reviewed_at"],
        "image": {"width": case["width"], "height": case["height"]},
        "bbox_format": "x1, y1, x2, y2 dalam piksel citra asli",
        "annotations": cases.get_annotations(case["id"]),
        "initial_prediction": prediction and {
            "model": prediction["model"], "model_version": prediction["model_version"],
            "params": prediction["params"], "finished_at": local_time(prediction["finished_at"]),
            "detections": prediction["detections"],
        },
    }


def _font(size: int, weight: str = "Regular"):
    try:
        font = ImageFont.truetype(str(FONT), size)
        font.set_variation_by_name(weight)
        return font
    except OSError:  # FreeType tanpa dukungan woff2 atau variasi
        return ImageFont.load_default(size)


def _wrap(draw, text: str, font, width: int, max_lines: int) -> list[str]:
    lines = [""]
    for word in text.split():
        while draw.textlength(word, font=font) > width:  # kata lebih panjang dari baris
            cut = next(i for i in range(len(word), 0, -1) if i == 1 or draw.textlength(word[:i], font=font) <= width)
            lines += [word[:cut], ""]
            word = word[cut:]
        candidate = f"{lines[-1]} {word}".strip()
        if draw.textlength(candidate, font=font) <= width:
            lines[-1] = candidate
        else:
            lines.append(word)
    lines = [line for line in lines if line]
    return lines if len(lines) <= max_lines else lines[:max_lines - 1] + [lines[max_lines - 1] + " …"]


def case_pdf(case: dict) -> bytes:
    data = case_data(case)
    boxes, prediction = data["annotations"], data["initial_prediction"]
    page = Image.new("RGB", PAGE, "white")
    draw = ImageDraw.Draw(page)
    inner = PAGE[0] - 2 * MARGIN

    draw.rectangle((0, 0, PAGE[0], 250), fill=GREEN)
    draw.text((MARGIN, 62), "Fundus · Laporan hasil deteksi", font=_font(30, "Medium"), fill=AMBER)
    title = _font(62, "Bold")
    draw.text((MARGIN, 112), _wrap(draw, f"Kasus {case['case_code'] or '—'}", title, inner, 1)[0], font=title, fill="white")

    with Image.open(cases.UPLOAD_DIR / case["storage_name"]) as source:
        photo = source.convert("RGB")
    scale = min(inner / photo.width, 1050 / photo.height)
    size = (round(photo.width * scale), round(photo.height * scale))
    photo = photo.resize(size, Image.Resampling.LANCZOS)
    overlay = ImageDraw.Draw(photo)
    for item in boxes:
        x1, y1, x2, y2 = (value * scale for value in item["bbox"])
        overlay.rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), outline=COLORS[item["label"]], width=4)
    page.paste(photo, ((PAGE[0] - size[0]) // 2, 300))
    y = 300 + size[1] + 40

    counts = Counter(item["label"] for item in boxes)
    cell = (inner - 3 * 20) // 4
    for index, code in enumerate(cases.CLASS_CODES):
        x = MARGIN + index * (cell + 20)
        draw.rounded_rectangle((x, y, x + cell, y + 150), 18, fill=TINT)
        draw.rounded_rectangle((x + 22, y + 24, x + 92, y + 68), 8, fill=COLORS[code])
        draw.text((x + 57, y + 46), code, font=_font(26, "Bold"), fill=INK, anchor="mm")
        draw.text((x + cell - 22, y + 46), str(counts[code]), font=_font(46, "Bold"), fill=INK, anchor="rm")
        draw.text((x + 22, y + 92), NAMES[code], font=_font(27, "Medium"), fill=INK)
    y += 195

    initial = "Belum ada"
    if prediction:
        initial = f"{MODELS.get(prediction['model'], prediction['model'])} · {len(prediction['detections'])} kotak · {prediction['finished_at']}"
    facts = [("Status", cases.STATUS_LABELS.get(case["status"], case["status"])),
             ("Mata", cases.EYES.get(case["eye"], "Tidak diketahui")),
             ("Diunggah", local_time(case["uploaded_at"])), ("Ditinjau", local_time(case["reviewed_at"])),
             ("Kotak tersimpan", f"{len(boxes)} kotak"), ("Prediksi awal model", initial)]
    if case["note"]:
        facts.append(("Catatan", case["note"]))
    label, value = _font(28), _font(28, "SemiBold")
    for name, text in facts:
        draw.text((MARGIN, y), name, font=label, fill=MUTED)
        for line in _wrap(draw, text, value, inner - 380, 5):
            draw.text((MARGIN + 380, y), line, font=value, fill=INK)
            y += 40
        y += 12

    draw.line((MARGIN, PAGE[1] - 170, PAGE[0] - MARGIN, PAGE[1] - 170), fill="#d9ddcf", width=2)
    small = _font(24)
    draw.text((MARGIN, PAGE[1] - 145), "Bukan diagnosis. Hasil ini alat bantu dan harus dinilai oleh dokter.",
              font=_font(24, "SemiBold"), fill=INK)
    draw.text((MARGIN, PAGE[1] - 105), f"Dibuat {local_time(datetime.now(timezone.utc).timestamp())}", font=small, fill=MUTED)
    output = BytesIO()
    page.save(output, "PDF", resolution=200, quality=90, title=f"Laporan kasus {case['case_code']}")
    return output.getvalue()


def _csv_text(value) -> str:
    """Cegah Excel menjalankan isian yang diawali tanda rumus."""
    text = str(value or "")
    return "'" + text if text.lstrip()[:1] in ("=", "+", "-", "@") else text


def all_cases_zip(owner_id: int):
    """Berkas sementara berisi ringkasan.csv serta PDF dan JSON tiap kasus."""
    output = tempfile.TemporaryFile()
    table = StringIO()
    writer = csv.writer(table, delimiter=";")  # pemisah bawaan Excel berbahasa Indonesia
    writer.writerow(["Kode kasus", "Status", "Mata", "Diunggah", "Ditinjau", *cases.CLASS_CODES, "Total kotak", "Catatan", "Berkas"])
    try:
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for number, case in enumerate(cases.list_cases(owner_id), start=1):
                name = f"{number:03d}-{file_stem(case)}"
                data = case_data(case)
                counts = Counter(item["label"] for item in data["annotations"])
                archive.writestr(f"json/{name}.json", json.dumps(data, ensure_ascii=False, indent=2))
                try:
                    archive.writestr(f"laporan/{name}.pdf", case_pdf(case))
                    report = f"laporan/{name}.pdf"
                except FileNotFoundError:
                    report = "citra tidak ditemukan"
                writer.writerow([_csv_text(case["case_code"]), cases.STATUS_LABELS.get(case["status"], case["status"]),
                                 cases.EYES.get(case["eye"], ""), local_time(case["uploaded_at"]), local_time(case["reviewed_at"]),
                                 *(counts[code] for code in cases.CLASS_CODES), len(data["annotations"]),
                                 _csv_text(case["note"]), report])
            archive.writestr("ringkasan.csv", "\ufeff" + table.getvalue())
    except Exception:
        output.close()
        raise
    output.seek(0)
    return output
