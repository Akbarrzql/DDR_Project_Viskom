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

from fpdf import FPDF
from PIL import Image

from backend import cases, ui

WIB = timezone(timedelta(hours=7))
FONTS = Path(__file__).resolve().parents[1] / "frontend" / "static" / "fonts"
COLORS = {"MA": "#ff7189", "HE": "#ff9957", "EX": "#f5da73", "SE": "#83e1ea"}
NAMES = {"MA": "Mikroaneurisma", "HE": "Perdarahan", "EX": "Eksudat keras", "SE": "Eksudat lunak"}
MODELS = {"yolo": "YOLOv8", "gdino": "Grounding DINO"}
INK, MUTED, NAVY, BLUE, RULE = "#333333", "#6b7080", "#1c2674", "#173b9f", "#d5dbe8"
MARGIN, INNER = 18, 174  # milimeter, kertas A4


def local_time(value) -> str:
    """Terima teks UTC dari SQLite atau detik epoch; hasilnya selalu WIB, apa pun zona waktu server."""
    if not value:
        return "—"
    moment = (datetime.fromtimestamp(value, timezone.utc) if isinstance(value, (int, float))
              else datetime.fromisoformat(value).replace(tzinfo=timezone.utc))
    return f"{moment.astimezone(WIB):%d-%m-%Y %H:%M} WIB"


def file_stem(case: dict) -> str:
    name = case["patient_rm"] or case["case_code"] or ""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or f"kasus-{case['id'][:8]}"
    # Satu pasien punya banyak foto: tanggal dan mata membuat nama berkasnya tidak saling menimpa.
    return f"{stem}-{case['visit_date']}-{cases.EYES[case['eye']].lower()}" if case["patient_id"] else stem


def case_data(case: dict) -> dict:
    # Nama pasien sengaja tidak ikut: berkas unduhan mudah berpindah tangan, nomor rekam medis sudah cukup.
    prediction = cases.latest_prediction(case["id"])
    return {
        "patient": {"rm": case["patient_rm"], "birth_year": case["patient_birth_year"]} if case["patient_id"] else None,
        "visit_date": case["visit_date"], "case_code": case["case_code"], "eye": case["eye"], "note": case["note"], "status": case["status"],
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


class Report(FPDF):
    """Halaman A4 dengan teks asli dan garis vektor, seluruhnya memakai font logo Fundus."""

    def __init__(self):
        super().__init__(format="A4")
        self.set_auto_page_break(False)
        self.set_margin(MARGIN)
        self.c_margin = 0  # teks rata dengan garis dan foto
        self.add_font("Museo", "", FONTS / "MuseoModerno-Regular.ttf")
        self.add_font("Museo", "B", FONTS / "MuseoModerno-SemiBold.ttf")

    def put(self, x, y, text, size=8, bold=False, color=INK, width=0, align="L"):
        self.set_font("Museo", "B" if bold else "", size)
        self.set_text_color(color)
        self.set_xy(x, y)
        self.cell(width, 4, text, align=align)

    def heading(self, x, y, text, width):
        self.put(x, y, text, 9, True, BLUE)
        self.rule(x, y + 5.5, width)

    def rule(self, x, y, width, color=RULE, thickness=0.2):
        self.set_draw_color(color)
        self.set_line_width(thickness)
        self.line(x, y, x + width, y)

    def lines(self, text, width, max_lines, size=8):
        self.set_font("Museo", "", size)
        rows = self.multi_cell(width, 4.4, text, dry_run=True, output="LINES")
        return rows if len(rows) <= max_lines else rows[:max_lines - 1] + [rows[max_lines - 1] + " …"]


def _subject(case: dict) -> str:
    # Judul berkas memakai nomor rekam medis, bukan nama: sama dengan isi laporannya.
    return f"Pasien {case['patient_rm']}" if case["patient_id"] else f"Kasus {case['case_code'] or case['id'][:8]}"


def report_pdf(items: list[dict]) -> bytes:
    """Satu halaman per foto, misalnya mata kanan dan kiri dari kunjungan yang sama."""
    pdf = Report()
    pdf.set_title(f"Laporan hasil deteksi · {_subject(items[0])}")
    pdf.set_creator("Fundus")
    pdf.set_lang("id")
    for number, case in enumerate(items, start=1):
        _case_page(pdf, case, f" · Halaman {number} dari {len(items)}" if len(items) > 1 else "")
    return bytes(pdf.output())


def _case_page(pdf: Report, case: dict, page_label: str) -> None:
    data = case_data(case)
    boxes, prediction = data["annotations"], data["initial_prediction"]
    pdf.add_page()

    pdf.put(MARGIN, 16, "Fundus", 17, True, NAVY)
    pdf.put(MARGIN, 14.5, "Laporan hasil deteksi", 9, True, INK, INNER, "R")
    pdf.put(MARGIN, 19, f"Dibuat {local_time(datetime.now(timezone.utc).timestamp())}", 7, False, MUTED, INNER, "R")
    pdf.rule(MARGIN, 26, INNER, NAVY, 0.5)

    facts = ([("No. rekam medis", case["patient_rm"]), ("Tahun lahir", str(case["patient_birth_year"])),
              ("Tanggal kunjungan", ui.visit_date(case["visit_date"]))] if case["patient_id"]
             else [("Kode kasus", case["case_code"] or "—")])
    facts += [("Mata", cases.EYES.get(case["eye"], "Tidak diketahui")),
              ("Status", cases.STATUS_LABELS.get(case["status"], case["status"])),
              ("Ditinjau", local_time(case["reviewed_at"]))]
    y, column = 32, INNER / 3
    for index, (name, text) in enumerate(facts):
        x, top = MARGIN + index % 3 * column, y + index // 3 * 11
        pdf.put(x, top, name, 7, False, MUTED)
        pdf.put(x, top + 4, pdf.lines(text or "—", column - 4, 1, 9)[0], 9, True)
    y += (len(facts) + 2) // 3 * 11 + 4

    # Foto di kiri, jumlah tiap tanda di kanan.
    side, gap = 54, 8
    room = INNER - side - gap
    pdf.heading(MARGIN, y, "Foto retina", room)
    pdf.heading(MARGIN + room + gap, y, "Tanda yang ditandai", side)
    y += 9
    with Image.open(cases.UPLOAD_DIR / case["storage_name"]) as source:
        photo = source.convert("RGB")
    scale = min(room / photo.width, 130 / photo.height)
    width, height = photo.width * scale, photo.height * scale
    left = MARGIN + (room - width) / 2
    photo.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    packed = BytesIO()
    photo.save(packed, "JPEG", quality=90)
    pdf.image(packed, left, y, width, height)
    pdf.set_line_width(0.35)
    for item in boxes:
        x1, y1, x2, y2 = (value * scale for value in item["bbox"])
        pdf.set_draw_color(COLORS[item["label"]])
        pdf.rect(left + x1 - 0.2, y + y1 - 0.2, x2 - x1 + 0.4, y2 - y1 + 0.4)

    counts = Counter(item["label"] for item in boxes)
    x, row = MARGIN + room + gap, y
    for code in cases.CLASS_CODES:
        pdf.set_fill_color(COLORS[code])
        pdf.rect(x, row, 8, 5, style="F", round_corners=True, corner_radius=1)
        pdf.put(x, row + 0.5, code, 7, True, INK, 8, "C")
        pdf.put(x + 10.5, row + 0.5, NAMES[code])
        pdf.put(x, row + 0.5, str(counts[code]), 9, True, INK, side, "R")
        pdf.rule(x, row + 7.5, side)
        row += 10
    pdf.put(x, row, "Jumlah kotak", 8, True)
    pdf.put(x, row, str(len(boxes)), 9, True, BLUE, side, "R")
    y = max(y + height, row + 5) + 8

    initial = "Belum ada"
    if prediction:
        initial = f"{MODELS.get(prediction['model'], prediction['model'])}, {len(prediction['detections'])} kotak, {prediction['finished_at']}"
    pdf.heading(MARGIN, y, "Rincian", INNER)
    y += 8
    for name, text in [("Foto diunggah", local_time(case["uploaded_at"])), ("Deteksi awal", initial),
                       *([("Catatan", case["note"])] if case["note"] else [])]:
        pdf.put(MARGIN, y, name, 8, False, MUTED)
        for line in pdf.lines(text, INNER - 38, int((276 - y) / 4.4)):
            pdf.put(MARGIN + 38, y, line)
            y += 4.4
        y += 1.8

    pdf.rule(MARGIN, 279, INNER)
    pdf.put(MARGIN, 281, "Bukan diagnosis. Hasil ini alat bantu dan harus dinilai oleh dokter.", 7, True)
    pdf.put(MARGIN, 281, _subject(case) + page_label, 7, False, MUTED, INNER, "R")


def _csv_text(value) -> str:
    """Cegah Excel menjalankan isian yang diawali tanda rumus."""
    text = str(value or "")
    return "'" + text if text.lstrip()[:1] in ("=", "+", "-", "@") else text


def all_cases_zip(owner_id: int):
    """Berkas sementara berisi ringkasan.csv serta PDF dan JSON tiap kasus."""
    output = tempfile.TemporaryFile()
    table = StringIO()
    writer = csv.writer(table, delimiter=";")  # pemisah bawaan Excel berbahasa Indonesia
    writer.writerow(["Pasien", "Tahun lahir", "Tanggal kunjungan", "Kode kasus", "Status", "Mata", "Diunggah", "Ditinjau", *cases.CLASS_CODES, "Total kotak", "Catatan", "Berkas"])
    try:
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for number, case in enumerate(cases.list_cases(owner_id), start=1):
                name = f"{number:03d}-{file_stem(case)}"
                data = case_data(case)
                counts = Counter(item["label"] for item in data["annotations"])
                archive.writestr(f"json/{name}.json", json.dumps(data, ensure_ascii=False, indent=2))
                try:
                    archive.writestr(f"laporan/{name}.pdf", report_pdf([case]))
                    report = f"laporan/{name}.pdf"
                except FileNotFoundError:
                    report = "citra tidak ditemukan"
                writer.writerow([_csv_text(case["patient_rm"]), case["patient_birth_year"] or "", case["visit_date"] or "",
                                 _csv_text(case["case_code"]), cases.STATUS_LABELS.get(case["status"], case["status"]),
                                 cases.EYES.get(case["eye"], ""), local_time(case["uploaded_at"]), local_time(case["reviewed_at"]),
                                 *(counts[code] for code in cases.CLASS_CODES), len(data["annotations"]),
                                 _csv_text(case["note"]), report])
            archive.writestr("ringkasan.csv", "\ufeff" + table.getvalue())
    except Exception:
        output.close()
        raise
    output.seek(0)
    return output
