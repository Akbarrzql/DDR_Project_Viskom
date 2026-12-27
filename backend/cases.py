"""Kasus dokter: citra, metadata tanpa identitas, dan kotak tinjauan.

Setiap fungsi baca/tulis kasus menerima `owner_id` dan menyaringnya di query (PRD v2 §8), sehingga
dokter A tidak pernah bisa membuka kasus dokter B, sekalipun menebak id kasusnya.
"""
import json
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps

from backend import db

DATA_DIR = db.DATA_DIR
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = db.DB_PATH
MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_FORMATS = {"JPEG": (".jpg", "image/jpeg"), "PNG": (".png", "image/png")}
CLASS_CODES = ("MA", "HE", "EX", "SE")
MAX_ANNOTATIONS = 1000
EYES = {"right": "Kanan", "left": "Kiri", "unknown": "Tidak diketahui"}
STATUS_LABELS = {
    "pending": "Belum dianalisis",
    "draft": "Draf",
    "reviewed": "Sudah ditinjau",
    "failed": "Deteksi gagal",
}
CASE_SELECT = """
    SELECT cases.*,
           (SELECT COUNT(*) FROM annotations WHERE annotations.case_id = cases.id) AS annotation_count
    FROM cases
"""


class InvalidImage(ValueError):
    pass


def init_db() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with db.connect(write=True) as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS cases (
                id TEXT PRIMARY KEY,
                original_name TEXT NOT NULL,
                storage_name TEXT NOT NULL UNIQUE,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS annotations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
                class_code TEXT NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS annotations_case ON annotations(case_id)")
        # Kolom v2. Kasus lama tanpa pemilik tidak terlihat siapa pun sampai diberikan ke satu dokter
        # dengan `python -m backend.admin assign-cases EMAIL`.
        for column, definition in (
            ("owner_id", "INTEGER REFERENCES users(id)"),
            ("case_code", "TEXT NOT NULL DEFAULT ''"),
            ("eye", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("note", "TEXT NOT NULL DEFAULT ''"),
            ("reviewed_at", "TEXT"),
            ("source_job_id", "TEXT"),
        ):
            if not db.has_column(c, "cases", column):
                c.execute(f"ALTER TABLE cases ADD COLUMN {column} {definition}")
        c.execute("CREATE INDEX IF NOT EXISTS cases_owner ON cases(owner_id, uploaded_at)")


def clean_image(content: bytes) -> tuple[bytes, str, int, int]:
    """Validasi citra dari isinya (bukan ekstensi), tegakkan orientasi EXIF, lalu simpan ulang tanpa
    metadata EXIF (lokasi, tanggal, perangkat). Kembalikan (bytes bersih, akhiran, lebar, tinggi)."""
    if len(content) > MAX_IMAGE_BYTES:
        raise InvalidImage("Ukuran file maksimal 10 MB.")
    try:
        with Image.open(BytesIO(content)) as image:
            # MPO = JPEG dari kamera dengan gambar tambahan (pratinjau/stereo); hanya gambar pertama dipakai.
            image_format = "JPEG" if image.format == "MPO" else image.format
            if image_format not in IMAGE_FORMATS:
                raise InvalidImage("Pilih citra JPG atau PNG.")
            if not all(200 <= side <= 6000 for side in image.size):
                raise InvalidImage("Setiap sisi citra harus berukuran 200–6.000 piksel.")
            if image.format != "MPO" and getattr(image, "is_animated", False):
                raise InvalidImage("Pilih satu citra JPG atau PNG tanpa animasi.")
            image.load()
            icc = image.info.get("icc_profile")
            rotated = image.getexif().get(274, 1) in range(2, 9)
            output_image = ImageOps.exif_transpose(image) if rotated else image
            with BytesIO() as output:
                if image_format == "JPEG":
                    # "keep" memakai tabel kuantisasi asli sehingga kualitas citra tidak turun.
                    quality = "keep" if image.format == "JPEG" and not rotated and output_image.mode in ("L", "RGB") else 95
                    if output_image.mode not in ("L", "RGB"):
                        output_image = output_image.convert("RGB")
                    # Tanpa argumen exif, EXIF tidak ditulis ulang; comment="" membuang komentar JPEG
                    # (kamera fundus kadang menulis ID pasien di sana).
                    output_image.save(output, format="JPEG", quality=quality, icc_profile=icc, comment="")
                else:
                    output_image.save(output, format="PNG", icc_profile=icc)
                cleaned = output.getvalue()
            width, height = output_image.size
    except InvalidImage:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidImage("File tidak dapat dibaca sebagai citra JPG atau PNG.") from error
    return cleaned, IMAGE_FORMATS[image_format][0], width, height


def get_case(case_id: str, owner_id: int) -> dict | None:
    with db.connect() as c:
        row = c.execute(CASE_SELECT + " WHERE cases.id = ? AND cases.owner_id = ?", (case_id, owner_id)).fetchone()
    return dict(row) if row is not None else None


def list_cases(owner_id: int, limit: int | None = None, offset: int = 0) -> list[dict]:
    query = CASE_SELECT + " WHERE cases.owner_id = ? ORDER BY uploaded_at DESC, cases.rowid DESC"
    params: tuple = (owner_id,)
    if limit:
        query += " LIMIT ? OFFSET ?"
        params += (limit, offset)
    with db.connect() as c:
        return [dict(row) for row in c.execute(query, params).fetchall()]


def status_counts(owner_id: int) -> dict:
    with db.connect() as c:
        rows = c.execute("SELECT status, COUNT(*) FROM cases WHERE owner_id = ? GROUP BY status", (owner_id,))
        return {row[0]: row[1] for row in rows}


def thumbnail(path: Path, size: tuple[int, int] = (240, 180)) -> bytes:
    """Gambar kecil untuk daftar. Dibuat saat diminta supaya tidak ada salinan citra pasien yang tertinggal."""
    with Image.open(path) as image, BytesIO() as output:
        image.draft("RGB", size)  # JPEG besar dibaca langsung dalam ukuran kecil
        image.thumbnail(size)
        image.convert("RGB").save(output, "JPEG", quality=82)
        return output.getvalue()


def validate_metadata(case_code: str, eye: str, note: str) -> tuple[str, str, str]:
    case_code, note = case_code.strip(), note.strip()
    if not case_code or len(case_code) > 32:
        raise InvalidImage("Isi kode kasus (maksimal 32 karakter), misalnya RS-0012.")
    if eye not in EYES:
        raise InvalidImage("Pilih mata kanan, kiri, atau tidak diketahui.")
    if len(note) > 500:
        raise InvalidImage("Catatan maksimal 500 karakter.")
    return case_code, eye, note


def save_case(owner_id: int, original_name: str, content: bytes, case_code: str, eye: str = "unknown",
              note: str = "") -> dict:
    case_code, eye, note = validate_metadata(case_code, eye, note)
    cleaned, suffix, width, height = clean_image(content)
    case_id = uuid4().hex
    storage_name = case_id + suffix  # nama acak; nama asli hanya disimpan sebagai teks
    target = UPLOAD_DIR / storage_name
    display_name = Path(original_name.replace("\\", "/")).name.strip()[:200] or "citra" + suffix
    with target.open("xb") as stream:
        try:
            stream.write(cleaned)
        except OSError:
            target.unlink(missing_ok=True)
            raise
    try:
        with db.connect(write=True) as c:
            c.execute("""INSERT INTO cases (id, original_name, storage_name, width, height, owner_id, case_code, eye, note)
                         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                      (case_id, display_name, storage_name, width, height, owner_id, case_code, eye, note))
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return get_case(case_id, owner_id)


def delete_case(case_id: str, owner_id: int) -> bool:
    """Hapus satu kasus milik dokter beserta berkas citranya. False jika tidak ada atau bukan miliknya."""
    with db.connect(write=True) as c:
        row = c.execute("DELETE FROM cases WHERE id = ? AND owner_id = ? RETURNING storage_name",
                        (case_id, owner_id)).fetchone()
        if row is not None:
            c.execute("DELETE FROM annotations WHERE case_id = ?", (case_id,))
            c.execute("DELETE FROM detection_jobs WHERE case_id = ?", (case_id,))
    if row is None:
        return False
    (UPLOAD_DIR / row[0]).unlink(missing_ok=True)
    return True


def get_annotations(case_id: str) -> list[dict]:
    """Dipanggil hanya setelah get_case(case_id, owner_id) memastikan kepemilikan."""
    with db.connect() as c:
        rows = c.execute(
            "SELECT class_code, x1, y1, x2, y2 FROM annotations WHERE case_id = ? ORDER BY id", (case_id,)
        ).fetchall()
    return [{"label": label, "bbox": [x1, y1, x2, y2]} for label, x1, y1, x2, y2 in rows]


def replace_annotations(case_id: str, owner_id: int, items: list[dict], source_job_id: str | None = None) -> list[dict]:
    """Ganti seluruh kotak tinjauan satu kasus (satu transaksi). Kasus kembali berstatus draf."""
    with db.connect(write=True) as c:
        owned = c.execute("UPDATE cases SET status = 'draft', reviewed_at = NULL, "
                          "source_job_id = COALESCE(?, source_job_id) WHERE id = ? AND owner_id = ?",
                          (source_job_id, case_id, owner_id))
        if not owned.rowcount:
            raise LookupError(case_id)
        c.execute("DELETE FROM annotations WHERE case_id = ?", (case_id,))
        c.executemany(
            "INSERT INTO annotations (case_id, class_code, x1, y1, x2, y2) VALUES (?, ?, ?, ?, ?, ?)",
            [(case_id, item["label"], *item["bbox"]) for item in items],
        )
    return get_annotations(case_id)


def mark_reviewed(case_id: str, owner_id: int, reviewed: bool) -> bool:
    with db.connect(write=True) as c:
        result = c.execute(
            "UPDATE cases SET status = ?, reviewed_at = CASE WHEN ? THEN CURRENT_TIMESTAMP END "
            "WHERE id = ? AND owner_id = ?",
            ("reviewed" if reviewed else "draft", reviewed, case_id, owner_id))
    return bool(result.rowcount)


def set_status(case_id: str, owner_id: int, status: str) -> None:
    with db.connect(write=True) as c:
        c.execute("UPDATE cases SET status = ? WHERE id = ? AND owner_id = ?", (status, case_id, owner_id))


def assign_orphans(owner_id: int) -> int:
    with db.connect(write=True) as c:
        return c.execute("UPDATE cases SET owner_id = ? WHERE owner_id IS NULL", (owner_id,)).rowcount


def latest_prediction(case_id: str) -> dict | None:
    """Prediksi awal terakhir (DOK-04) untuk kasus yang kepemilikannya sudah dicek."""
    with db.connect() as c:
        row = c.execute("""SELECT id, model, model_version, params, finished_at, duration_ms, result FROM detection_jobs
                           WHERE case_id = ? AND status = 'done' ORDER BY finished_at DESC LIMIT 1""",
                        (case_id,)).fetchone()
    if not row:
        return None
    result = json.loads(row["result"] or "{}")
    return {"job_id": row["id"], "model": row["model"], "params": json.loads(row["params"] or "{}"),
            "finished_at": row["finished_at"], "duration_ms": row["duration_ms"],
            "model_version": row["model_version"], "detections": result.get("detections", []),
            "box_count": len(result.get("detections", []))}
