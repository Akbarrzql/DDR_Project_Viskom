import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed" / "web-demo"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "cases.sqlite3"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
IMAGE_FORMATS = {"JPEG": (".jpg", "image/jpeg"), "PNG": (".png", "image/png")}
CLASS_CODES = ("MA", "HE", "EX", "SE")
MAX_ANNOTATIONS = 1000
CASE_SELECT = """
    SELECT cases.*,
           (SELECT COUNT(*) FROM annotations WHERE annotations.case_id = cases.id) AS annotation_count
    FROM cases
"""


class InvalidImage(ValueError):
    pass


def init_db() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(DB_PATH)) as connection:
        connection.execute("""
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
        connection.execute("""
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
        connection.execute("CREATE INDEX IF NOT EXISTS annotations_case ON annotations(case_id)")
        connection.commit()


def get_case(case_id: str) -> dict | None:
    with closing(sqlite3.connect(DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(CASE_SELECT + " WHERE cases.id = ?", (case_id,)).fetchone()
    return dict(row) if row is not None else None


def list_cases() -> list[dict]:
    with closing(sqlite3.connect(DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(CASE_SELECT + " ORDER BY uploaded_at DESC, cases.rowid DESC").fetchall()
    return [dict(row) for row in rows]


def save_case(original_name: str, content: bytes) -> dict:
    if len(content) > MAX_IMAGE_BYTES:
        raise InvalidImage("Ukuran file maksimal 20 MB.")

    try:
        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            if image_format not in IMAGE_FORMATS:
                raise InvalidImage("Pilih citra JPG atau PNG.")
            if not all(200 <= side <= 6000 for side in image.size):
                raise InvalidImage("Setiap sisi citra harus berukuran 200–6.000 piksel.")
            if getattr(image, "is_animated", False):
                raise InvalidImage("Pilih satu citra JPG atau PNG tanpa animasi.")

            image.load()
            width, height = image.size
            if image.getexif().get(274, 1) in range(2, 9):
                upright = ImageOps.exif_transpose(image)
                width, height = upright.size
                with BytesIO() as output:
                    upright.save(output, format=image_format)
                    content = output.getvalue()
    except InvalidImage:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidImage("File tidak dapat dibaca sebagai citra JPG atau PNG.") from error

    case_id = uuid4().hex
    suffix, _media_type = IMAGE_FORMATS[image_format]
    storage_name = case_id + suffix
    target = UPLOAD_DIR / storage_name
    display_name = Path(original_name.replace("\\", "/")).name.strip() or "citra" + suffix

    with target.open("xb") as stream:
        try:
            stream.write(content)
        except OSError:
            target.unlink(missing_ok=True)
            raise

    try:
        with closing(sqlite3.connect(DB_PATH)) as connection, connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                """INSERT INTO cases (id, original_name, storage_name, width, height)
                   VALUES (?, ?, ?, ?, ?) RETURNING *""",
                (case_id, display_name, storage_name, width, height),
            ).fetchone()
    except sqlite3.Error:
        target.unlink(missing_ok=True)
        raise

    return dict(row)


def delete_case(case_id: str) -> bool:
    """Hapus satu unggahan dari riwayat beserta berkas citranya. False jika id tidak ada."""
    with closing(sqlite3.connect(DB_PATH)) as connection, connection:
        connection.execute("DELETE FROM annotations WHERE case_id = ?", (case_id,))
        row = connection.execute(
            "DELETE FROM cases WHERE id = ? RETURNING storage_name", (case_id,)
        ).fetchone()
    if row is None:
        return False
    (UPLOAD_DIR / row[0]).unlink(missing_ok=True)
    return True


def get_annotations(case_id: str) -> list[dict]:
    with closing(sqlite3.connect(DB_PATH)) as connection:
        rows = connection.execute(
            "SELECT class_code, x1, y1, x2, y2 FROM annotations WHERE case_id = ? ORDER BY id",
            (case_id,),
        ).fetchall()
    return [{"label": label, "bbox": [x1, y1, x2, y2]} for label, x1, y1, x2, y2 in rows]


def replace_annotations(case_id: str, items: list[dict]) -> list[dict]:
    """Ganti seluruh kotak anotasi satu citra dengan hasil edit terbaru (satu transaksi)."""
    with closing(sqlite3.connect(DB_PATH)) as connection, connection:
        connection.execute("DELETE FROM annotations WHERE case_id = ?", (case_id,))
        connection.executemany(
            "INSERT INTO annotations (case_id, class_code, x1, y1, x2, y2) VALUES (?, ?, ?, ?, ?, ?)",
            [(case_id, item["label"], *item["bbox"]) for item in items],
        )
    return get_annotations(case_id)
