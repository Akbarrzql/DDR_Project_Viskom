"""Pasien dan kunjungan milik satu dokter.

Pasien dikenali lewat nama, nomor rekam medis, dan tahun lahir; NIK ditolak. Nama hanya tampil di halaman dokter
pemiliknya dan tidak ikut ke berkas ekspor. Satu kunjungan adalah satu tanggal, dengan paling banyak satu foto per mata. Seperti kasus, setiap fungsi menerima `owner_id`
dan menyaringnya di query, sehingga pasien dokter lain selalu dianggap tidak ada.
"""
import re
import sqlite3
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from uuid import uuid4

from backend import cases, db

WIB = timezone(timedelta(hours=7))
EYE_SLUGS = {"kanan": "right", "kiri": "left"}


class InvalidPatient(ValueError):
    pass


class Conflict(ValueError):
    """Nomor rekam medis sudah dipakai, atau pasien masih punya foto."""


def init_db() -> None:
    """Dipanggil cases.init_db sebelum kolom cases.patient_id dibuat."""
    with db.connect(write=True) as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                id TEXT PRIMARY KEY,
                owner_id INTEGER NOT NULL REFERENCES users(id),
                name TEXT NOT NULL DEFAULT '',
                rm TEXT NOT NULL,
                birth_year INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (owner_id, rm)
            )
        """)
        if not db.has_column(c, "patients", "name"):
            c.execute("ALTER TABLE patients ADD COLUMN name TEXT NOT NULL DEFAULT ''")


def today() -> date:
    return datetime.now(WIB).date()


def validate(name: str, rm: str, birth_year) -> tuple[str, str, int]:
    name = " ".join(str(name).split())
    if not 2 <= len(name) <= 80 or not re.search(r"[^\W\d_]", name) or not name.isprintable():
        raise InvalidPatient("Isi nama pasien (2 sampai 80 karakter).")
    if len(re.sub(r"\D", "", name)) >= 16:
        raise InvalidPatient("Jangan tulis NIK di nama pasien.")
    rm = " ".join(str(rm).split()).upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9 ./_-]{0,31}", rm) or not re.search(r"\d", rm):
        raise InvalidPatient("Isi nomor rekam medis dengan huruf dan angka (maksimal 32 karakter), misalnya RM-0012.")
    if re.fullmatch(r"\d{16}", re.sub(r"\D", "", rm)):
        raise InvalidPatient("Nomor ini tampak seperti NIK. Pakai nomor rekam medis.")
    text = str(birth_year).strip()
    if not re.fullmatch(r"[0-9]{4}", text) or not 1900 <= int(text) <= today().year:
        raise InvalidPatient(f"Isi tahun lahir antara 1900 dan {today().year}.")
    return name, rm, int(text)


def get(patient_id: str, owner_id: int) -> dict | None:
    with db.connect() as c:
        row = c.execute("SELECT * FROM patients WHERE id = ? AND owner_id = ?", (patient_id, owner_id)).fetchone()
    return dict(row) if row else None


def create(owner_id: int, name: str, rm: str, birth_year) -> dict:
    name, rm, birth_year = validate(name, rm, birth_year)
    patient_id = uuid4().hex
    try:
        with db.connect(write=True) as c:
            c.execute("INSERT INTO patients (id, owner_id, name, rm, birth_year) VALUES (?, ?, ?, ?, ?)",
                      (patient_id, owner_id, name, rm, birth_year))
    except sqlite3.IntegrityError as error:
        raise Conflict(f"{rm} sudah ada di daftar pasien Anda.") from error
    return get(patient_id, owner_id)


def update(patient_id: str, owner_id: int, name: str, rm: str, birth_year) -> dict | None:
    name, rm, birth_year = validate(name, rm, birth_year)
    try:
        with db.connect(write=True) as c:
            c.execute("UPDATE patients SET name = ?, rm = ?, birth_year = ? WHERE id = ? AND owner_id = ?",
                      (name, rm, birth_year, patient_id, owner_id))
    except sqlite3.IntegrityError as error:
        raise Conflict(f"{rm} sudah ada di daftar pasien Anda.") from error
    return get(patient_id, owner_id)


def delete(patient_id: str, owner_id: int, photos: int = 0) -> list[str]:
    """Hapus pasien beserta seluruh fotonya; hasilnya id foto yang ikut terhapus.

    `photos` adalah jumlah foto yang disetujui dokter saat konfirmasi. Kalau jumlahnya sudah berbeda, tidak ada yang
    dihapus, supaya foto tidak pernah ikut terhapus diam-diam."""
    with db.connect(write=True) as c:
        rows = c.execute("SELECT id, storage_name FROM cases WHERE patient_id = ? AND owner_id = ?", (patient_id, owner_id)).fetchall()
        if len(rows) != photos:
            raise Conflict(f"Pasien ini sekarang punya {len(rows)} foto. Muat ulang halaman, lalu coba lagi.")
        for row in rows:
            c.execute("DELETE FROM annotations WHERE case_id = ?", (row["id"],))
            c.execute("DELETE FROM detection_jobs WHERE case_id = ?", (row["id"],))
            c.execute("DELETE FROM cases WHERE id = ?", (row["id"],))
        c.execute("DELETE FROM patients WHERE id = ? AND owner_id = ?", (patient_id, owner_id))
    for row in rows:
        (cases.UPLOAD_DIR / row["storage_name"]).unlink(missing_ok=True)
    return [row["id"] for row in rows]


def _filter(owner_id: int, search: str, waiting: bool) -> tuple[str, tuple]:
    where, args = "patients.owner_id = ?", (owner_id,)
    if search:
        where += " AND (instr(patients.rm, ?) OR instr(upper(patients.name), ?))"
        args += (" ".join(search.split()).upper(),) * 2
    if waiting:
        where += " AND EXISTS (SELECT 1 FROM cases WHERE cases.patient_id = patients.id AND cases.status != 'reviewed')"
    return where, args


def count(owner_id: int, search: str = "", waiting: bool = False) -> int:
    where, args = _filter(owner_id, search, waiting)
    with db.connect() as c:
        return c.execute(f"SELECT COUNT(*) FROM patients WHERE {where}", args).fetchone()[0]


def list_page(owner_id: int, search: str = "", waiting: bool = False, limit: int = -1, offset: int = 0) -> list[dict]:
    """Kunjungan terbaru lebih dulu; pasien tanpa foto diurutkan menurut tanggal ditambahkan."""
    where, args = _filter(owner_id, search, waiting)
    with db.connect() as c:
        rows = c.execute(f"""
            SELECT patients.*, MAX(cases.visit_date) AS last_visit, COUNT(DISTINCT cases.visit_date) AS visits,
                   COUNT(cases.id) AS photos, COALESCE(SUM(cases.status != 'reviewed'), 0) AS waiting
            FROM patients LEFT JOIN cases ON cases.patient_id = patients.id
            WHERE {where} GROUP BY patients.id
            ORDER BY COALESCE(MAX(cases.visit_date), date(patients.created_at)) DESC, patients.created_at DESC, patients.rowid DESC
            LIMIT ? OFFSET ?""", (*args, limit, offset)).fetchall()
    return [dict(row) for row in rows]


def options(owner_id: int) -> list[dict]:
    """Semua pasien untuk kotak pilihan, urut nama supaya bisa dicari dengan mengetik."""
    with db.connect() as c:
        return [dict(row) for row in c.execute(
            "SELECT id, name, rm, birth_year FROM patients WHERE owner_id = ? ORDER BY name COLLATE NOCASE, rm", (owner_id,))]


def _gap(older: str, newer: str) -> str:
    days = (date.fromisoformat(newer) - date.fromisoformat(older)).days
    return f"{days} hari sebelumnya" if days < 60 else f"{round(days / 30.44)} bulan sebelumnya"


def visits(patient_id: str, owner_id: int) -> list[dict]:
    """Kunjungan terbaru lebih dulu: tanggal, jarak ke kunjungan sesudahnya, dan foto per mata."""
    result: list[dict] = []
    for case in cases.list_patient_cases(patient_id, owner_id):
        if not result or result[-1]["date"] != case["visit_date"]:
            note = _gap(case["visit_date"], result[-1]["date"]) if result else "Kunjungan terakhir"
            result.append({"date": case["visit_date"], "note": note, "photos": {}})
        case["counts"] = Counter(item["label"] for item in cases.get_annotations(case["id"]))
        result[-1]["photos"][case["eye"]] = case
    return result


def comparison(patient_id: str, owner_id: int, eye: str | None = None, older: str = "", newer: str = "") -> dict:
    """Dua foto mata yang sama dari dua tanggal, beserta jumlah kotak per jenis lesi.

    Pilihan yang tidak sah diganti dengan bawaan (dua kunjungan terbaru), bukan ditolak, supaya alamat
    lama tetap terbuka setelah sebuah foto dihapus.
    """
    everything = cases.list_patient_cases(patient_id, owner_id)
    by_eye = {code: {case["visit_date"]: case for case in everything if case["eye"] == code}
              for code in EYE_SLUGS.values()}
    if eye not in by_eye:
        eye = next((code for code, photos in by_eye.items() if len(photos) > 1), "right")
    photos = by_eye[eye]
    dates = sorted(photos)
    result = {"eye": eye, "dates": dates, "ready": len(dates) > 1}
    if not result["ready"]:
        return result
    if newer not in dates[1:]:
        newer = dates[-1]
    if older not in dates or older >= newer:
        older = dates[dates.index(newer) - 1]
    sides = []
    for day in (older, newer):
        case = photos[day]
        boxes = cases.get_annotations(case["id"])
        counts = Counter(item["label"] for item in boxes)
        searched = cases.searched_classes(case["id"])
        case["boxes"] = boxes
        # None = tidak diketahui: foto belum punya hasil, atau jenis lesi itu tidak pernah dicari.
        case["counts"] = {code: counts[code] if case["has_result"] and (counts[code] or code in searched) else None
                          for code in cases.CLASS_CODES}
        sides.append(case)
    rows = []
    for code in cases.CLASS_CODES:
        a, b = (side["counts"][code] for side in sides)
        rows.append({"code": code, "older": a, "newer": b, "delta": None if a is None or b is None else b - a})
    return {**result, "older": sides[0], "newer": sides[1], "rows": rows,
            "older_dates": [day for day in dates if day < newer], "newer_dates": [day for day in dates if day > older]}
