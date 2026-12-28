"""Konsultasi antar dokter: satu dokter meminta pendapat rekannya tentang satu foto retina.

Dua peran tersimpan sebagai teks: `asker` (pemilik foto) dan `peer` (rekan yang diminta). Rekan hanya melihat foto
yang dibagikan, dan hanya selama permintaannya menunggu jawaban atau konsultasinya berjalan. Konsultasi terhapus
bersama foto pembukanya. Setiap fungsi menerima id pengguna, sehingga konsultasi orang lain selalu tidak ditemukan.
"""
import time
from collections import Counter
from uuid import uuid4

from backend import auth, cases, db

MAX_QUESTION, MAX_MESSAGE, MAX_SUMMARY = 500, 1000, 1000
STATUS_LABELS = {"pending": "Menunggu jawaban", "active": "Berjalan", "closed": "Selesai", "declined": "Ditolak",
                 "cancelled": "Dibatalkan"}
SHARED_WITH_PEER = ("pending", "active")
OPEN_LOG_SECONDS = 3600  # membuka foto yang sama dicatat paling sering sekali per jam


class InvalidConsult(ValueError):
    """Isian ditolak. Pesannya ditampilkan apa adanya."""


class Conflict(ValueError):
    """Keadaannya sudah berubah, misalnya konsultasi sudah ditutup."""


def init_db() -> None:
    with db.connect(write=True) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS consultations (
            id TEXT PRIMARY KEY,
            asker_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            peer_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
            peer_name TEXT NOT NULL,
            case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
            show_name INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK (status IN ('pending', 'active', 'closed', 'declined', 'cancelled')),
            summary TEXT NOT NULL DEFAULT '',
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            closed_at INTEGER,
            asker_seen INTEGER NOT NULL DEFAULT 0,
            peer_seen INTEGER NOT NULL DEFAULT 0
        )""")
        # case_id di pesan sengaja tanpa kunci asing: bila foto tambahan dihapus, pesannya tetap ada tanpa foto.
        c.execute("""CREATE TABLE IF NOT EXISTS consult_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            consultation_id TEXT NOT NULL REFERENCES consultations(id) ON DELETE CASCADE,
            sender TEXT NOT NULL CHECK (sender IN ('asker', 'peer')),
            kind TEXT NOT NULL CHECK (kind IN ('text', 'accepted', 'declined', 'closed')),
            body TEXT NOT NULL DEFAULT '',
            case_id TEXT,
            created_at INTEGER NOT NULL,
            peer_opened_at INTEGER
        )""")
        c.execute("CREATE INDEX IF NOT EXISTS consult_messages_thread ON consult_messages(consultation_id, id)")
        c.execute("CREATE INDEX IF NOT EXISTS consultations_asker ON consultations(asker_id, updated_at)")
        c.execute("CREATE INDEX IF NOT EXISTS consultations_peer ON consultations(peer_id, updated_at)")
        c.execute("CREATE INDEX IF NOT EXISTS consultations_case ON consultations(case_id)")


# --- Rekan dokter ----------------------------------------------------------------------------

def _peer_filter(user_id: int, search: str) -> tuple[str, list]:
    clauses, args = ["role = 'doctor'", "status = 'active'", "id != ?"], [user_id]
    # "dr." hanya ditambahkan saat tampil, jadi tidak ikut dicari.
    for word in [w for w in search.lower().split() if w not in ("dr", "dr.", "dokter")][:8]:
        like = "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        clauses.append("(lower(full_name) LIKE ? ESCAPE '\\' OR lower(specialty) LIKE ? ESCAPE '\\' "
                       "OR lower(institution) LIKE ? ESCAPE '\\')")
        args += [like] * 3
    return " AND ".join(clauses), args


def count_peers(user_id: int, search: str = "") -> int:
    where, args = _peer_filter(user_id, search)
    with db.connect() as c:
        return c.execute(f"SELECT COUNT(*) FROM users WHERE {where}", args).fetchone()[0]


def list_peers(user_id: int, search: str = "", limit: int = -1, offset: int = 0) -> list[dict]:
    """Rekan yang bisa dimintai pendapat; yang sedang menerima konsultasi lebih dulu. Email tidak ikut."""
    where, args = _peer_filter(user_id, search)
    with db.connect() as c:
        return [_person(row) for row in c.execute(
            f"SELECT id, full_name, specialty, institution, accepts_consults, status FROM users WHERE {where} "
            "ORDER BY accepts_consults DESC, "
            "CASE WHEN full_name LIKE 'dr. %' THEN substr(full_name, 5) ELSE full_name END COLLATE NOCASE, id LIMIT ? OFFSET ?", (*args, limit, offset))]


def get_peer(user_id: int, peer_id: int) -> dict | None:
    with db.connect() as c:
        row = c.execute("SELECT id, full_name, specialty, institution, accepts_consults, status FROM users "
                        "WHERE id = ? AND id != ? AND role = 'doctor' AND status = 'active'", (peer_id, user_id)).fetchone()
    return _person(row) if row else None


def _person(row) -> dict:
    return {"id": row["id"], "name": auth.doctor_name(row["full_name"]), "active": row["status"] == "active",
            "field": " · ".join(text for text in (row["specialty"], row["institution"]) if text) or "Dokter",
            "available": bool(row["accepts_consults"])}


def set_available(user_id: int, available: bool) -> None:
    with db.connect(write=True) as c:
        c.execute("UPDATE users SET accepts_consults = ? WHERE id = ? AND role = 'doctor'", (int(available), user_id))


# --- Membaca ---------------------------------------------------------------------------------

_UNREAD = """(SELECT COUNT(*) FROM consult_messages AS m WHERE m.consultation_id = k.id
    AND ((k.asker_id = :me AND m.sender = 'peer' AND m.id > k.asker_seen)
      OR (k.peer_id = :me AND m.sender = 'asker' AND m.id > k.peer_seen)))"""
_SELECT = f"""
    SELECT k.*, {_UNREAD} AS unread,
           a.full_name AS a_name, a.specialty AS a_specialty, a.institution AS a_institution,
           a.accepts_consults AS a_accepts, a.status AS a_status,
           p.full_name AS p_name, p.specialty AS p_specialty, p.institution AS p_institution,
           p.accepts_consults AS p_accepts, p.status AS p_status,
           last.body AS last_body, last.kind AS last_kind, last.sender AS last_sender
    FROM consultations AS k JOIN users AS a ON a.id = k.asker_id LEFT JOIN users AS p ON p.id = k.peer_id
    LEFT JOIN consult_messages AS last ON last.id =
        (SELECT MAX(id) FROM consult_messages WHERE consultation_id = k.id)
"""
# Permintaan yang masuk tampil di bagiannya sendiri; yang dibatalkan peminta sebelum dijawab tidak perlu dilihat rekan.
_TABS = {
    "berjalan": "((k.asker_id = :me AND k.status IN ('pending', 'active')) OR (k.peer_id = :me AND k.status = 'active'))",
    "selesai": "((k.asker_id = :me AND k.status IN ('closed', 'declined', 'cancelled')) "
               "OR (k.peer_id = :me AND k.status IN ('closed', 'declined')))",
}


def _view(row, user_id: int) -> dict:
    role = "asker" if row["asker_id"] == user_id else "peer"
    side = "p" if role == "asker" else "a"
    known = role == "peer" or row["peer_id"] is not None
    other = _person({"id": row["peer_id" if role == "asker" else "asker_id"], "full_name": row[f"{side}_name"],
                     "specialty": row[f"{side}_specialty"], "institution": row[f"{side}_institution"],
                     "accepts_consults": row[f"{side}_accepts"], "status": row[f"{side}_status"]}) if known else {
        "id": None, "name": auth.doctor_name(row["peer_name"]), "active": False, "field": "Akun sudah dihapus", "available": False}
    return {"id": row["id"], "role": role, "other": other, "status": row["status"],
            "status_label": STATUS_LABELS[row["status"]], "case_id": row["case_id"], "asker_id": row["asker_id"],
            "show_name": bool(row["show_name"]), "summary": row["summary"] if role == "asker" else "",
            "created_at": row["created_at"], "updated_at": row["updated_at"], "closed_at": row["closed_at"],
            "unread": row["unread"], "last": _last_line(row, role), "question": row["last_body"],
            "url": f'/dokter/konsultasi/{row["id"]}'}


def _last_line(row, role: str) -> str:
    mine = row["last_sender"] == role
    if row["last_kind"] == "accepted":
        return "Anda menerima konsultasi ini." if mine else "Menerima permintaan Anda."
    if row["last_kind"] == "declined":
        return "Anda menolak permintaan ini." if mine else "Belum bisa menerima permintaan Anda."
    if row["last_kind"] == "closed":
        return "Konsultasi selesai."
    return ("Anda: " if mine else "") + (row["last_body"] or "Membagikan foto")


def get(consult_id: str, user_id: int) -> dict | None:
    with db.connect() as c:
        row = c.execute(_SELECT + " WHERE k.id = :id AND (k.asker_id = :me OR (k.peer_id = :me AND k.status != 'cancelled'))",
                        {"id": consult_id, "me": user_id}).fetchone()
    return _view(row, user_id) if row else None


def count(user_id: int, tab: str) -> int:
    with db.connect() as c:
        return c.execute(f"SELECT COUNT(*) FROM consultations AS k WHERE {_TABS[tab]}", {"me": user_id}).fetchone()[0]


def list_page(user_id: int, tab: str, limit: int, offset: int = 0) -> list[dict]:
    with db.connect() as c:
        rows = c.execute(f"{_SELECT} WHERE {_TABS[tab]} ORDER BY k.updated_at DESC, k.rowid DESC LIMIT :limit OFFSET :offset",
                         {"me": user_id, "limit": limit, "offset": offset}).fetchall()
    return [_view(row, user_id) for row in rows]


def requests(user_id: int) -> list[dict]:
    """Permintaan yang menunggu jawaban pengguna ini, yang paling lama menunggu lebih dulu."""
    with db.connect() as c:
        rows = c.execute(_SELECT + " WHERE k.peer_id = :me AND k.status = 'pending' ORDER BY k.created_at, k.rowid",
                         {"me": user_id}).fetchall()
    return [_view(row, user_id) for row in rows]


def unread(user_id: int) -> int:
    """Angka di menu samping: pesan yang belum dibaca, termasuk pertanyaan di permintaan yang masuk."""
    with db.connect() as c:
        return c.execute(f"""SELECT COALESCE(SUM({_UNREAD}), 0) FROM consultations AS k
                             WHERE k.asker_id = :me OR (k.peer_id = :me AND k.status != 'cancelled')""",
                         {"me": user_id}).fetchone()[0]


def for_case(case_id: str, owner_id: int) -> list[dict]:
    """Konsultasi yang pernah membahas satu foto, untuk halaman kasus pemiliknya."""
    with db.connect() as c:
        rows = c.execute(_SELECT + """ WHERE k.asker_id = :me AND k.status IN ('pending', 'active', 'closed')
            AND EXISTS (SELECT 1 FROM consult_messages AS m WHERE m.consultation_id = k.id AND m.case_id = :case)
            ORDER BY k.created_at DESC, k.rowid DESC""", {"me": owner_id, "case": case_id}).fetchall()
    return [_view(row, owner_id) for row in rows]


def messages(consult: dict, after: int = 0) -> list[dict]:
    """Pesan sesudah id `after`. Dipanggil setelah get() memastikan pengguna ini peserta konsultasinya."""
    with db.connect() as c:
        rows = c.execute("SELECT id, sender, kind, body, case_id, created_at FROM consult_messages "
                         "WHERE consultation_id = ? AND id > ? ORDER BY id", (consult["id"], after)).fetchall()
    return [{"id": row["id"], "mine": row["sender"] == consult["role"], "kind": row["kind"], "text": row["body"],
             "at": row["created_at"], "case_id": row["case_id"]} for row in rows]


def mark_seen(consult: dict, message_id: int) -> None:
    column = f'{consult["role"]}_seen'
    with db.connect() as c:  # hindari menulis pada setiap pengecekan pesan
        if c.execute(f"SELECT {column} FROM consultations WHERE id = ?", (consult["id"],)).fetchone()[0] >= message_id:
            return
    with db.connect(write=True) as c:
        c.execute(f"UPDATE consultations SET {column} = MAX({column}, ?) WHERE id = ?", (message_id, consult["id"]))


# --- Foto yang dibagikan ---------------------------------------------------------------------

def shared_case(consult: dict, case_id: str) -> dict | None:
    """Kasus yang boleh dilihat pengguna ini lewat konsultasi. None bila tidak dibagikan, sudah dihapus, atau
    akses rekan sudah berakhir."""
    if consult["role"] == "peer" and consult["status"] not in SHARED_WITH_PEER:
        return None
    with db.connect() as c:
        if not c.execute("SELECT 1 FROM consult_messages WHERE consultation_id = ? AND case_id = ?",
                         (consult["id"], case_id)).fetchone():
            return None
    return cases.get_case(case_id, consult["asker_id"])


def photo(consult: dict, case_id: str) -> dict | None:
    """Isi panel foto. Rekan tidak menerima nama berkas, catatan, atau (bila disembunyikan) identitas pasien."""
    case = shared_case(consult, case_id)
    if case is None:
        return None
    boxes = cases.get_annotations(case_id)
    counts = Counter(box["label"] for box in boxes)
    identity = ""
    if consult["role"] == "asker" or consult["show_name"]:
        identity = " · ".join(text for text in (case["patient_name"], case["patient_rm"]) if text)
    base = f'/api/consultations/{consult["id"]}/photos/{case_id}'
    return {"case_id": case_id, "image_url": f"{base}/image", "thumb_url": f"{base}/thumb",
            "width": case["width"], "height": case["height"], "eye": case["eye"], "visit_date": case["visit_date"],
            "birth_year": case["patient_birth_year"], "identity": identity, "boxes": boxes,
            "counts": {code: counts[code] for code in cases.CLASS_CODES}, "has_result": case["has_result"],
            "reviewed": case["status"] == "reviewed",
            "case_url": f"/dokter/kasus/{case_id}" if consult["role"] == "asker" else None}


def photos(consult: dict, items: list[dict]) -> list[dict]:
    ids = dict.fromkeys(item["case_id"] for item in items if item["case_id"])
    return [found for case_id in ids if (found := photo(consult, case_id))]


def note_opened(consult: dict, case_id: str) -> bool:
    """True bila rekan membuka foto ini dan perlu dicatat di log audit."""
    if consult["role"] != "peer":
        return False
    now = int(time.time())
    with db.connect(write=True) as c:
        return bool(c.execute("""UPDATE consult_messages SET peer_opened_at = ? WHERE consultation_id = ? AND case_id = ?
                                 AND (peer_opened_at IS NULL OR peer_opened_at <= ?)""",
                              (now, consult["id"], case_id, now - OPEN_LOG_SECONDS)).rowcount)


def shareable(owner_id: int, search: str = "", limit: int = 6) -> list[dict]:
    """Foto milik dokter ini yang bisa dibagikan: sudah terhubung ke pasien, kunjungan terbaru lebih dulu."""
    where, args = "cases.owner_id = ? AND cases.patient_id IS NOT NULL", [owner_id]
    for word in search.lower().split()[:8]:
        like = "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        where += " AND (lower(patients.name) LIKE ? ESCAPE '\\' OR lower(patients.rm) LIKE ? ESCAPE '\\')"
        args += [like, like]
    with db.connect() as c:
        return [dict(row) for row in c.execute(
            f"{cases.CASE_SELECT} WHERE {where} ORDER BY visit_date DESC, uploaded_at DESC, eye DESC LIMIT ?", (*args, limit))]


# --- Menulis ---------------------------------------------------------------------------------

def _text(value: str, limit: int, empty: str = "") -> str:
    value = value.strip()
    if not value and empty:
        raise InvalidConsult(empty)
    if len(value) > limit:
        raise InvalidConsult(f"Tulisan terlalu panjang. Maksimal {limit} karakter.")
    return value


def _own_photo(case_id: str, owner_id: int) -> None:
    case = cases.get_case(case_id, owner_id)
    if case is None:
        raise InvalidConsult("Foto tidak ditemukan. Pilih foto lain.")
    if not case["patient_id"]:
        raise InvalidConsult("Hubungkan foto ini ke pasien dulu sebelum dibagikan.")


def create(asker_id: int, peer_id: int, case_id: str, question: str, show_name: bool = False) -> str:
    peer = get_peer(asker_id, peer_id)
    if peer is None:
        raise InvalidConsult("Dokter ini tidak bisa dimintai pendapat. Pilih dokter lain.")
    if not case_id:
        raise InvalidConsult("Pilih foto yang ingin dibagikan.")
    _own_photo(case_id, asker_id)
    question = _text(question, MAX_QUESTION, "Tulis pertanyaan Anda.")
    consult_id, now = uuid4().hex, int(time.time())
    with db.connect(write=True) as c:
        c.execute("BEGIN IMMEDIATE")
        if c.execute("SELECT 1 FROM consultations WHERE asker_id = ? AND peer_id = ? AND case_id = ? "
                     "AND status IN ('pending', 'active')", (asker_id, peer_id, case_id)).fetchone():
            raise Conflict("Foto ini sudah Anda tanyakan ke dokter yang sama. Lanjutkan di konsultasi yang berjalan.")
        c.execute("""INSERT INTO consultations (id, asker_id, peer_id, peer_name, case_id, show_name, status, created_at,
                     updated_at) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)""",
                  (consult_id, asker_id, peer_id, peer["name"], case_id, int(show_name), now, now))
        _add(c, consult_id, "asker", "text", question, case_id, now)
    return consult_id


def _add(c, consult_id: str, sender: str, kind: str, body: str = "", case_id: str | None = None, now: int = 0) -> None:
    c.execute("INSERT INTO consult_messages (consultation_id, sender, kind, body, case_id, created_at) "
              "VALUES (?, ?, ?, ?, ?, ?)", (consult_id, sender, kind, body, case_id, now or int(time.time())))


def _move(c, consult: dict, before: str, after: str, now: int, summary: str = "") -> bool:
    """Ganti status hanya bila keadaannya belum berubah, jadi dua klik bersamaan tidak saling menimpa."""
    ended = now if after not in ("pending", "active") else None
    return bool(c.execute("UPDATE consultations SET status = ?, updated_at = ?, closed_at = ?, summary = ? "
                          "WHERE id = ? AND status = ?", (after, now, ended, summary, consult["id"], before)).rowcount)


def answer(consult: dict, accept: bool) -> None:
    now, status = int(time.time()), "active" if accept else "declined"
    if consult["role"] != "peer":
        raise Conflict("Hanya dokter yang diminta yang bisa menjawab.")
    with db.connect(write=True) as c:
        if not _move(c, consult, "pending", status, now):
            raise Conflict("Permintaan ini sudah dijawab atau dibatalkan.")
        c.execute("UPDATE consultations SET peer_seen = (SELECT MAX(id) FROM consult_messages WHERE consultation_id = ?) "
                  "WHERE id = ?", (consult["id"], consult["id"]))
        _add(c, consult["id"], "peer", "accepted" if accept else "declined", now=now)


def finish(consult: dict, summary: str = "") -> str:
    """Pemilik foto menutup konsultasi, atau membatalkan permintaan yang belum dijawab. Kembalikan status barunya."""
    if consult["role"] != "asker":
        raise Conflict("Hanya dokter yang meminta pendapat yang bisa menyelesaikan konsultasi.")
    summary, now = _text(summary, MAX_SUMMARY), int(time.time())
    status = "cancelled" if consult["status"] == "pending" else "closed"
    if consult["status"] not in ("pending", "active"):
        raise Conflict("Konsultasi ini sudah selesai.")
    with db.connect(write=True) as c:
        if not _move(c, consult, consult["status"], status, now, summary if status == "closed" else ""):
            raise Conflict("Keadaan konsultasi ini baru saja berubah. Muat ulang halaman lalu coba lagi.")
        if status == "closed":
            _add(c, consult["id"], "asker", "closed", now=now)
    return status


def send(consult: dict, user_id: int, text: str, case_id: str | None = None) -> None:
    text, now = _text(text, MAX_MESSAGE), int(time.time())
    if not text and not case_id:
        raise InvalidConsult("Tulis pesan dulu.")
    if case_id:
        if consult["role"] != "asker":
            raise InvalidConsult("Hanya dokter yang meminta pendapat yang bisa membagikan foto.")
        _own_photo(case_id, user_id)
    if not consult["other"]["active"]:
        raise Conflict("Akun rekan Anda sedang tidak aktif, jadi pesan tidak bisa dikirim.")
    with db.connect(write=True) as c:
        if not c.execute("UPDATE consultations SET updated_at = ? WHERE id = ? AND status = 'active'",
                         (now, consult["id"])).rowcount:
            raise Conflict("Pesan hanya bisa dikirim selama konsultasi berjalan.")
        _add(c, consult["id"], consult["role"], "text", text, case_id, now)
