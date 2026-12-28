"""Akun, peran, sesi, token undangan/reset, pembatas login, log audit, dan pengaturan layanan.

Aturan keamanan mengikuti PRD v2 §5.2 dan §8:
- kata sandi di-hash scrypt, minimal 12 karakter;
- token sesi, undangan, dan reset dibuat dengan `secrets` dan hanya hash SHA-256-nya yang disimpan;
- sesi dokter berlaku 8 jam, sesi admin berakhir setelah 2 jam tanpa aktivitas;
- 5 kali gagal login dalam 15 menit (per email atau per IP) menunda login 15 menit;
- IP tidak pernah disimpan mentah, hanya HMAC berkunci.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import time

from backend import db

ROLES = ("doctor", "admin")
MIN_PASSWORD = 12
DOCTOR_SESSION_SECONDS = 8 * 60 * 60
ADMIN_IDLE_SECONDS = 2 * 60 * 60
INVITE_SECONDS = 72 * 60 * 60
RESET_SECONDS = 30 * 60
LOGIN_WINDOW_SECONDS = 15 * 60
LOGIN_MAX_FAILURES = 5
AUDIT_KEEP_DAYS = 180
EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

DEFAULT_SETTINGS = {
    "public_demo_enabled": True,
    "maintenance_scope": "none",  # none, public, doctor, atau all; lihat backend/maintenance.py
    "maintenance_start": 0,
    "maintenance_end": 0,  # 0 berarti sampai diakhiri admin
    "maintenance_message": "Kami sedang merawat server supaya Fundus tetap lancar. Silakan kembali lagi nanti.",
    "public_quota_per_hour": 5,
    "public_queue_limit": 20,
    "public_retention_minutes": 60,
    "doctor_gdino_enabled": True,
}


class AuthError(ValueError):
    """Pesan untuk ditampilkan apa adanya kepada pengguna."""


# --- Kunci rahasia -------------------------------------------------------------------------

_secret: bytes | None = None


def secret() -> bytes:
    """Kunci untuk HMAC IP dan token CSRF. Diambil dari FUNDUS_SECRET, atau dibuat sekali di folder data
    dengan izin 600 (tidak pernah masuk Git karena data/processed/ diabaikan)."""
    global _secret
    if _secret is None:
        env = os.getenv("FUNDUS_SECRET", "")
        if env:
            _secret = env.encode()
        else:
            path = db.DATA_DIR / "secret.key"
            if not path.exists():
                db.DATA_DIR.mkdir(parents=True, exist_ok=True)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(secrets.token_bytes(32))
            _secret = path.read_bytes()
    return _secret


def ip_hmac(ip: str | None) -> str:
    return hmac.new(secret(), (ip or "-").encode(), hashlib.sha256).hexdigest()[:32]


def token_hash(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def csrf_token(session_hash: bytes) -> str:
    return hmac.new(secret(), b"csrf:" + session_hash, hashlib.sha256).hexdigest()


# --- Skema ---------------------------------------------------------------------------------

def init_db() -> None:
    with db.connect(write=True) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL CHECK (role IN ('doctor', 'admin')),
            institution TEXT NOT NULL DEFAULT '',
            str_number TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL CHECK (status IN ('invited', 'active', 'disabled')),
            password_salt BLOB,
            password_hash BLOB,
            created_at INTEGER NOT NULL,
            last_login_at INTEGER
        )""")
        # Dipakai konsultasi antar dokter: spesialisasi tampil ke rekan, dan dokter bisa berhenti menerima konsultasi.
        for column, definition in (("specialty", "TEXT NOT NULL DEFAULT ''"),
                                   ("accepts_consults", "INTEGER NOT NULL DEFAULT 1")):
            if not db.has_column(c, "users", column):
                c.execute(f"ALTER TABLE users ADD COLUMN {column} {definition}")
        c.execute("""CREATE TABLE IF NOT EXISTS sessions (
            id_hash BLOB PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at INTEGER NOT NULL,
            last_seen_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS account_tokens (
            id_hash BLOB PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            purpose TEXT NOT NULL CHECK (purpose IN ('invite', 'reset')),
            expires_at INTEGER NOT NULL,
            used_at INTEGER,
            created_by INTEGER
        )""")
        c.execute("CREATE TABLE IF NOT EXISTS login_failures (key TEXT NOT NULL, at INTEGER NOT NULL)")
        c.execute("CREATE INDEX IF NOT EXISTS login_failures_key ON login_failures(key, at)")
        c.execute("""CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            at INTEGER NOT NULL,
            actor_id INTEGER,
            action TEXT NOT NULL,
            target_type TEXT,
            target_id TEXT,
            ip_hmac TEXT,
            detail TEXT
        )""")
        c.execute("CREATE INDEX IF NOT EXISTS audit_at ON audit_log(at)")
        c.execute("""CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_by INTEGER, updated_at INTEGER
        )""")
        _migrate_v1_doctors(c)


def _migrate_v1_doctors(c) -> None:
    """Akun dari tabel `doctors` versi lama dipindah sebagai dokter aktif dengan hash kata sandi yang sama."""
    tables = {row[0] for row in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "doctors" in tables:
        now = int(time.time())
        for row in c.execute("SELECT email, salt, digest FROM doctors").fetchall():
            c.execute("""INSERT OR IGNORE INTO users (email, role, status, password_salt, password_hash, created_at)
                         VALUES (?, 'doctor', 'active', ?, ?, ?)""", (row[0], row[1], row[2], now))
        c.execute("ALTER TABLE doctors RENAME TO doctors_v1_migrated")
    for old in ("doctor_sessions", "doctor_codes"):
        if old in tables:
            c.execute(f"DROP TABLE {old}")


# --- Kata sandi ----------------------------------------------------------------------------

def password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024 * 1024)


def check_new_password(password: str, confirmation: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise AuthError(f"Gunakan kata sandi minimal {MIN_PASSWORD} karakter.")
    if password != confirmation:
        raise AuthError("Konfirmasi kata sandi belum cocok.")


def normalize_email(email: str) -> str:
    email = email.strip().lower()
    if not EMAIL_RE.fullmatch(email) or len(email) > 254:
        raise AuthError("Alamat email tidak valid.")
    return email


# --- Pengguna ------------------------------------------------------------------------------

def create_admin(email: str, password: str) -> int:
    email = normalize_email(email)
    salt = secrets.token_bytes(16)
    with db.connect(write=True) as c:
        if c.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise AuthError("Email sudah terdaftar.")
        user_id = c.execute("""INSERT INTO users (email, full_name, role, status, password_salt, password_hash, created_at)
                               VALUES (?, 'Admin', 'admin', 'active', ?, ?, ?)""",
                            (email, salt, password_digest(password, salt), int(time.time()))).lastrowid
    audit("admin_created", target_type="user", target_id=user_id)
    return user_id


TITLES = {"dr", "drg", "drs", "dra", "prof", "dokter"}


def doctor_name(name: str | None) -> str:
    """Nama dokter untuk ditampilkan: "Kemal" jadi "dr. Kemal". Nama yang sudah bergelar di depan dibiarkan."""
    name = (name or "").strip()
    if not name:
        return "Dokter"
    first = name.replace(".", " ").split()[:1]
    return name if first and first[0].lower() in TITLES else f"dr. {name}"


def _doctor_data(full_name: str, institution: str, str_number: str, specialty: str) -> tuple[str, str, str, str]:
    full_name, institution, str_number, specialty = (
        " ".join(text.split()) for text in (full_name, institution, str_number, specialty))
    if not full_name or len(full_name) > 120:
        raise AuthError("Isi nama lengkap dokter (maksimal 120 karakter).")
    if len(institution) > 160 or len(str_number) > 40 or len(specialty) > 80:
        raise AuthError("Nama instansi, nomor STR, atau spesialisasi terlalu panjang.")
    return full_name, institution, str_number, specialty


def invite_doctor(actor_id: int, email: str, full_name: str, institution: str = "", str_number: str = "",
                  ip: str | None = None, specialty: str = "") -> str:
    email = normalize_email(email)
    data = _doctor_data(full_name, institution, str_number, specialty)
    with db.connect(write=True) as c:
        if c.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise AuthError("Email sudah terdaftar. Gunakan Undang ulang pada baris dokter tersebut.")
        user_id = c.execute("""INSERT INTO users (email, full_name, institution, str_number, specialty, role, status,
                                                  created_at) VALUES (?, ?, ?, ?, ?, 'doctor', 'invited', ?)""",
                            (email, *data, int(time.time()))).lastrowid
    token = issue_token(user_id, "invite", actor_id)
    audit("doctor_invited", actor_id, "user", user_id, ip)
    return token


def update_doctor(actor_id: int, user_id: int, full_name: str, institution: str = "", str_number: str = "",
                  specialty: str = "", ip: str | None = None) -> None:
    """Hanya untuk admin: gelar di nama dan spesialisasi harus cocok dengan STR."""
    data = _doctor_data(full_name, institution, str_number, specialty)
    with db.connect(write=True) as c:
        if not c.execute("UPDATE users SET full_name = ?, institution = ?, str_number = ?, specialty = ? "
                         "WHERE id = ? AND role = 'doctor'", (*data, user_id)).rowcount:
            raise AuthError("Dokter tidak ditemukan.")
    audit("doctor_updated", actor_id, "user", user_id, ip)


def get_user(user_id: int) -> dict | None:
    with db.connect() as c:
        row = c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def _doctor_filter(search: str) -> tuple[str, list]:
    """Setiap kata harus cocok dengan nama, email, instansi, atau STR, jadi "dr. sari" menemukan "dr. Indah Sari".

    Tanda % dan _ dicari apa adanya, bukan sebagai wildcard LIKE.
    """
    clauses, args = ["role = 'doctor'"], []
    for word in search.lower().split()[:8]:
        like = "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        clauses.append("(lower(full_name) LIKE ? ESCAPE '\\' OR lower(email) LIKE ? ESCAPE '\\' "
                       "OR lower(institution) LIKE ? ESCAPE '\\' OR lower(str_number) LIKE ? ESCAPE '\\' "
                       "OR lower(specialty) LIKE ? ESCAPE '\\')")
        args += [like] * 5
    return " AND ".join(clauses), args


def list_doctors(search: str = "", limit: int = -1, offset: int = 0) -> list[dict]:
    """Dokter terbaru lebih dulu. limit -1 berarti semua (batas LIMIT bawaan SQLite)."""
    where, args = _doctor_filter(search)
    with db.connect() as c:
        rows = c.execute(f"""
            SELECT users.id, email, full_name, specialty, institution, str_number, status, created_at, last_login_at,
                   (SELECT COUNT(*) FROM cases WHERE cases.owner_id = users.id) AS case_count
            FROM users WHERE {where}
            ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?""", (*args, limit, offset)).fetchall()
    return [dict(row) for row in rows]


def count_doctors(search: str = "") -> int:
    where, args = _doctor_filter(search)
    with db.connect() as c:
        return c.execute(f"SELECT COUNT(*) FROM users WHERE {where}", args).fetchone()[0]


def set_doctor_status(actor_id: int, user_id: int, status: str, ip: str | None = None) -> None:
    if status not in ("active", "disabled"):
        raise ValueError(status)
    with db.connect(write=True) as c:
        user = c.execute("SELECT status, password_hash FROM users WHERE id = ? AND role = 'doctor'",
                         (user_id,)).fetchone()
        if not user:
            raise AuthError("Dokter tidak ditemukan.")
        # Mengaktifkan lagi dokter yang belum pernah membuat kata sandi mengembalikannya ke status diundang.
        new_status = "invited" if status == "active" and user["password_hash"] is None else status
        c.execute("UPDATE users SET status = ? WHERE id = ?", (new_status, user_id))
        if status == "disabled":
            c.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            c.execute("DELETE FROM account_tokens WHERE user_id = ? AND used_at IS NULL", (user_id,))
    audit("doctor_disabled" if status == "disabled" else "doctor_enabled", actor_id, "user", user_id, ip)


def delete_doctor(actor_id: int, user_id: int, ip: str | None = None) -> dict:
    """Hapus permanen akun dokter yang sudah nonaktif beserta semua pasien, kasus, anotasi, job, dan berkas citranya.

    Admin tidak boleh membuka citra kasus dokter, jadi kasus yang ditinggal tanpa pemilik tidak akan
    terlihat siapa pun. Karena itu kasus ikut dihapus. Nama dan email disimpan di log audit.
    """
    from backend import cases  # impor lambat: cases tidak bergantung pada auth

    with db.connect(write=True) as c:
        user = c.execute("SELECT email, full_name, status FROM users WHERE id = ? AND role = 'doctor'",
                         (user_id,)).fetchone()
        if not user:
            raise AuthError("Dokter tidak ditemukan.")
        if user["status"] != "disabled":
            raise AuthError("Nonaktifkan dokter ini terlebih dahulu sebelum menghapusnya.")
        files = [row[0] for row in c.execute("SELECT storage_name FROM cases WHERE owner_id = ?", (user_id,))]
        c.execute("DELETE FROM annotations WHERE case_id IN (SELECT id FROM cases WHERE owner_id = ?)", (user_id,))
        c.execute("DELETE FROM detection_jobs WHERE owner_id = ? OR case_id IN (SELECT id FROM cases WHERE owner_id = ?)",
                  (user_id, user_id))
        c.execute("DELETE FROM cases WHERE owner_id = ?", (user_id,))
        c.execute("DELETE FROM patients WHERE owner_id = ?", (user_id,))
        c.execute("DELETE FROM users WHERE id = ?", (user_id,))  # sesi dan token ikut terhapus (CASCADE)
    for name in files:
        (cases.UPLOAD_DIR / name).unlink(missing_ok=True)
    deleted = {"email": user["email"], "name": user["full_name"], "cases": len(files)}
    audit("doctor_deleted", actor_id, "user", user_id, ip, deleted)
    return deleted


def reissue_doctor_token(actor_id: int, user_id: int, ip: str | None = None) -> tuple[str, str]:
    """Undang ulang (bila belum aktif) atau buat tautan reset (bila sudah aktif). Kembalikan (tujuan, token)."""
    user = get_user(user_id)
    if not user or user["role"] != "doctor":
        raise AuthError("Dokter tidak ditemukan.")
    if user["status"] == "disabled":
        raise AuthError("Aktifkan dokter ini terlebih dahulu.")
    purpose = "invite" if user["status"] == "invited" else "reset"
    token = issue_token(user_id, purpose, actor_id)
    audit("doctor_reinvited" if purpose == "invite" else "password_reset_issued", actor_id, "user", user_id, ip)
    return purpose, token


# --- Token undangan dan reset ----------------------------------------------------------------

def issue_token(user_id: int, purpose: str, actor_id: int | None) -> str:
    token = secrets.token_urlsafe(32)
    lifetime = INVITE_SECONDS if purpose == "invite" else RESET_SECONDS
    with db.connect(write=True) as c:
        # Tautan baru mematikan tautan lama yang belum dipakai.
        c.execute("DELETE FROM account_tokens WHERE user_id = ? AND used_at IS NULL", (user_id,))
        c.execute("INSERT INTO account_tokens VALUES (?, ?, ?, ?, NULL, ?)",
                  (token_hash(token), user_id, purpose, int(time.time()) + lifetime, actor_id))
    return token


def token_owner(token: str, purpose: str) -> dict | None:
    """Pengguna pemilik token yang masih berlaku, atau None."""
    if not token or len(token) > 100:
        return None
    with db.connect() as c:
        row = c.execute("""
            SELECT users.*, account_tokens.expires_at AS token_expires_at FROM account_tokens JOIN users ON users.id = account_tokens.user_id
            WHERE id_hash = ? AND purpose = ? AND used_at IS NULL AND expires_at > ?
              AND users.status = ?""",
            (token_hash(token), purpose, int(time.time()), "invited" if purpose == "invite" else "active")).fetchone()
    return dict(row) if row else None


def redeem_token(token: str, purpose: str, password: str, confirmation: str, ip: str | None = None) -> None:
    check_new_password(password, confirmation)
    salt = secrets.token_bytes(16)
    digest = password_digest(password, salt)
    with db.connect(write=True) as c:
        row = c.execute("""
            UPDATE account_tokens SET used_at = ?
            WHERE id_hash = ? AND purpose = ? AND used_at IS NULL AND expires_at > ?
            RETURNING user_id""", (int(time.time()), token_hash(token), purpose, int(time.time()))).fetchone()
        if not row:
            raise AuthError("Tautan ini sudah dipakai atau kedaluwarsa. Minta tautan baru kepada admin.")
        expected = "invited" if purpose == "invite" else "active"
        updated = c.execute("""UPDATE users SET password_salt = ?, password_hash = ?, status = 'active'
                               WHERE id = ? AND status = ?""", (salt, digest, row["user_id"], expected))
        if not updated.rowcount:
            raise AuthError("Akun ini tidak bisa diaktifkan. Hubungi admin.")
        c.execute("DELETE FROM sessions WHERE user_id = ?", (row["user_id"],))
    audit("account_activated" if purpose == "invite" else "password_reset_used", row["user_id"], "user",
          row["user_id"], ip)


# --- Login dan sesi --------------------------------------------------------------------------

_DUMMY_SALT = bytes(16)


def login_locked(email: str, ip: str | None) -> bool:
    since = int(time.time()) - LOGIN_WINDOW_SECONDS
    with db.connect() as c:
        for key in (f"email:{email}", f"ip:{ip_hmac(ip)}"):
            count = c.execute("SELECT COUNT(*) FROM login_failures WHERE key = ? AND at > ?", (key, since)).fetchone()[0]
            if count >= LOGIN_MAX_FAILURES:
                return True
    return False


def sign_in(email: str, password: str, ip: str | None) -> tuple[str, dict]:
    """Kembalikan (token sesi, pengguna). Pesan galat sengaja sama untuk email tak dikenal dan sandi salah."""
    email = email.strip().lower()[:254]
    if login_locked(email, ip):
        audit("login_locked", target_type="email", target_id=email, ip=ip)
        raise AuthError("Terlalu banyak percobaan masuk. Coba lagi dalam 15 menit.")
    with db.connect() as c:
        user = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    salt = user["password_salt"] if user and user["password_salt"] else _DUMMY_SALT
    digest = password_digest(password, salt)
    ok = bool(user and user["password_hash"] and user["status"] == "active"
              and secrets.compare_digest(user["password_hash"], digest))
    now = int(time.time())
    if not ok:
        with db.connect(write=True) as c:
            c.executemany("INSERT INTO login_failures VALUES (?, ?)",
                          [(f"email:{email}", now), (f"ip:{ip_hmac(ip)}", now)])
        audit("login_failed", user["id"] if user else None, "email", email, ip)
        raise AuthError("Email atau kata sandi salah. Periksa kembali lalu coba lagi.")
    token = secrets.token_urlsafe(32)
    lifetime = ADMIN_IDLE_SECONDS if user["role"] == "admin" else DOCTOR_SESSION_SECONDS
    with db.connect(write=True) as c:
        c.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        c.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, ?)", (token_hash(token), user["id"], now, now, now + lifetime))
        c.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, user["id"]))
        c.execute("DELETE FROM login_failures WHERE key = ?", (f"email:{email}",))
    audit("login_success", user["id"], "user", user["id"], ip)
    return token, dict(user)


def session_user(token: str | None) -> dict | None:
    """Pengguna aktif pemilik sesi, beserta token CSRF-nya. Sesi admin diperpanjang selama ada aktivitas."""
    if not token or len(token) > 100:
        return None
    now = int(time.time())
    digest = token_hash(token)
    with db.connect() as c:
        row = c.execute("""
            SELECT users.id, users.email, users.full_name, users.role, sessions.last_seen_at
            FROM sessions JOIN users ON users.id = sessions.user_id
            WHERE sessions.id_hash = ? AND sessions.expires_at > ? AND users.status = 'active'""",
            (digest, now)).fetchone()
    if not row:
        return None
    if row["role"] == "admin" and now - row["last_seen_at"] >= 60:
        with db.connect(write=True) as c:
            c.execute("UPDATE sessions SET last_seen_at = ?, expires_at = ? WHERE id_hash = ?",
                      (now, now + ADMIN_IDLE_SECONDS, digest))
    user = dict(row)
    user.pop("last_seen_at")
    user["csrf"] = csrf_token(digest)
    return user


def sign_out(token: str | None) -> None:
    if token:
        with db.connect(write=True) as c:
            c.execute("DELETE FROM sessions WHERE id_hash = ?", (token_hash(token),))


def rename_user(user_id: int, full_name: str, ip: str | None = None) -> None:
    """Ganti nama sendiri. Hanya dipakai akun admin; data dokter lewat update_doctor."""
    full_name = " ".join(full_name.split())
    if not full_name or len(full_name) > 120:
        raise AuthError("Isi nama lengkap (maksimal 120 karakter).")
    with db.connect(write=True) as c:
        c.execute("UPDATE users SET full_name = ? WHERE id = ?", (full_name, user_id))
    audit("profile_updated", user_id, "user", user_id, ip)


def change_password(user_id: int, session_token: str | None, current: str, password: str, confirmation: str,
                    ip: str | None = None) -> None:
    """Ganti kata sandi sendiri. Sesi lain dan tautan reset yang belum dipakai langsung mati.

    Salah kata sandi lama dibatasi seperti login, dengan kunci sendiri: orang yang menemukan browser
    terbuka tidak bisa menebak terus, dan pemilik akun tidak ikut terkunci dari halaman masuk.
    """
    key, now = f"password:{user_id}", int(time.time())
    with db.connect() as c:
        failures = c.execute("SELECT COUNT(*) FROM login_failures WHERE key = ? AND at > ?",
                             (key, now - LOGIN_WINDOW_SECONDS)).fetchone()[0]
        user = c.execute("SELECT password_salt, password_hash FROM users WHERE id = ? AND status = 'active'",
                         (user_id,)).fetchone()
    if failures >= LOGIN_MAX_FAILURES:
        raise AuthError("Terlalu banyak percobaan. Coba lagi dalam 15 menit.")
    if not user or not user["password_hash"]:
        raise AuthError("Kata sandi akun ini tidak bisa diganti. Hubungi admin.")
    check_new_password(password, confirmation)
    if not secrets.compare_digest(user["password_hash"], password_digest(current, user["password_salt"])):
        with db.connect(write=True) as c:
            c.execute("INSERT INTO login_failures VALUES (?, ?)", (key, now))
        audit("password_change_failed", user_id, "user", user_id, ip)
        raise AuthError("Kata sandi lama salah. Periksa kembali lalu coba lagi.")
    if password == current:
        raise AuthError("Kata sandi baru harus berbeda dari yang lama.")
    salt = secrets.token_bytes(16)
    digest = password_digest(password, salt)
    with db.connect(write=True) as c:
        # Syarat hash lama mencegah dua penggantian bersamaan saling menimpa.
        changed = c.execute("UPDATE users SET password_salt = ?, password_hash = ? WHERE id = ? AND password_hash = ?",
                            (salt, digest, user_id, user["password_hash"]))
        if not changed.rowcount:
            raise AuthError("Kata sandi baru saja diganti di tempat lain. Muat ulang halaman ini.")
        c.execute("DELETE FROM sessions WHERE user_id = ? AND id_hash != ?", (user_id, token_hash(session_token or "")))
        c.execute("DELETE FROM account_tokens WHERE user_id = ? AND used_at IS NULL", (user_id,))
        c.execute("DELETE FROM login_failures WHERE key = ?", (key,))
    audit("password_changed", user_id, "user", user_id, ip)


# --- Log audit -----------------------------------------------------------------------------

def audit(action: str, actor_id: int | None = None, target_type: str | None = None, target_id=None,
          ip: str | None = None, detail: dict | None = None) -> None:
    with db.connect(write=True) as c:
        c.execute("INSERT INTO audit_log (at, actor_id, action, target_type, target_id, ip_hmac, detail) "
                  "VALUES (?, ?, ?, ?, ?, ?, ?)",
                  (int(time.time()), actor_id, action, target_type,
                   None if target_id is None else str(target_id),
                   ip_hmac(ip) if ip else None, json.dumps(detail) if detail else None))


# Kelompok tindakan untuk penyaring di panel admin. Semua tetap dicatat (ADM-10); kategori hanya
# memudahkan membaca, misalnya melihat kapan akun dokter diundang, diaktifkan, dan dihapus.
AUDIT_CATEGORIES = {
    "akun": ("Akun dokter", ("doctor_invited", "doctor_reinvited", "doctor_updated", "account_activated", "doctor_disabled",
                             "doctor_enabled", "doctor_deleted", "password_reset_issued", "password_reset_used",
                             "admin_created", "profile_updated", "password_changed", "password_change_failed")),
    "login": ("Login", ("login_success", "login_failed", "login_locked")),
    "pembaruan": ("Pembaruan", ("post_created", "post_updated", "post_published", "post_unpublished", "post_deleted")),
    "galeri": ("Galeri contoh", ("sample_added", "sample_moved", "sample_enabled", "sample_disabled",
                                 "sample_deleted")),
    "pengaturan": ("Pengaturan", ("settings_changed",)),
    "kasus": ("Kasus", ("case_deleted", "patient_deleted")),
    "konsultasi": ("Konsultasi", ("consult_requested", "consult_accepted", "consult_declined", "consult_cancelled",
                                  "consult_closed", "consult_photo_shared", "consult_photo_opened")),
}


def _audit_filter(category: str, action: str, day: str = "") -> tuple[str, list]:
    where, args = "1 = 1", []
    actions = [action] if action else AUDIT_CATEGORIES.get(category, (None, ()))[1]
    if actions:
        where, args = f"action IN ({', '.join('?' * len(actions))})", list(actions)
    if day:  # 'YYYY-MM-DD' waktu lokal server
        where, args = where + " AND date(audit_log.at, 'unixepoch', 'localtime') = ?", [*args, day]
    return where, args


def audit_entries(action: str = "", limit: int = 200, offset: int = 0, category: str = "",
                  day: str = "") -> list[dict]:
    """Entri terbaru lebih dulu, dengan nama sasaran (dokter, pembaruan, citra contoh) bila masih ada."""
    where, args = _audit_filter(category, action, day)
    with db.connect() as c:
        rows = c.execute(f"""
            SELECT audit_log.*, actor.email AS actor_email, actor.full_name AS actor_name,
                   target.email AS target_email, target.full_name AS target_name,
                   posts.title AS post_title, sample_images.title AS sample_title
            FROM audit_log
            LEFT JOIN users AS actor ON actor.id = audit_log.actor_id
            LEFT JOIN users AS target ON audit_log.target_type = 'user' AND target.id = audit_log.target_id
            LEFT JOIN posts ON audit_log.target_type = 'post' AND posts.id = audit_log.target_id
            LEFT JOIN sample_images ON audit_log.target_type = 'sample' AND sample_images.id = audit_log.target_id
            WHERE {where} ORDER BY audit_log.id DESC LIMIT ? OFFSET ?""", (*args, limit, offset)).fetchall()
    entries = []
    for row in rows:
        entry = dict(row)
        try:
            entry["detail"] = json.loads(entry["detail"]) if entry["detail"] else {}
        except ValueError:
            entry["detail"] = {"teks": entry["detail"]}
        entries.append(entry)
    return entries


def count_audit(action: str = "", category: str = "", day: str = "") -> int:
    where, args = _audit_filter(category, action, day)
    with db.connect() as c:
        return c.execute(f"SELECT COUNT(*) FROM audit_log WHERE {where}", args).fetchone()[0]


def audit_actions() -> list[str]:
    with db.connect() as c:
        return [row[0] for row in c.execute("SELECT DISTINCT action FROM audit_log ORDER BY action")]


# --- Pengaturan layanan ----------------------------------------------------------------------

def get_settings() -> dict:
    values = dict(DEFAULT_SETTINGS)
    with db.connect() as c:
        for row in c.execute("SELECT key, value FROM settings"):
            if row["key"] in values:
                values[row["key"]] = json.loads(row["value"])
    return values


def update_settings(actor_id: int, changes: dict, ip: str | None = None) -> None:
    current = get_settings()
    changed = {key: value for key, value in changes.items() if key in DEFAULT_SETTINGS and current[key] != value}
    if not changed:
        return
    now = int(time.time())
    with db.connect(write=True) as c:
        c.executemany("INSERT OR REPLACE INTO settings VALUES (?, ?, ?, ?)",
                      [(key, json.dumps(value), actor_id, now) for key, value in changed.items()])
    audit("settings_changed", actor_id, "settings", None, ip, changed)


# --- Pembersihan berkala --------------------------------------------------------------------

def cleanup() -> None:
    now = int(time.time())
    with db.connect(write=True) as c:
        c.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        c.execute("DELETE FROM account_tokens WHERE expires_at <= ? AND used_at IS NULL", (now - 86400,))
        c.execute("DELETE FROM login_failures WHERE at <= ?", (now - 86400,))
        c.execute("DELETE FROM audit_log WHERE at <= ?", (now - AUDIT_KEEP_DAYS * 86400,))
