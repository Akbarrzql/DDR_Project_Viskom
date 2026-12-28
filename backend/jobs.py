"""Antrean deteksi, galeri contoh, demo publik, dan worker.

Job publik disimpan di tabel `detection_jobs` dan diproses satu per satu oleh thread worker (PRD v2 SYS-01).
Deteksi dokter tetap berjalan langsung di request, tetapi memakai kunci model yang sama sehingga dokter hanya
menunggu paling lama satu job publik yang sedang berjalan (dokter didahulukan), dan hasilnya dicatat sebagai
prediksi awal (DOK-04).

Data publik mengikuti PRD v2 §7: citra unggahan dan hasilnya dihapus setelah masa retensi (≤ 60 menit),
IP hanya disimpan sebagai HMAC selama 24 jam untuk kuota, dan klien hanya bisa membaca job lewat token
acak yang hash-nya disimpan.
"""
import json
import logging
import os
import secrets
import shutil
import statistics
import threading
import time
from io import BytesIO
from uuid import uuid4

from PIL import Image

from backend import auth, cases, db, maintenance, retina
from backend.inference import Detector, InvalidQuery

logger = logging.getLogger("fundus.jobs")

detector = Detector(os.getenv("FUNDUS_MODEL", "yolo"))
PUBLIC_DIR = db.DATA_DIR / "public"
SAMPLE_DIR = db.DATA_DIR / "samples"
PRIORITY_DOCTOR, PRIORITY_PUBLIC = 10, 0
STALE_SECONDS = 15 * 60
MAX_ATTEMPTS = 2
DEFAULT_SECONDS_PER_JOB = 25
# Citra validasi DDR yang memuat keempat kelas lesi (kecuali 007-5882-300 tanpa EX, dipakai di evaluasi).
DEFAULT_SAMPLES = [
    ("007-5882-300", "Contoh 1: titik merah dan bercak kapas"),
    ("007-5985-300", "Contoh 2: banyak bercak kuning"),
    ("007-6207-300", "Contoh 3: keempat jenis penanda"),
    ("007-7235-400", "Contoh 4: banyak perdarahan"),
    ("20170524111743769", "Contoh 5: campuran penanda"),
    ("007-5937-300", "Contoh 6: penanda tersebar"),
]
SAMPLE_SOURCE = "Dataset DDR (Li dkk., 2019), lisensi CC BY-NC-SA 4.0"
SAMPLE_PERMISSION = "CC BY-NC-SA 4.0: boleh ditampilkan untuk keperluan nonkomersial dengan atribusi"
PUBLIC_SAMPLE_LIMIT = 8


class QuotaError(Exception):
    """Pesan ramah untuk pengunjung saat kuota atau antrean penuh."""


def init_db() -> None:
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    with db.connect(write=True) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS detection_jobs (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN ('public', 'case')),
            case_id TEXT,
            owner_id INTEGER,
            sample_id INTEGER,
            storage_name TEXT,
            token_hash BLOB,
            model TEXT NOT NULL,
            model_version TEXT,
            params TEXT,
            priority INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
            attempts INTEGER NOT NULL DEFAULT 0,
            queued_at REAL NOT NULL,
            started_at REAL,
            finished_at REAL,
            duration_ms INTEGER,
            error TEXT,
            result TEXT,
            consent_at REAL,
            ip_hmac TEXT,
            expires_at REAL
        )""")
        c.execute("CREATE INDEX IF NOT EXISTS jobs_queue ON detection_jobs(status, priority DESC, queued_at)")
        c.execute("CREATE INDEX IF NOT EXISTS jobs_case ON detection_jobs(case_id)")
        c.execute("CREATE TABLE IF NOT EXISTS public_quota (ip_hmac TEXT NOT NULL, at REAL NOT NULL)")
        c.execute("CREATE INDEX IF NOT EXISTS public_quota_ip ON public_quota(ip_hmac, at)")
        c.execute("""CREATE TABLE IF NOT EXISTS sample_images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            storage_name TEXT NOT NULL,
            thumb_name TEXT NOT NULL,
            source_note TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            sort_order INTEGER NOT NULL DEFAULT 0,
            active INTEGER NOT NULL DEFAULT 1
        )""")
        if not db.has_column(c, "sample_images", "permission_note"):
            c.execute("ALTER TABLE sample_images ADD COLUMN permission_note TEXT NOT NULL DEFAULT ''")
            c.execute("UPDATE sample_images SET permission_note = ? WHERE source_note = ?",
                      (SAMPLE_PERMISSION, SAMPLE_SOURCE))
        # Penghitung harian tanpa data pribadi, karena job publik dihapus setelah masa retensi.
        c.execute("CREATE TABLE IF NOT EXISTS public_daily (day TEXT PRIMARY KEY, jobs INTEGER NOT NULL)")
        c.execute("CREATE TABLE IF NOT EXISTS worker_heartbeat (worker_id TEXT PRIMARY KEY, model_loaded INTEGER, seen_at REAL)")
    seed_samples()


# --- Galeri contoh ---------------------------------------------------------------------------

def add_sample(path, title: str, source_note: str, sort_order: int | None = None, permission_note: str = "") -> int:
    return add_sample_bytes(path.read_bytes(), title, source_note, permission_note, sort_order)


def add_sample_bytes(content: bytes, title: str, source_note: str, permission_note: str,
                     sort_order: int | None = None) -> int:
    """Simpan citra contoh tanpa EXIF beserta thumbnail-nya. Tanpa sort_order, citra masuk di urutan terakhir."""
    cleaned, suffix, width, height = cases.clean_image(content)
    name = uuid4().hex
    (SAMPLE_DIR / (name + suffix)).write_bytes(cleaned)
    with Image.open(BytesIO(cleaned)) as image:
        image.thumbnail((480, 480))
        image.convert("RGB").save(SAMPLE_DIR / (name + "-thumb.jpg"), "JPEG", quality=82)
    with db.connect(write=True) as c:
        if sort_order is None:
            sort_order = c.execute("SELECT COALESCE(MAX(sort_order) + 1, 0) FROM sample_images").fetchone()[0]
        return c.execute("""INSERT INTO sample_images (title, storage_name, thumb_name, source_note, permission_note,
                            width, height, sort_order) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                         (title, name + suffix, name + "-thumb.jpg", source_note, permission_note, width, height,
                          sort_order)).lastrowid


def seed_samples() -> None:
    """Isi galeri dari citra validasi DDR bila galeri masih kosong dan dataset ada di mesin ini."""
    if os.getenv("FUNDUS_SEED_SAMPLES", "1") == "0":
        return
    with db.connect() as c:
        if c.execute("SELECT COUNT(*) FROM sample_images").fetchone()[0]:
            return
    from src import data_utils
    for order, (image_id, title) in enumerate(DEFAULT_SAMPLES):
        path = data_utils.image_path("val", image_id)
        if path.is_file():
            try:
                add_sample(path, title, SAMPLE_SOURCE, order, SAMPLE_PERMISSION)
            except (cases.InvalidImage, OSError):
                logger.exception("Citra contoh %s gagal ditambahkan", image_id)


def list_samples() -> list[dict]:
    """Citra contoh yang tampil di /coba (PUB-02: paling banyak 8)."""
    with db.connect() as c:
        rows = c.execute("SELECT id, title, source_note, width, height FROM sample_images "
                         "WHERE active = 1 ORDER BY sort_order, id LIMIT ?", (PUBLIC_SAMPLE_LIMIT,)).fetchall()
    return [dict(row) for row in rows]


def list_all_samples() -> list[dict]:
    """Semua citra contoh untuk panel admin, termasuk yang nonaktif."""
    with db.connect() as c:
        rows = c.execute("SELECT * FROM sample_images ORDER BY sort_order, id").fetchall()
    return [dict(row) for row in rows]


def sample_file(sample_id: int, thumb: bool = False, include_inactive: bool = False):
    with db.connect() as c:
        row = c.execute("SELECT storage_name, thumb_name FROM sample_images WHERE id = ? AND (active = 1 OR ?)",
                        (sample_id, include_inactive)).fetchone()
    if not row:
        return None
    path = SAMPLE_DIR / (row["thumb_name"] if thumb else row["storage_name"])
    return path if path.is_file() else None


def set_sample_active(sample_id: int, active: bool) -> dict | None:
    with db.connect(write=True) as c:
        row = c.execute("UPDATE sample_images SET active = ? WHERE id = ? RETURNING id, title",
                        (int(active), sample_id)).fetchone()
    return dict(row) if row else None


def move_sample(sample_id: int, direction: str) -> dict | None:
    """Tukar posisi dengan citra di atas ('up') atau di bawahnya ('down'). Urutan dinormalkan ke 0..n-1."""
    with db.connect(write=True) as c:
        order = [row[0] for row in c.execute("SELECT id FROM sample_images ORDER BY sort_order, id")]
        if sample_id not in order:
            return None
        index = order.index(sample_id)
        other = index - 1 if direction == "up" else index + 1
        if 0 <= other < len(order):
            order[index], order[other] = order[other], order[index]
        c.executemany("UPDATE sample_images SET sort_order = ? WHERE id = ?",
                      [(position, row_id) for position, row_id in enumerate(order)])
        row = c.execute("SELECT id, title, sort_order FROM sample_images WHERE id = ?", (sample_id,)).fetchone()
    return dict(row)


def delete_sample(sample_id: int) -> dict | None:
    """Hapus baris dan berkasnya. Job publik yang masih memakai citra ini akan gagal dengan pesan biasa."""
    with db.connect(write=True) as c:
        row = c.execute("DELETE FROM sample_images WHERE id = ? RETURNING id, title, storage_name, thumb_name",
                        (sample_id,)).fetchone()
    if not row:
        return None
    for name in (row["storage_name"], row["thumb_name"]):
        (SAMPLE_DIR / name).unlink(missing_ok=True)
    return {"id": row["id"], "title": row["title"]}


# --- Job publik ------------------------------------------------------------------------------

def _check_public_limits(c, settings: dict, ip_key: str, now: float) -> None:
    used = c.execute("SELECT COUNT(*) FROM public_quota WHERE ip_hmac = ? AND at > ?",
                     (ip_key, now - 3600)).fetchone()[0]
    if used >= settings["public_quota_per_hour"]:
        raise QuotaError(f"Batas {settings['public_quota_per_hour']} deteksi per jam dari jaringan Anda sudah "
                         "tercapai. Silakan coba lagi nanti.")
    queued = c.execute("SELECT COUNT(*) FROM detection_jobs WHERE kind = 'public' AND status IN ('queued', 'running')"
                       ).fetchone()[0]
    if queued >= settings["public_queue_limit"]:
        raise QuotaError("Antrean demo sedang penuh. Tunggu beberapa menit lalu coba lagi.")


def create_public_job(ip: str | None, *, sample_id: int | None = None, content: bytes | None = None) -> tuple[str, str]:
    """Buat job YOLO publik untuk citra contoh atau unggahan (yang sudah disetujui). Kembalikan (id, token)."""
    settings = auth.get_settings()
    if maintenance.closed("public", settings):
        raise QuotaError(settings["maintenance_message"])
    now = time.time()
    ip_key = auth.ip_hmac(ip)
    with db.connect() as c:
        _check_public_limits(c, settings, ip_key, now)
    storage_name = None
    if content is not None:
        cleaned, suffix, _w, _h = cases.clean_image(content)
        # Pengunjung umum bisa mengira hasil dari foto lain itu benar, jadi di sini ditolak; dokter hanya diperingatkan.
        if not retina.looks_like_retina(cleaned):
            raise cases.InvalidImage("Foto ini tidak tampak seperti foto retina. Gunakan foto retina utuh dari klinik atau "
                                     "rumah sakit, yang tampak sebagai lingkaran berlatar gelap, bukan foto mata dari ponsel.")
        storage_name = uuid4().hex + suffix
        (PUBLIC_DIR / storage_name).write_bytes(cleaned)
    elif sample_file(sample_id) is None:
        raise LookupError("Foto contoh tidak ditemukan.")
    job_id, token = uuid4().hex, secrets.token_urlsafe(24)
    try:
        with db.connect(write=True) as c:
            c.execute("BEGIN IMMEDIATE")
            _check_public_limits(c, settings, ip_key, now)  # dicek ulang di dalam transaksi
            c.execute("INSERT INTO public_quota VALUES (?, ?)", (ip_key, now))
            c.execute("INSERT INTO public_daily VALUES (date('now', 'localtime'), 1) "
                      "ON CONFLICT(day) DO UPDATE SET jobs = jobs + 1")
            c.execute("""INSERT INTO detection_jobs (id, kind, sample_id, storage_name, token_hash, model, params,
                         priority, status, queued_at, consent_at, ip_hmac, expires_at)
                         VALUES (?, 'public', ?, ?, ?, 'yolo', ?, ?, 'queued', ?, ?, ?, ?)""",
                      (job_id, sample_id, storage_name, auth.token_hash(token),
                       json.dumps({"labels": list(cases.CLASS_CODES)}), PRIORITY_PUBLIC, now,
                       now if content is not None else None, ip_key,
                       now + settings["public_retention_minutes"] * 60))
    except Exception:
        if storage_name:
            (PUBLIC_DIR / storage_name).unlink(missing_ok=True)
        raise
    return job_id, token


def seconds_per_job() -> float:
    with db.connect() as c:
        rows = [row[0] for row in c.execute(
            "SELECT duration_ms FROM detection_jobs WHERE status = 'done' AND model = 'yolo' "
            "AND duration_ms IS NOT NULL ORDER BY finished_at DESC LIMIT 20")]
    return statistics.median(rows) / 1000 if rows else DEFAULT_SECONDS_PER_JOB


def public_job_view(job_id: str, token: str) -> dict | None:
    """Status job untuk pemegang token. None bila token salah, job tidak ada, atau masa berlaku lewat."""
    if not token or len(token) > 100:
        return None
    with db.connect() as c:
        job = c.execute("SELECT * FROM detection_jobs WHERE id = ? AND kind = 'public' AND expires_at > ?",
                        (job_id, time.time())).fetchone()
        if not job or not secrets.compare_digest(job["token_hash"], auth.token_hash(token)):
            return None
        view = {"status": job["status"], "expires_at": job["expires_at"]}
        if job["status"] == "queued":
            ahead = c.execute("""SELECT COUNT(*) FROM detection_jobs WHERE status = 'queued'
                                 AND (priority > ? OR (priority = ? AND queued_at < ?))""",
                              (job["priority"], job["priority"], job["queued_at"])).fetchone()[0]
            running = c.execute("SELECT COUNT(*) FROM detection_jobs WHERE status = 'running'").fetchone()[0]
            view["position"] = ahead + 1
            view["eta_seconds"] = round((ahead + running + 1) * seconds_per_job())
        elif job["status"] == "running":
            view["eta_seconds"] = round(max(5, seconds_per_job() - (time.time() - job["started_at"])))
        elif job["status"] == "done":
            result = json.loads(job["result"])
            # Publik hanya menerima label dan posisi kotak, tanpa skor kepercayaan (PRD v2 §6).
            view["result"] = {"width": result["width"], "height": result["height"],
                              "detections": [{"label": d["label"], "bbox": d["bbox"]} for d in result["detections"]]}
        else:
            view["error"] = "Pemeriksaan foto gagal. Silakan coba lagi."
    return view


# --- Job dokter ------------------------------------------------------------------------------

def run_case_detection(case: dict, owner_id: int, model: str, query: str, labels, position: str,
                       remote=None) -> dict:
    """Jalankan deteksi kasus dokter sekarang dan simpan sebagai prediksi awal."""
    image_path = cases.UPLOAD_DIR / case["storage_name"]
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    params = {"query": query, "labels": labels, "position": position}
    started = time.time()
    try:
        result = remote(image_path) if remote else detector.run(image_path, model, query, labels=labels,
                                                                  position=position)
    except InvalidQuery:
        raise
    except Exception as error:
        _record_case_job(case["id"], owner_id, model, params, started, "failed", error=str(error)[:500])
        cases.set_status(case["id"], owner_id, "failed")
        raise
    job_id = _record_case_job(case["id"], owner_id, model, params, started, "done", result=result)
    if case["status"] in ("pending", "failed"):
        cases.set_status(case["id"], owner_id, "draft")
    result["job_id"] = job_id
    return result


def _record_case_job(case_id, owner_id, model, params, started, status, result=None, error=None) -> str:
    job_id = uuid4().hex
    finished = time.time()
    with db.connect(write=True) as c:
        c.execute("""INSERT INTO detection_jobs (id, kind, case_id, owner_id, model, model_version, params, priority,
                     status, attempts, queued_at, started_at, finished_at, duration_ms, error, result)
                     VALUES (?, 'case', ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)""",
                  (job_id, case_id, owner_id, model, (result or {}).get("model_variant"), json.dumps(params),
                   PRIORITY_DOCTOR, status, started, started, finished, int((finished - started) * 1000), error,
                   json.dumps(result) if result else None))
    return job_id


# --- Worker ----------------------------------------------------------------------------------

def requeue_stale() -> None:
    """Job yang ditinggal worker (server mati di tengah jalan) dikembalikan ke antrean, paling banyak 2 kali."""
    limit = time.time() - STALE_SECONDS
    with db.connect(write=True) as c:
        c.execute("UPDATE detection_jobs SET status = 'failed', error = 'Worker berhenti berulang kali.' "
                  "WHERE status = 'running' AND (started_at < ? OR ?) AND attempts >= ?",
                  (limit, _startup_pending, MAX_ATTEMPTS))
        c.execute("UPDATE detection_jobs SET status = 'queued', started_at = NULL "
                  "WHERE status = 'running' AND (started_at < ? OR ?)", (limit, _startup_pending))


_startup_pending = True


def claim_next() -> dict | None:
    with db.connect(write=True) as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("""UPDATE detection_jobs SET status = 'running', started_at = ?, attempts = attempts + 1
                           WHERE id = (SELECT id FROM detection_jobs WHERE status = 'queued'
                                       ORDER BY priority DESC, queued_at LIMIT 1)
                           RETURNING *""", (time.time(),)).fetchone()
    return dict(row) if row else None


def process(job: dict) -> None:
    path = PUBLIC_DIR / job["storage_name"] if job["storage_name"] else sample_file(job["sample_id"])
    started = time.time()
    try:
        if path is None or not path.is_file():
            raise FileNotFoundError("Citra job tidak ditemukan.")
        result = detector.run(path, "yolo", "", labels=list(cases.CLASS_CODES))
        status, error, stored = "done", None, json.dumps(
            {"width": result["width"], "height": result["height"],
             "detections": [{"label": d["label"], "bbox": [round(v, 1) for v in d["bbox"]]}
                            for d in result["detections"]]})
        version = result.get("model_variant")
    except Exception as exc:
        logger.exception("Job publik %s gagal", job["id"])
        status, error, stored, version = "failed", str(exc)[:500], None, None
    finished = time.time()
    with db.connect(write=True) as c:
        c.execute("""UPDATE detection_jobs SET status = ?, error = ?, result = ?, model_version = ?,
                     finished_at = ?, duration_ms = ? WHERE id = ?""",
                  (status, error, stored, version, finished, int((finished - started) * 1000), job["id"]))


def cleanup() -> None:
    """Hapus citra dan hasil publik yang lewat masa retensi, serta kuota IP lebih dari 24 jam."""
    now = time.time()
    with db.connect(write=True) as c:
        expired = c.execute("DELETE FROM detection_jobs WHERE kind = 'public' AND expires_at <= ? "
                            "AND status != 'running' RETURNING storage_name", (now,)).fetchall()
        c.execute("DELETE FROM public_quota WHERE at <= ?", (now - 86400,))
    for row in expired:
        if row["storage_name"]:
            (PUBLIC_DIR / row["storage_name"]).unlink(missing_ok=True)
    # Berkas yatim (misalnya server mati sebelum baris job tersimpan) juga dibersihkan.
    with db.connect() as c:
        known = {row[0] for row in c.execute("SELECT storage_name FROM detection_jobs WHERE storage_name IS NOT NULL")}
    for path in PUBLIC_DIR.iterdir():
        if path.name not in known and now - path.stat().st_mtime > 3600:
            path.unlink(missing_ok=True)
    auth.cleanup()


def heartbeat() -> None:
    with db.connect(write=True) as c:
        c.execute("INSERT OR REPLACE INTO worker_heartbeat VALUES ('web', ?, ?)", (int(detector.ready), time.time()))


def worker_status() -> dict:
    with db.connect() as c:
        row = c.execute("SELECT model_loaded, seen_at FROM worker_heartbeat WHERE worker_id = 'web'").fetchone()
        queued = c.execute("SELECT COUNT(*) FROM detection_jobs WHERE status = 'queued'").fetchone()[0]
    alive = bool(row and time.time() - row["seen_at"] <= 60)
    return {"worker_alive": alive, "model_loaded": bool(row and row["model_loaded"]), "queue_length": queued}


class Worker:
    def __init__(self):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, name="fundus-worker", daemon=True)

    def start(self):
        self.thread.start()

    def shutdown(self):
        self.stop.set()
        self.thread.join(timeout=5)

    def loop(self):
        global _startup_pending
        requeue_stale()
        _startup_pending = False
        last_cleanup = 0.0
        while not self.stop.is_set():
            try:
                heartbeat()
                if time.time() - last_cleanup >= 60:
                    cleanup()
                    requeue_stale()
                    last_cleanup = time.time()
                job = claim_next()
                if job:
                    process(job)
                else:
                    self.stop.wait(1)
            except Exception:
                logger.exception("Worker gagal di satu putaran")
                self.stop.wait(5)


def disk_usage() -> dict:
    total, used, free = shutil.disk_usage(db.DATA_DIR)
    return {"total_gb": round(total / 1e9, 1), "free_gb": round(free / 1e9, 1)}
