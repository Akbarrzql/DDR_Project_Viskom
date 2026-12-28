"""Panel admin: dasbor, akun dokter, pembaruan, galeri contoh, pengaturan layanan, dan log audit (PRD v2 §5.4).

Admin sengaja tidak punya route untuk membuka citra atau kotak kasus dokter; yang terlihat hanya angka.
"""
import statistics
import time
from datetime import date, datetime, timedelta
from itertools import groupby
from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse

from backend import auth, cases, db, jobs, maintenance, posts, ui

router = APIRouter()
Admin = Annotated[dict, Depends(ui.admin)]
MESSAGES = {
    "data-dokter": "Data dokter tersimpan.",
    "aktif": "Dokter diaktifkan kembali.",
    "pemeliharaan-diatur": "Pemeliharaan diatur. Pemberitahuannya langsung tampil.",
    "pemeliharaan-selesai": "Pemeliharaan diakhiri. Semua layanan terbuka.",
    "tersimpan": "Pengaturan tersimpan dan langsung berlaku.",
    "pembaruan-tersimpan": "Pembaruan tersimpan.",
    "pembaruan-dihapus": "Pembaruan dihapus.",
    "contoh-ditambah": "Citra contoh ditambahkan di urutan terakhir.",
    "contoh-aktif": "Citra contoh ditampilkan lagi di /coba.",
    "contoh-nonaktif": "Citra contoh disembunyikan dari /coba.",
    "contoh-dipindah": "Urutan galeri diperbarui.",
    "contoh-dihapus": "Citra contoh dihapus beserta berkasnya.",
    "dokter-dihapus": "Akun dokter dihapus permanen beserta kasusnya.",
}
PER_PAGE = 10

# Kalimat untuk log audit. Kode tindakan asli tetap tersedia di "Rincian".
AUDIT_LABELS = {
    "admin_created": "Akun admin dibuat",
    "doctor_invited": "Dokter diundang",
    "doctor_reinvited": "Undangan dokter dikirim ulang",
    "account_activated": "Akun dokter diaktifkan",
    "doctor_updated": "Data dokter diubah",
    "doctor_disabled": "Akun dokter dinonaktifkan",
    "doctor_enabled": "Akun dokter diaktifkan kembali",
    "doctor_deleted": "Akun dokter dihapus",
    "password_reset_issued": "Tautan reset kata sandi dibuat",
    "password_reset_used": "Kata sandi diganti lewat tautan reset",
    "profile_updated": "Nama akun diubah",
    "password_changed": "Kata sandi diganti sendiri",
    "password_change_failed": "Gagal ganti kata sandi (kata sandi lama salah)",
    "login_success": "Berhasil masuk",
    "login_failed": "Gagal masuk",
    "login_locked": "Login ditunda karena terlalu banyak percobaan",
    "post_created": "Pembaruan dibuat",
    "post_updated": "Pembaruan diubah",
    "post_published": "Pembaruan diterbitkan",
    "post_unpublished": "Pembaruan ditarik",
    "post_deleted": "Pembaruan dihapus",
    "sample_added": "Citra contoh ditambahkan",
    "sample_moved": "Urutan citra contoh diubah",
    "sample_enabled": "Citra contoh ditampilkan",
    "sample_disabled": "Citra contoh disembunyikan",
    "sample_deleted": "Citra contoh dihapus",
    "settings_changed": "Pengaturan layanan diubah",
    "case_deleted": "Kasus dihapus dokter",
    "patient_deleted": "Data pasien dihapus dokter",
    "consult_requested": "Konsultasi diminta",
    "consult_accepted": "Konsultasi diterima",
    "consult_declined": "Konsultasi ditolak",
    "consult_cancelled": "Permintaan konsultasi dibatalkan",
    "consult_closed": "Konsultasi diselesaikan",
    "consult_photo_shared": "Foto tambahan dibagikan di konsultasi",
    "consult_photo_opened": "Foto konsultasi dibuka rekan",
}
SETTING_LABELS = {
    "public_demo_enabled": "demo publik", "maintenance_message": "pesan pemeliharaan",
    "maintenance_scope": "cakupan pemeliharaan", "maintenance_start": "waktu mulai pemeliharaan",
    "maintenance_end": "waktu selesai pemeliharaan",
    "public_quota_per_hour": "kuota per jam", "public_queue_limit": "batas antrean",
    "public_retention_minutes": "retensi citra publik", "doctor_gdino_enabled": "GDINO untuk dokter",
}


def describe_audit(entry: dict) -> dict:
    """Ringkas satu entri log jadi kalimat: apa yang terjadi, pada siapa atau apa."""
    detail = entry["detail"]
    action = entry["action"]
    target = ""
    if entry["target_type"] == "user":
        name = entry["target_name"] or detail.get("name")
        email = entry["target_email"] or detail.get("email")
        target = f"{name} ({email})" if name and email else (name or email or f"akun #{entry['target_id']}")
    elif entry["target_type"] == "email":
        target = entry["target_id"] or ""
    elif entry["target_type"] == "post":
        target = entry["post_title"] or detail.get("title") or f"pembaruan #{entry['target_id']}"
    elif entry["target_type"] == "sample":
        target = entry["sample_title"] or detail.get("title") or f"citra #{entry['target_id']}"
    elif entry["target_type"] == "case":
        target = "satu kasus"  # admin tidak melihat isi kasus dokter
    elif entry["target_type"] == "consult":
        target = f"dengan {detail.get('name') or 'dokter lain'}"  # pasien dan isi percakapan tidak dicatat
    label, note = AUDIT_LABELS.get(action, action), ""
    if action == "settings_changed" and "maintenance_scope" in detail:
        scope = detail["maintenance_scope"]
        label = "Pemeliharaan diatur" if scope in maintenance.AUDIENCES else "Pemeliharaan diakhiri"
        note = f"Untuk {maintenance.AUDIENCES[scope].lower()}" if scope in maintenance.AUDIENCES else ""
    elif action == "settings_changed" and detail:
        note = "Diubah: " + ", ".join(SETTING_LABELS.get(key, key) for key in detail)
    elif action == "doctor_deleted" and "cases" in detail:
        note = f"{detail['cases']} kasus ikut dihapus"
    elif action == "post_published" and detail.get("audience"):
        note = {"public": "untuk publik", "doctor": "untuk dokter", "all": "untuk semua"}.get(detail["audience"], "")
    if entry["actor_id"] is None:
        actor = "Sistem" if action == "admin_created" else "—"
    else:
        actor = entry["actor_name"] or entry["actor_email"] or f"akun #{entry['actor_id']} (sudah dihapus)"
    if entry["target_type"] == "user" and str(entry["actor_id"]) == str(entry["target_id"]):
        target = entry["target_email"] or target  # namanya sudah tampil sebagai pelaku
    return {"label": label, "target": target, "note": note, "actor": actor,
            "failed": action in ("login_failed", "login_locked", "password_change_failed")}


def audit_days(entries: list[dict]) -> list[tuple[str, list[dict]]]:
    """Kelompokkan entri (sudah urut terbaru) per tanggal, dengan judul 'Hari ini' dan 'Kemarin'."""
    names = {date.today(): "Hari ini", date.today() - timedelta(days=1): "Kemarin"}
    groups = []
    for day, items in groupby(entries, key=lambda e: date.fromtimestamp(e["at"])):
        items = list(items)
        full = ui.format_date(items[0]["at"])
        groups.append((f"{names[day]}, {full}" if day in names else full, items))
    return groups


def stats() -> dict:
    now = time.time()
    with db.connect() as c:
        one = lambda sql, *args: c.execute(sql, args).fetchone()[0]  # noqa: E731
        durations = {}
        for model in ("yolo", "gdino"):
            rows = [row[0] for row in c.execute(
                "SELECT duration_ms FROM detection_jobs WHERE status = 'done' AND model = ? AND finished_at > ?",
                (model, now - 7 * 86400))]
            durations[model] = round(statistics.median(rows) / 1000, 1) if rows else None
        today = date.fromtimestamp(now)
        start = today - timedelta(days=6)
        counts = dict(c.execute("SELECT day, jobs FROM public_daily WHERE day BETWEEN ? AND ?",
                                (start.isoformat(), today.isoformat())))
        daily = []
        for offset in range(7):
            day = start + timedelta(days=offset)
            daily.append({"date": day.isoformat(), "label": day.strftime("%d/%m"),
                          "count": counts.get(day.isoformat(), 0)})
        return {
            "public_daily": daily,
            "public_today": daily[-1]["count"],
            "public_week": sum(item["count"] for item in daily),
            "doctor_cases": one("SELECT COUNT(*) FROM cases WHERE owner_id IS NOT NULL"),
            "doctors_active": one("SELECT COUNT(*) FROM users WHERE role = 'doctor' AND status = 'active'"),
            "doctors_invited": one("SELECT COUNT(*) FROM users WHERE role = 'doctor' AND status = 'invited'"),
            "failed_24h": one("SELECT COUNT(*) FROM detection_jobs WHERE status = 'failed' AND queued_at > ?",
                              now - 86400),
            "durations": durations,
            **jobs.worker_status(),
            **jobs.disk_usage(),
        }


@router.get("/admin")
def dashboard(request: Request, admin: Admin):
    return ui.render(request, "admin.html", {
        "public_closed": maintenance.closed("public"), "doctor_closed": maintenance.closed("doctor"),"section": "dasbor", "stats": stats(),
                                             "settings": auth.get_settings()})


def valid_day(value: str) -> str:
    """Tanggal 'YYYY-MM-DD' yang sah, atau string kosong."""
    try:
        return date.fromisoformat(value).isoformat() if len(value) == 10 else ""
    except ValueError:
        return ""


@router.get("/api/admin/calendar")
def calendar_month(admin: Admin, month: str):
    """Isi kalender dashboard untuk satu bulan: jumlah per hari dan pembaruan yang terbit atau dijadwalkan."""
    if not valid_day(f"{month}-01"):
        raise HTTPException(status_code=422, detail="Bulan tidak valid.")
    days: dict[str, dict] = {}
    day = lambda key: days.setdefault(key, {"detections": 0, "events": 0, "failed_logins": 0, "posts": []})  # noqa: E731
    now = time.time()
    with db.connect() as c:
        for key, count in c.execute("SELECT day, jobs FROM public_daily WHERE substr(day, 1, 7) = ?", (month,)):
            day(key)["detections"] = count
        for key, count, failed in c.execute("""
                SELECT date(at, 'unixepoch', 'localtime') AS day, COUNT(*), SUM(action IN ('login_failed', 'login_locked'))
                FROM audit_log WHERE strftime('%Y-%m', at, 'unixepoch', 'localtime') = ? GROUP BY day""", (month,)):
            day(key).update(events=count, failed_logins=failed)
        for row in c.execute("""
                SELECT id, title, published_at, date(published_at, 'unixepoch', 'localtime') AS day FROM posts
                WHERE status = 'published' AND strftime('%Y-%m', published_at, 'unixepoch', 'localtime') = ?
                ORDER BY published_at""", (month,)):
            day(row["day"])["posts"].append({"id": row["id"], "title": row["title"],
                                             "scheduled": row["published_at"] > now})
    return {"month": month, "days": days}


def doctors_page(request: Request, search: str = "", page: int = 1, **extra):
    paging = ui.paginate(auth.count_doctors(search), page, PER_PAGE)
    return ui.render(request, "admin_doctors.html", {
        "section": "dokter", "doctors": auth.list_doctors(search, PER_PAGE, paging["offset"]), "search": search,
        "paging": paging, "page_query": {"q": search} if search else {},
        "message": MESSAGES.get(request.query_params.get("pesan", "")), **extra,
    }, status_code=400 if extra.get("error") else 200)


def account_link(request: Request, purpose: str, token: str) -> str:
    return f"{str(request.base_url).rstrip('/')}/{'aktivasi' if purpose == 'invite' else 'reset'}?token={token}"


@router.get("/admin/dokter")
def doctors(request: Request, admin: Admin, q: str = "", halaman: int = 1, nonaktif: int = 0,
            ubah: int = 0):
    # Setelah menonaktifkan, admin memilih: biarkan nonaktif, aktifkan lagi, atau hapus permanen.
    target = auth.get_user(nonaktif) if nonaktif else None
    if not target or target["role"] != "doctor" or target["status"] != "disabled":
        target = None
    editing = auth.get_user(ubah) if ubah else None
    if editing and editing["role"] != "doctor":
        editing = None
    return doctors_page(request, q[:100], halaman, just_disabled=target, editing=editing)


@router.post("/admin/dokter")
def invite(request: Request, admin: Admin, email: Annotated[str, Form()], full_name: Annotated[str, Form()],
           institution: Annotated[str, Form()] = "", str_number: Annotated[str, Form()] = "",
           specialty: Annotated[str, Form()] = ""):
    try:
        token = auth.invite_doctor(admin["id"], email, full_name, institution, str_number, ui.client_ip(request),
                                   specialty)
    except auth.AuthError as error:
        return doctors_page(request, error=str(error), form={"email": email, "full_name": full_name,
                                                             "institution": institution, "str_number": str_number,
                                                             "specialty": specialty})
    return doctors_page(request, issued={"purpose": "invite", "email": email.strip().lower(),
                                         "link": account_link(request, "invite", token), "hours": 72})


@router.post("/admin/dokter/{user_id}/data")
def update_doctor(request: Request, admin: Admin, user_id: int, full_name: Annotated[str, Form()] = "",
                  institution: Annotated[str, Form()] = "", str_number: Annotated[str, Form()] = "",
                  specialty: Annotated[str, Form()] = "", q: str = "", halaman: int = 1):
    editing = auth.get_user(user_id)
    try:
        auth.update_doctor(admin["id"], user_id, full_name, institution, str_number, specialty, ui.client_ip(request))
    except auth.AuthError as error:
        return doctors_page(request, q[:100], halaman, error=str(error),
                            editing=editing if editing and editing["role"] == "doctor" else None,
                            form={"full_name": full_name, "institution": institution, "str_number": str_number,
                                  "specialty": specialty})
    query = {**({"q": q[:100]} if q else {}), "halaman": halaman, "pesan": "data-dokter"}
    return RedirectResponse(f"/admin/dokter?{urlencode(query)}", status_code=303)


@router.post("/admin/dokter/{user_id}/tautan")
def reissue(request: Request, admin: Admin, user_id: int):
    try:
        purpose, token = auth.reissue_doctor_token(admin["id"], user_id, ui.client_ip(request))
    except auth.AuthError as error:
        return doctors_page(request, error=str(error))
    user = auth.get_user(user_id)
    return doctors_page(request, issued={"purpose": purpose, "email": user["email"],
                                         "link": account_link(request, purpose, token),
                                         "hours": 72 if purpose == "invite" else None})


@router.post("/admin/dokter/{user_id}/status")
def change_status(request: Request, admin: Admin, user_id: int, status: Annotated[str, Form()]):
    if status not in ("active", "disabled"):
        raise HTTPException(status_code=422, detail="Status tidak dikenal.")
    try:
        auth.set_doctor_status(admin["id"], user_id, status, ui.client_ip(request))
    except auth.AuthError as error:
        return doctors_page(request, error=str(error))
    target = "pesan=aktif" if status == "active" else f"nonaktif={user_id}"
    return RedirectResponse(f"/admin/dokter?{target}", status_code=303)


@router.post("/admin/dokter/{user_id}/hapus")
def delete_doctor(request: Request, admin: Admin, user_id: int):
    try:
        auth.delete_doctor(admin["id"], user_id, ui.client_ip(request))
    except auth.AuthError as error:
        return doctors_page(request, error=str(error))
    return RedirectResponse("/admin/dokter?pesan=dokter-dihapus", status_code=303)


@router.get("/admin/pengaturan")
def settings_page(request: Request, admin: Admin):
    return ui.render(request, "admin_settings.html", {
        "section": "pengaturan", "settings": auth.get_settings(),
        "message": MESSAGES.get(request.query_params.get("pesan", "")),
    })


@router.post("/admin/pengaturan")
def save_settings(request: Request, admin: Admin,
                  public_quota_per_hour: Annotated[int, Form(ge=1, le=100)],
                  public_queue_limit: Annotated[int, Form(ge=1, le=200)],
                  public_retention_minutes: Annotated[int, Form(ge=15, le=60)],
                  doctor_gdino_enabled: Annotated[bool, Form()] = False):
    auth.update_settings(admin["id"], {
        "public_quota_per_hour": public_quota_per_hour,
        "public_queue_limit": public_queue_limit,
        "public_retention_minutes": public_retention_minutes,
        "doctor_gdino_enabled": doctor_gdino_enabled,
    }, ui.client_ip(request))
    return RedirectResponse("/admin/pengaturan?pesan=tersimpan", status_code=303)


# --- Pemeliharaan ------------------------------------------------------------------------------

def maintenance_page(request: Request, form: dict | None = None, error: str | None = None):
    now = datetime.now(maintenance.WIB)
    current = maintenance.status()
    return ui.render(request, "admin_maintenance.html", {
        "section": "pemeliharaan", "current": current, "error": error, "today": now.date().isoformat(),
        "starts": maintenance.STARTS, "scopes": maintenance.AUDIENCES, "durations": maintenance.DURATIONS,
        "start_label": maintenance.label(current["start"]) if current["start"] else "",
        "end_label": maintenance.label(current["end"], current["start"]) if current["end"] else "",
        "form": form or {"audience": "all", "when": "now", "minutes": "60", "start_date": now.date().isoformat(),
                         "start_time": "22:00", "message": current["message"]},
        "message": MESSAGES.get(request.query_params.get("pesan", "")),
    }, status_code=400 if error else 200)


@router.get("/admin/pemeliharaan")
def maintenance_form(request: Request, admin: Admin):
    return maintenance_page(request)


@router.post("/admin/pemeliharaan")
def maintenance_begin(request: Request, admin: Admin, audience: Annotated[str, Form()] = "",
                      when: Annotated[str, Form()] = "", minutes: Annotated[str, Form()] = "",
                      start_date: Annotated[str, Form(max_length=20)] = "",
                      start_time: Annotated[str, Form(max_length=10)] = "",
                      message: Annotated[str, Form(max_length=300)] = ""):
    try:
        maintenance.begin(admin["id"], audience, when, start_date, start_time, minutes, message, ui.client_ip(request))
    except maintenance.MaintenanceError as error:
        return maintenance_page(request, {"audience": audience, "when": when, "minutes": minutes, "message": message,
                                          "start_date": start_date, "start_time": start_time}, str(error))
    return RedirectResponse("/admin/pemeliharaan?pesan=pemeliharaan-diatur", status_code=303)


@router.post("/admin/pemeliharaan/akhiri")
def maintenance_finish(request: Request, admin: Admin):
    maintenance.finish(admin["id"], ui.client_ip(request))
    return RedirectResponse("/admin/pemeliharaan?pesan=pemeliharaan-selesai", status_code=303)


@router.get("/admin/audit")
def audit_log(request: Request, admin: Admin, kategori: str = "", action: str = "", tanggal: str = "",
              halaman: int = 1):
    day = valid_day(tanggal)
    category = kategori if kategori in auth.AUDIT_CATEGORIES else ""
    action = action[:60]
    paging = ui.paginate(auth.count_audit(action, category, day), halaman, PER_PAGE)
    entries = auth.audit_entries(action, PER_PAGE, paging["offset"], category, day)
    return ui.render(request, "admin_audit.html", {
        "section": "audit", "days": audit_days([{**e, **describe_audit(e)} for e in entries]),
        "categories": {key: label for key, (label, _) in auth.AUDIT_CATEGORIES.items()},
        "category": category, "action": action, "paging": paging, "day": day,
        "day_label": ui.format_date(time.mktime(time.strptime(day, "%Y-%m-%d"))) if day else "",
        "page_query": {key: value for key, value in (("kategori", category), ("action", action),
                                                       ("tanggal", day)) if value},
    })


# --- Pembaruan terbaru (ADM-06) ------------------------------------------------------------------

def post_form_page(request: Request, post: dict | None, form: dict, error: str | None = None):
    return ui.render(request, "admin_post_form.html", {
        "section": "pembaruan", "post": post, "form": form, "error": error,
        "categories": posts.choices(post), "audiences": posts.AUDIENCES, "statuses": posts.STATUSES,
        "today": date.today().isoformat(),
        "preview": posts.render_markdown(form.get("body_md", "")) if post else None,
    }, status_code=400 if error else 200)


def form_from_post(post: dict) -> dict:
    date = ui.templates.env.filters["date_input"](post["published_at"])
    return {**post, "published_date": date}


@router.get("/admin/pembaruan")
def posts_page(request: Request, admin: Admin, halaman: str = "1"):
    paging = ui.paginate(posts.count_all(), halaman, PER_PAGE)
    return ui.render(request, "admin_posts.html", {
        "section": "pembaruan", "posts": posts.list_all(PER_PAGE, paging["offset"]), "paging": paging,
        "categories": posts.CATEGORIES, "audiences": posts.AUDIENCES, "statuses": posts.STATUSES,
        "message": MESSAGES.get(request.query_params.get("pesan", "")), "now": time.time(),
    })


@router.get("/admin/pembaruan/baru")
def new_post(request: Request, admin: Admin, tanggal: str = ""):
    # Dari kalender dashboard: tanggal sudah terisi, dan tanggal mendatang berarti dijadwalkan terbit.
    day = valid_day(tanggal)
    return post_form_page(request, None, {"category": "announcement", "audience": "all", "published_date": day,
                                          "status": "published" if day > date.today().isoformat() else "draft"})


def save_post(request: Request, admin: dict, post_id: int | None, title: str, summary: str, body_md: str,
              category: str, audience: str, status: str, published_date: str, pinned: bool):
    form = {"title": title, "summary": summary, "body_md": body_md, "category": category, "audience": audience,
            "status": status, "published_date": published_date, "pinned": pinned}
    existing = posts.get(post_id) if post_id is not None else None
    if post_id is not None and not existing:
        raise HTTPException(status_code=404, detail="Pembaruan tidak ditemukan.")
    try:
        fields = posts.clean_fields(title, summary, body_md, category, audience, status, existing)
        date = posts.parse_date(published_date)
    except posts.PostError as error:
        return post_form_page(request, existing, form, str(error))
    ip = ui.client_ip(request)
    if existing is None:
        saved = posts.create(admin["id"], fields, pinned, date)
        auth.audit("post_created", admin["id"], "post", saved["id"], ip, {"status": saved["status"]})
        was_published = False
    else:
        before, saved = posts.update(post_id, fields, pinned, date)
        auth.audit("post_updated", admin["id"], "post", saved["id"], ip)
        was_published = before["status"] == "published"
    if saved["status"] == "published" and not was_published:
        auth.audit("post_published", admin["id"], "post", saved["id"], ip, {"audience": saved["audience"]})
    elif saved["status"] == "draft" and was_published:
        auth.audit("post_unpublished", admin["id"], "post", saved["id"], ip)
    return RedirectResponse("/admin/pembaruan?pesan=pembaruan-tersimpan", status_code=303)


PostText = Annotated[str, Form(max_length=posts.MAX_BODY + 100)]


@router.post("/admin/pembaruan")
def create_post(request: Request, admin: Admin, title: PostText = "", summary: PostText = "",
                category: Annotated[str, Form()] = "", audience: Annotated[str, Form()] = "",
                status: Annotated[str, Form()] = "", body_md: PostText = "", published_date: Annotated[str, Form(max_length=20)] = "",
                pinned: Annotated[bool, Form()] = False):
    return save_post(request, admin, None, title, summary, body_md, category, audience, status, published_date,
                     pinned)


@router.get("/admin/pembaruan/{post_id}")
def edit_post(request: Request, admin: Admin, post_id: int):
    post = posts.get(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Pembaruan tidak ditemukan.")
    return post_form_page(request, post, form_from_post(post))


@router.post("/admin/pembaruan/{post_id}")
def update_post(request: Request, admin: Admin, post_id: int, title: PostText = "", summary: PostText = "",
                category: Annotated[str, Form()] = "", audience: Annotated[str, Form()] = "",
                status: Annotated[str, Form()] = "", body_md: PostText = "", published_date: Annotated[str, Form(max_length=20)] = "",
                pinned: Annotated[bool, Form()] = False):
    return save_post(request, admin, post_id, title, summary, body_md, category, audience, status, published_date,
                     pinned)


@router.post("/admin/pembaruan/{post_id}/hapus")
def remove_post(request: Request, admin: Admin, post_id: int):
    deleted = posts.delete(post_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Pembaruan tidak ditemukan.")
    auth.audit("post_deleted", admin["id"], "post", post_id, ui.client_ip(request), {"title": deleted["title"]})
    return RedirectResponse("/admin/pembaruan?pesan=pembaruan-dihapus", status_code=303)


# --- Galeri contoh (ADM-08) ----------------------------------------------------------------------

def gallery_page(request: Request, page: str | int = 1, **extra):
    samples = jobs.list_all_samples()
    paging = ui.paginate(len(samples), page, PER_PAGE)
    return ui.render(request, "admin_gallery.html", {
        "section": "galeri", "samples": samples[paging["offset"]:paging["last"]], "paging": paging,
        "active_count": sum(s["active"] for s in samples),
        "limit": jobs.PUBLIC_SAMPLE_LIMIT, "max_mb": cases.MAX_IMAGE_BYTES // (1024 * 1024),
        "message": MESSAGES.get(request.query_params.get("pesan", "")), **extra,
    }, status_code=400 if extra.get("error") else 200)


@router.get("/admin/galeri")
def gallery(request: Request, admin: Admin, halaman: str = "1"):
    return gallery_page(request, halaman)


def gallery_url(message: str, position: int) -> str:
    """Alamat halaman galeri yang memuat citra di posisi ini (mulai dari 0)."""
    return f"/admin/galeri?pesan={message}&halaman={max(0, position) // PER_PAGE + 1}"


def sample_position(sample_id: int) -> int:
    return next((i for i, s in enumerate(jobs.list_all_samples()) if s["id"] == sample_id), 0)


@router.get("/admin/galeri/{sample_id}/thumb")
def gallery_thumb(admin: Admin, sample_id: int):
    path = jobs.sample_file(sample_id, thumb=True, include_inactive=True)
    if path is None:
        raise HTTPException(status_code=404, detail="Citra contoh tidak ditemukan.")
    return FileResponse(path, headers={"Cache-Control": "private, no-store"})


@router.post("/admin/galeri")
def add_sample(request: Request, admin: Admin, image: Annotated[UploadFile, File()],
               title: Annotated[str, Form(max_length=200)] = "",
               source_note: Annotated[str, Form(max_length=400)] = "",
               permission_note: Annotated[str, Form(max_length=400)] = ""):
    form = {"title": title, "source_note": source_note, "permission_note": permission_note}
    title, source_note, permission_note = title.strip(), source_note.strip(), permission_note.strip()
    if not title or len(title) > 80:
        return gallery_page(request, error="Isi judul citra (maksimal 80 karakter).", form=form)
    if not source_note or not permission_note or len(source_note) > 300 or len(permission_note) > 300:
        return gallery_page(request, error="Sumber dan izin citra wajib diisi (masing-masing maksimal 300 karakter).",
                            form=form)
    content = image.file.read(cases.MAX_IMAGE_BYTES + 1)
    try:
        sample_id = jobs.add_sample_bytes(content, title, source_note, permission_note)
    except cases.InvalidImage as error:
        return gallery_page(request, error=str(error), form=form)
    auth.audit("sample_added", admin["id"], "sample", sample_id, ui.client_ip(request), {"title": title})
    return RedirectResponse(gallery_url("contoh-ditambah", len(jobs.list_all_samples()) - 1), status_code=303)


@router.post("/admin/galeri/{sample_id}/status")
def sample_status(request: Request, admin: Admin, sample_id: int, active: Annotated[bool, Form()] = False):
    if not jobs.set_sample_active(sample_id, active):
        raise HTTPException(status_code=404, detail="Citra contoh tidak ditemukan.")
    auth.audit("sample_enabled" if active else "sample_disabled", admin["id"], "sample", sample_id,
               ui.client_ip(request))
    return RedirectResponse(gallery_url("contoh-aktif" if active else "contoh-nonaktif",
                                        sample_position(sample_id)), status_code=303)


@router.post("/admin/galeri/{sample_id}/geser")
def sample_move(request: Request, admin: Admin, sample_id: int, direction: Annotated[str, Form()]):
    if direction not in ("up", "down"):
        raise HTTPException(status_code=422, detail="Arah tidak dikenal.")
    moved = jobs.move_sample(sample_id, direction)
    if not moved:
        raise HTTPException(status_code=404, detail="Citra contoh tidak ditemukan.")
    auth.audit("sample_moved", admin["id"], "sample", sample_id, ui.client_ip(request),
               {"position": moved["sort_order"] + 1})
    # Fragmen #contoh-<id>: tanpa JavaScript pun halaman kembali ke baris yang digeser, bukan ke atas.
    return RedirectResponse(f"{gallery_url('contoh-dipindah', moved['sort_order'])}#contoh-{sample_id}", status_code=303)


@router.post("/admin/galeri/{sample_id}/hapus")
def sample_delete(request: Request, admin: Admin, sample_id: int):
    position = sample_position(sample_id)
    deleted = jobs.delete_sample(sample_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Citra contoh tidak ditemukan.")
    auth.audit("sample_deleted", admin["id"], "sample", sample_id, ui.client_ip(request), {"title": deleted["title"]})
    return RedirectResponse(gallery_url("contoh-dihapus", position), status_code=303)
