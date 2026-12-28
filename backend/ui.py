"""Template bersama dan penjaga akses untuk semua router."""
import re
import time
from datetime import date
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.templating import Jinja2Templates

from backend import auth, cases, posts
from backend.icons import icon

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
templates = Jinja2Templates(directory=FRONTEND_DIR / "templates")
templates.env.globals.update(icon=icon, status_labels=cases.STATUS_LABELS, eyes=cases.EYES,
                             post_categories=posts.CATEGORIES, post_audiences=posts.AUDIENCES)
templates.env.filters["datetime"] = lambda ts: time.strftime("%d-%m-%Y %H:%M", time.localtime(ts)) if ts else "—"
templates.env.filters["clock"] = lambda ts: time.strftime("%H.%M", time.localtime(ts))
templates.env.filters["doctor_name"] = auth.doctor_name
templates.env.filters["chat_time"] = lambda ts: chat_time(ts)
templates.env.filters["date"] = lambda ts: format_date(ts)
templates.env.filters["date_input"] = lambda ts: time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else ""
templates.env.filters["initials"] = lambda name: "".join(
    word[0] for word in [w for w in (name or "").split("@")[0].split() if not w.endswith(".")][:2]).upper() or "?"
templates.env.filters["visit_date"] = lambda iso: visit_date(iso)
templates.env.filters["visit_short"] = lambda iso: visit_date(iso, 3)
MONTHS = ("Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober",
          "November", "Desember")


def format_date(ts) -> str:
    if not ts:
        return "—"
    moment = time.localtime(ts)
    return f"{moment.tm_mday} {MONTHS[moment.tm_mon - 1]} {moment.tm_year}"


def chat_time(ts) -> str:
    """Waktu ringkas di daftar percakapan: jam bila hari ini, lalu "Kemarin", lalu tanggal."""
    day, today = date.fromtimestamp(ts), date.today()
    if day == today:
        return time.strftime("%H.%M", time.localtime(ts))
    if (today - day).days == 1:
        return "Kemarin"
    return f"{day.day} {MONTHS[day.month - 1][:3]}" + (f" {day.year}" if day.year != today.year else "")


def visit_date(iso: str | None, month_length: int | None = None) -> str:
    """Tanggal kunjungan "2026-06-22" jadi "22 Juni 2026", atau "22 Jun 2026" bila month_length 3."""
    if not iso:
        return "—"
    day = date.fromisoformat(iso)
    return f"{day.day} {MONTHS[day.month - 1][:month_length]} {day.year}"


LESION_TYPES = [
    ("MA", "Mikroaneurisma", "Titik merah kecil pada retina."),
    ("HE", "Perdarahan", "Bercak merah yang lebih besar."),
    ("EX", "Eksudat keras", "Bercak kuning berbatas jelas."),
    ("SE", "Eksudat lunak", "Bercak putih seperti kapas."),
]
templates.env.globals["lesion_types"] = LESION_TYPES


def render(request: Request, name: str, context: dict | None = None, status_code: int = 200):
    return templates.TemplateResponse(request=request, name=name, context=context or {}, status_code=status_code)


def paginate(total: int, page: str | int, per_page: int) -> dict:
    """Nomor halaman yang dijepit ke rentang yang ada (isian bukan angka jadi 1), plus offset untuk kueri."""
    text = str(page).strip()
    number = int(text) if text.isdecimal() and len(text) < 10 else 1
    pages = max(1, -(-total // per_page))
    number = min(max(1, number), pages)
    return {"page": number, "pages": pages, "total": total, "offset": (number - 1) * per_page, "per_page": per_page,
            "first": (number - 1) * per_page + 1 if total else 0, "last": min(number * per_page, total)}


def client_ip(request: Request) -> str | None:
    # Di belakang Caddy, uvicorn dijalankan dengan --proxy-headers sehingga request.client sudah IP asli.
    return request.client.host if request.client else None


def current_user(request: Request, role: str) -> dict:
    """Pengguna yang sudah dijamin middleware memiliki peran ini (dipakai sebagai lapisan kedua)."""
    user = getattr(request.state, "user", None)
    if not user:
        raise HTTPException(status_code=401, detail="Silakan masuk terlebih dahulu.")
    if user["role"] != role:
        raise HTTPException(status_code=403, detail="Akun Anda tidak memiliki akses ke halaman ini.")
    return user


def doctor(request: Request) -> dict:
    return current_user(request, "doctor")


def admin(request: Request) -> dict:
    return current_user(request, "admin")


def safe_next(value: str, role: str) -> str:
    home = "/dokter" if role == "doctor" else "/admin"
    if re.fullmatch(rf"{home}(/[A-Za-z0-9_\-/]*)?(\?[A-Za-z0-9=&_\-]*)?", value or ""):
        return value
    return home
