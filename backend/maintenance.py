"""Mode pemeliharaan: menutup Coba deteksi dan/atau ruang kerja dokter sementara aplikasi tetap hidup.

Alurnya: terjadwal (pita pemberitahuan) -> berlangsung (halaman pemeliharaan) -> selesai otomatis atau
diakhiri admin. Admin selalu bisa masuk. Bila server benar-benar dimatikan, aplikasi ini tidak bisa menampilkan apa pun.
Semua jam memakai WIB, apa pun zona waktu server.
"""
import time
from datetime import datetime, timedelta, timezone

from backend import auth, ui

WIB = timezone(timedelta(hours=7))
AUDIENCES = {"all": "Publik dan dokter", "public": "Publik", "doctor": "Dokter"}
STARTS = {"now": "Sekarang", "later": "Nanti"}
DURATIONS = {"30": "30 menit", "60": "1 jam", "120": "2 jam", "0": "Sampai saya akhiri"}


class MaintenanceError(ValueError):
    """Pesan untuk ditampilkan apa adanya kepada admin."""


def label(moment: float, reference: float | None = None) -> str:
    """'28 Desember 2026 pukul 22.00 WIB', atau cukup jamnya bila sehari dengan `reference`."""
    day = datetime.fromtimestamp(moment, WIB)
    clock = f"pukul {day:%H.%M} WIB"
    if reference is not None and datetime.fromtimestamp(reference, WIB).date() == day.date():
        return clock
    return f"{day.day} {ui.MONTHS[day.month - 1]} {day.year} {clock}"


def status(settings: dict | None = None) -> dict:
    settings = settings or auth.get_settings()
    now = time.time()
    scope, start, end = settings["maintenance_scope"], settings["maintenance_start"], settings["maintenance_end"]
    result = {"scope": scope, "start": start, "end": end, "message": settings["maintenance_message"], "state": "off"}
    if scope in AUDIENCES and not (end and now >= end):
        result["state"] = "active" if now >= start else "scheduled"
    # Saklar lama "demo publik dimatikan" tetap dihormati sampai admin membukanya kembali.
    if not settings["public_demo_enabled"] and result["state"] != "active":
        result.update(scope="public", state="active", start=0, end=0)
    return result


def affects(current: dict, area: str) -> bool:
    return current["state"] != "off" and current["scope"] in ("all", area)


def closed(area: str, settings: dict | None = None) -> dict | None:
    """Keadaan pemeliharaan bila `area` ('public' atau 'doctor') sedang ditutup."""
    current = status(settings)
    return current if current["state"] == "active" and affects(current, area) else None


def until(current: dict) -> str:
    return f"Diperkirakan selesai {label(current['end'], time.time())}." if current["end"] else ""


def notice(area: str) -> dict:
    """Isi pita pemberitahuan untuk 'public', 'doctor', atau 'admin'."""
    current = status()
    if current["state"] == "off" or (area != "admin" and not affects(current, area)):
        return {"state": "off", "text": ""}
    active = current["state"] == "active"
    if area == "admin":
        who = AUDIENCES[current["scope"]].lower()
        text = f"Pemeliharaan sedang berlangsung untuk {who}." if active else \
            f"Pemeliharaan untuk {who} dijadwalkan {label(current['start'])}."
    elif active:
        what = "Unggah dan deteksi dijeda. Kotak yang sedang Anda edit tetap bisa disimpan." if area == "doctor" else \
            "Coba deteksi ditutup sementara."
        text = f"Sedang pemeliharaan. {what} {until(current)}".strip()
    else:
        what = "Ruang kerja dokter ditutup sementara, simpan pekerjaan Anda sebelum itu." if area == "doctor" else \
            "Coba deteksi ditutup sementara."
        text = f"Pemeliharaan {label(current['start'])}. {what}"
    return {"state": current["state"], "text": text}


def request_notice(request) -> dict:
    user = getattr(request.state, "user", None)
    return notice(user["role"] if user else "public")


def begin(actor_id: int, scope: str, when: str, day: str, clock: str, minutes: str, message: str,
          ip: str | None = None) -> None:
    if scope not in AUDIENCES or when not in STARTS or minutes not in DURATIONS:
        raise MaintenanceError("Pilih siapa yang terdampak, kapan mulai, dan lamanya.")
    start = int(time.time())
    if when == "later":
        try:
            chosen = datetime.strptime(f"{day} {clock}", "%Y-%m-%d %H:%M").replace(tzinfo=WIB)
        except ValueError as error:
            raise MaintenanceError("Isi tanggal dan jam mulai.") from error
        if chosen.timestamp() <= start:
            raise MaintenanceError("Waktu mulai sudah lewat. Pilih waktu nanti, atau pilih Sekarang.")
        start = int(chosen.timestamp())
    auth.update_settings(actor_id, {
        "maintenance_scope": scope, "maintenance_start": start,
        "maintenance_end": start + int(minutes) * 60 if minutes != "0" else 0,
        "maintenance_message": message.strip() or auth.DEFAULT_SETTINGS["maintenance_message"],
        "public_demo_enabled": True}, ip)


def finish(actor_id: int, ip: str | None = None) -> None:
    auth.update_settings(actor_id, {"maintenance_scope": "none", "maintenance_start": 0, "maintenance_end": 0,
                                    "public_demo_enabled": True}, ip)


ui.templates.env.globals["service_notice"] = request_notice
