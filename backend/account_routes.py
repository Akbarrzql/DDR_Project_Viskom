"""Halaman "Akun saya" untuk dokter dan admin: ganti kata sandi sendiri, dan untuk admin juga nama (PRD v2 AKN-09).

Nama, gelar, dan spesialisasi dokter hanya diubah admin di /admin/dokter, supaya gelarnya dicocokkan dengan STR.

Kedua alamat memakai isi yang sama. Middleware di backend.web menjaga peran menurut awalan alamat, dan setiap
perubahan hanya berlaku untuk pemilik sesi: id pengguna tidak pernah diterima dari formulir.
"""
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from backend import auth, ui

router = APIRouter()
SESSION_COOKIE = "fundus_session"
NOTICES = {
    "nama": "Data akun tersimpan.",
    "sandi": "Kata sandi diganti. Perangkat lain yang memakai akun ini sudah dikeluarkan.",
}


def account_page(request: Request, user: dict, error: str = "", failed_form: str = "", full_name: str | None = None):
    account = auth.get_user(user["id"])
    return ui.render(request, "admin_akun.html" if user["role"] == "admin" else "dokter_akun.html", {
        "section": "akun", "account": account, "min_password": auth.MIN_PASSWORD,
        "full_name": account["full_name"] if full_name is None else full_name,
        "notice": NOTICES.get(request.query_params.get("pesan", "")) if not error else None,
        "form_error": error, "failed_form": failed_form}, status_code=400 if error else 200)


def save(request: Request, user: dict, form: str, full_name: str, current: str, password: str, confirmation: str):
    ip = ui.client_ip(request)
    try:
        if form == "sandi":
            auth.change_password(user["id"], request.cookies.get(SESSION_COOKIE), current, password, confirmation, ip)
        else:
            form = "nama"
            auth.rename_user(user["id"], full_name, ip)
    except auth.AuthError as error:
        return account_page(request, user, str(error), form, full_name if form == "nama" else None)
    return RedirectResponse(f"{request.url.path}?pesan={form}", status_code=303)


@router.get("/dokter/akun")
def doctor_account(request: Request, user: Annotated[dict, Depends(ui.doctor)]):
    return account_page(request, user)


@router.get("/admin/akun")
def admin_account(request: Request, user: Annotated[dict, Depends(ui.admin)]):
    return account_page(request, user)


@router.post("/dokter/akun")
def save_doctor_account(request: Request, user: Annotated[dict, Depends(ui.doctor)],
                        form: Annotated[str, Form()] = "",
                        current: Annotated[str, Form()] = "", password: Annotated[str, Form()] = "",
                        confirmation: Annotated[str, Form()] = ""):
    if form != "sandi":
        raise HTTPException(status_code=403, detail="Nama dan gelar dokter hanya bisa diubah admin.")
    return save(request, user, form, "", current, password, confirmation)


@router.post("/admin/akun")
def save_admin_account(request: Request, user: Annotated[dict, Depends(ui.admin)],
                       form: Annotated[str, Form()] = "", full_name: Annotated[str, Form()] = "",
                       current: Annotated[str, Form()] = "", password: Annotated[str, Form()] = "",
                       confirmation: Annotated[str, Form()] = ""):
    return save(request, user, form, full_name, current, password, confirmation)
