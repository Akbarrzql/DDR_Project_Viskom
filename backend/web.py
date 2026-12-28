"""Aplikasi web Fundus v2: demo publik tanpa akun, workspace dokter, dan panel admin.

Tiga zona akses dijaga di middleware `access_guard` (PRD v2 AKN-05):
- publik: Beranda, /coba, /privasi, /login, /aktivasi, /reset, /api/public/*;
- dokter: /dokter/* dan /api/cases/*;
- admin: /admin/* dan /api/admin/*.
Tanpa sesi, halaman dialihkan ke /login dan API menjawab 401. Peran yang salah mendapat 403.
"""
from contextlib import asynccontextmanager
import json
import logging
import os
import secrets
import time
from typing import Annotated, Literal
from urllib.parse import urlencode, urlparse

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend import account_routes, auth, cases, db, jobs, konsultasi, konsultasi_routes, maintenance, posts, ui
from backend.ui import FRONTEND_DIR, client_ip, render, safe_next
from backend.inference import explain_query

# Contoh kalimat untuk penjelasan visual grounding di Beranda (diurai dengan aturan yang sama dengan GDINO).
# Tiap kalimat berpasangan dengan foto DDR di frontend/static/retina/ (dibuat scripts/make_home_photos.py).
GROUNDING_EXAMPLES = (("cari bercak kuning di kiri", "kuning-kiri"), ("titik merah dan perdarahan", "titik-merah"),
                      ("bercak putih di bagian atas", "putih-atas"))
GROUNDING_BOXES = json.loads((FRONTEND_DIR / "static" / "retina" / "boxes.json").read_text(encoding="utf-8"))

logger = logging.getLogger("fundus.web")
SESSION_COOKIE = account_routes.SESSION_COOKIE
RUN_WORKER = os.getenv("FUNDUS_WORKER", "1") != "0"
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init()
    auth.init_db()
    cases.init_db()
    jobs.init_db()
    posts.init_db()
    konsultasi.init_db()
    worker = None
    if RUN_WORKER:
        try:
            jobs.detector.load()
        except Exception:
            logger.exception("Model %s gagal dimuat saat startup", jobs.detector.key)
        worker = jobs.Worker()
        worker.start()
    yield
    if worker:
        worker.shutdown()


async def csrf_guard(request: Request) -> None:
    """Tolak POST/PUT/DELETE lintas situs (AKN-07).

    1. Header Origin, bila ada, harus sama dengan host aplikasi.
    2. Permintaan yang membawa sesi wajib menyertakan token CSRF lewat header X-CSRF-Token
       (fetch) atau kolom formulir `csrf`. Token diturunkan dari sesi dengan HMAC, jadi tidak bisa ditebak.
    """
    if request.method not in UNSAFE_METHODS:
        return
    origin = request.headers.get("origin")
    if origin and origin != "null":
        parsed = urlparse(origin)
        if parsed.netloc != request.headers.get("host", ""):
            raise HTTPException(status_code=403, detail="Permintaan lintas situs ditolak.")
    user = getattr(request.state, "user", None)
    if not user:
        return
    sent = request.headers.get("x-csrf-token", "")
    if not sent and request.headers.get("content-type", "").startswith(
            ("application/x-www-form-urlencoded", "multipart/form-data")):
        sent = str((await request.form()).get("csrf", ""))
    if not secrets.compare_digest(sent, user["csrf"]):
        raise HTTPException(status_code=403, detail="Sesi formulir kedaluwarsa. Muat ulang halaman lalu coba lagi.")


app = FastAPI(title="Fundus", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None,
              dependencies=[Depends(csrf_guard)])
app.mount("/static", StaticFiles(directory=FRONTEND_DIR / "static"), name="static")


def zone(path: str) -> str | None:
    if path.startswith(("/dokter", "/api/cases", "/api/patients", "/api/visits", "/api/photos", "/api/consultations")):
        return "doctor"
    if path.startswith(("/admin", "/api/admin")):
        return "admin"
    return None


def pauses_for_maintenance(request: Request) -> bool:
    """Halaman dokter, unggah, dan deteksi ditutup. API lain tetap jalan supaya editan yang terbuka bisa disimpan."""
    path = request.url.path
    return path.startswith("/dokter") or (request.method == "POST" and (path == "/api/visits" or path.endswith("/detect")))


def closed_page(request: Request, area: str, current: dict):
    response = render(request, "maintenance.html", {"area": area, "current": current,
                                                    "until": maintenance.until(current)}, status_code=503)
    response.headers["Retry-After"] = "600"
    response.headers["Cache-Control"] = "no-store"
    return response


def content_security_policy(nonce: str) -> str:
    return ("default-src 'self'; "
            f"script-src 'self' 'nonce-{nonce}'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' blob: data:; font-src 'self'; connect-src 'self'; "
            "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'")


@app.middleware("http")
async def access_guard(request: Request, call_next):
    path = request.url.path
    request.state.csp_nonce = secrets.token_urlsafe(16)
    request.state.user = None
    if not path.startswith("/static/"):
        request.state.user = auth.session_user(request.cookies.get(SESSION_COOKIE))
    required = zone(path)
    user = request.state.user
    if required and not user:
        if path.startswith("/api/"):
            response = JSONResponse({"detail": "Silakan masuk terlebih dahulu."}, status_code=401)
        else:
            target = path + ("?" + request.url.query if request.url.query else "")
            response = RedirectResponse("/login?" + urlencode({"next": target}), status_code=303)
    elif required and user["role"] != required:
        if path.startswith("/api/"):
            response = JSONResponse({"detail": "Akun Anda tidak memiliki akses ke sumber ini."}, status_code=403)
        else:
            response = render(request, "error.html", {"code": 403, "title": "Akses ditolak",
                              "message": "Halaman ini khusus untuk peran lain. Masuk dengan akun yang sesuai."},
                              status_code=403)
    elif required == "doctor" and pauses_for_maintenance(request) and (current := maintenance.closed("doctor")):
        if path.startswith("/api/"):
            response = JSONResponse({"detail": "Sedang pemeliharaan: unggah dan deteksi dijeda. Kotak yang sudah ada "
                                               "tetap bisa disimpan."}, status_code=503)
        else:
            response = closed_page(request, "doctor", current)
    else:
        response = await call_next(request)
    if not path.startswith("/static/"):
        response.headers["Content-Security-Policy"] = content_security_policy(request.state.csp_nonce)
        if user or required or path.startswith(("/api/", "/login", "/aktivasi", "/reset")):
            response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer" if path in ("/aktivasi", "/reset") else "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


# Starlette HTTPException juga menangkap 404 untuk alamat yang tidak cocok dengan rute mana pun.
@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, error: StarletteHTTPException):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": error.detail}, status_code=error.status_code, headers=error.headers)
    titles = {401: "Perlu masuk", 403: "Akses ditolak", 404: "Halaman tidak ditemukan",
              405: "Halaman tidak bisa dibuka langsung"}
    message = error.detail
    if error.status_code == 404 and message == "Not Found":
        message = "Alamat ini tidak ada. Periksa kembali tautannya atau mulai dari Beranda."
    if error.status_code == 405:
        message = "Alamat ini hanya dipakai oleh tombol di dalam aplikasi. Mulai lagi dari Beranda."
    return render(request, "error.html", {"code": error.status_code,
                  "title": titles.get(error.status_code, "Terjadi kesalahan"), "message": message},
                  status_code=error.status_code)


# --- Halaman publik --------------------------------------------------------------------------

@app.get("/")
def home(request: Request):
    return render(request, "home.html", {"settings": auth.get_settings(), "samples": jobs.list_samples(),
                                         "updates": posts.visible(("public", "all"), limit=3),
                                         "grounding_examples": [
                                             {**explain_query(query), "photo": photo, "boxes": GROUNDING_BOXES[photo]}
                                             for query, photo in GROUNDING_EXAMPLES]})


@app.get("/coba")
def try_demo(request: Request):
    settings = auth.get_settings()
    if current := maintenance.closed("public", settings):
        return closed_page(request, "public", current)
    return render(request, "coba.html", {
        "settings": settings, "samples": jobs.list_samples(),
        "max_mb": cases.MAX_IMAGE_BYTES // (1024 * 1024),
    })


@app.get("/privasi")
def privacy(request: Request):
    return render(request, "privasi.html", {"settings": auth.get_settings()})


UPDATES_PER_PAGE = 10


@app.get("/pembaruan")
def updates(request: Request, halaman: str = "1"):
    """Pembaruan untuk publik. Dokter juga melihat pembaruan khusus dokter, admin melihat semuanya."""
    audiences = posts.audiences_for(request.state.user)
    paging = ui.paginate(posts.count_visible(audiences), halaman, UPDATES_PER_PAGE)
    return render(request, "pembaruan.html", {
        "updates": posts.visible(audiences, UPDATES_PER_PAGE, paging["offset"]), "paging": paging})


@app.get("/pembaruan/{slug}")
def update_detail(request: Request, slug: str):
    post = posts.visible_by_slug(slug, posts.audiences_for(request.state.user))
    if post is None:
        raise HTTPException(status_code=404, detail="Pembaruan tidak ditemukan atau belum terbit.")
    return render(request, "pembaruan_detail.html",
                  {"post": post, "body": posts.render_markdown(post["body_md"])})


# --- API publik ------------------------------------------------------------------------------

@app.get("/api/public/notice")
def service_notice(request: Request, area: Literal["public", "doctor"] | None = None) -> dict:
    return maintenance.notice(area) if area else maintenance.request_notice(request)


@app.get("/api/public/samples")
def public_samples() -> list[dict]:
    return [{**sample, "thumb_url": f"/api/public/samples/{sample['id']}/thumb",
             "image_url": f"/api/public/samples/{sample['id']}/image"} for sample in jobs.list_samples()]


@app.get("/api/public/samples/{sample_id}/{kind}")
def public_sample_file(sample_id: int, kind: str):
    if kind not in ("image", "thumb"):
        raise HTTPException(status_code=404, detail="Citra contoh tidak ditemukan.")
    path = jobs.sample_file(sample_id, thumb=kind == "thumb")
    if path is None:
        raise HTTPException(status_code=404, detail="Citra contoh tidak ditemukan.")
    return FileResponse(path, headers={"Cache-Control": "public, max-age=3600"})


@app.post("/api/public/jobs", status_code=201)
def public_detect(request: Request, sample_id: Annotated[int | None, Form()] = None,
                  consent: Annotated[bool, Form()] = False,
                  image: Annotated[UploadFile | None, File()] = None) -> dict:
    """Buat job demo untuk citra contoh, atau untuk unggahan yang sudah disetujui pengunjung (PUB-03/04)."""
    content = None
    if image is not None and image.filename:
        if not consent:
            raise HTTPException(status_code=422, detail="Centang persetujuan sebelum mengunggah foto.")
        content = image.file.read(cases.MAX_IMAGE_BYTES + 1)
    elif sample_id is None:
        raise HTTPException(status_code=422, detail="Pilih foto contoh atau unggah foto retina Anda.")
    try:
        job_id, token = jobs.create_public_job(client_ip(request), sample_id=None if content else sample_id,
                                               content=content)
    except jobs.QuotaError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except cases.InvalidImage as error:
        raise HTTPException(status_code=413 if content and len(content) > cases.MAX_IMAGE_BYTES else 422,
                            detail=str(error)) from error
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"job_id": job_id, "token": token}


@app.get("/api/public/jobs/{job_id}")
def public_job(job_id: str, request: Request) -> dict:
    view = jobs.public_job_view(job_id, request.headers.get("x-job-token", ""))
    if view is None:
        raise HTTPException(status_code=404, detail="Hasil tidak ditemukan atau sudah dihapus otomatis.")
    return view


@app.get("/api/ready")
def readiness(response: Response) -> dict:
    status = jobs.worker_status()
    ready = jobs.detector.ready and (status["worker_alive"] or not RUN_WORKER)
    if not ready:
        response.status_code = 503
    return {"ready": ready, "database": True, "model": jobs.detector.key, **status}


# --- Akun ------------------------------------------------------------------------------------

def start_session(response: Response, request: Request, token: str, role: str) -> None:
    max_age = auth.ADMIN_IDLE_SECONDS if role == "admin" else auth.DOCTOR_SESSION_SECONDS
    response.set_cookie(SESSION_COOKIE, token, max_age=max_age if role == "doctor" else None, httponly=True,
                        secure=request.url.scheme == "https" or os.getenv("FUNDUS_SECURE_COOKIE") == "1",
                        samesite="lax", path="/")


@app.get("/login")
def login(request: Request, next: str = ""):
    user = request.state.user
    if user:
        return RedirectResponse(safe_next(next, user["role"]), status_code=303)
    return render(request, "login.html", {"next": next})


@app.post("/login")
def authenticate(request: Request, email: Annotated[str, Form()], password: Annotated[str, Form()],
                 next: Annotated[str, Form()] = ""):
    try:
        token, user = auth.sign_in(email, password, client_ip(request))
    except auth.AuthError as error:
        return render(request, "login.html", {"next": next, "email": email, "error": str(error)}, status_code=401)
    response = RedirectResponse(safe_next(next, user["role"]), status_code=303)
    start_session(response, request, token, user["role"])
    return response


@app.get("/logout")
def logout_page():
    """Alamat keluar yang dibuka langsung (dimuat ulang atau dari riwayat): jangan mengubah sesi, cukup arahkan.
    /login meneruskan pengguna yang masih masuk ke dashboard masing-masing."""
    return RedirectResponse("/login", status_code=303)


@app.post("/logout")
def logout(request: Request):
    auth.sign_out(request.cookies.get(SESSION_COOKIE))
    response = RedirectResponse("/login?status=keluar", status_code=303)
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


def time_left(owner: dict | None) -> str:
    """Sisa waktu tautan, misalnya "71 jam" atau "25 menit"."""
    minutes = max(1, (owner["token_expires_at"] - int(time.time())) // 60) if owner else 0
    return f"{minutes // 60} jam" if minutes >= 60 else f"{minutes} menit"


TOKEN_PAGES = {"/aktivasi": ("invite", "Aktifkan akun dokter"), "/reset": ("reset", "Atur ulang kata sandi")}


@app.get("/aktivasi")
@app.get("/reset")
def token_form(request: Request, token: str = ""):
    purpose, title = TOKEN_PAGES[request.url.path]
    owner = auth.token_owner(token, purpose)
    return render(request, "account.html", {"purpose": purpose, "title": title, "token": token if owner else "",
                                            "owner": owner, "remaining": time_left(owner)}, status_code=200 if owner else 410)


@app.post("/aktivasi")
@app.post("/reset")
def token_submit(request: Request, token: Annotated[str, Form()], password: Annotated[str, Form()],
                 confirmation: Annotated[str, Form()]):
    purpose, title = TOKEN_PAGES[request.url.path]
    owner = auth.token_owner(token, purpose)
    try:
        auth.redeem_token(token, purpose, password, confirmation, client_ip(request))
    except auth.AuthError as error:
        return render(request, "account.html", {"purpose": purpose, "title": title, "token": token if owner else "",
                                                "owner": owner, "remaining": time_left(owner),
                                                "error": str(error)}, status_code=400)
    response = RedirectResponse("/login?status=" + ("aktif" if purpose == "invite" else "reset"), status_code=303)
    # Bila tautan dibuka di browser yang sedang masuk (misalnya admin yang baru mengundang),
    # akhiri sesi itu. Tanpa ini /login langsung mengalihkan ke panel admin dan dokter tidak bisa masuk.
    if getattr(request.state, "user", None):
        auth.sign_out(request.cookies.get(SESSION_COOKIE))
        response.delete_cookie(SESSION_COOKIE, path="/")
    return response


# Alamat lama v1 tetap bekerja.
@app.get("/demo")
def legacy_demo(case: str | None = None):
    return RedirectResponse(f"/dokter/kasus/{case}" if case else "/dokter/kasus/baru", status_code=301)


@app.get("/cases")
def legacy_cases():
    return RedirectResponse("/dokter/kasus", status_code=301)


@app.get("/review/{case_id}")
def legacy_review(case_id: str):
    return RedirectResponse(f"/dokter/kasus/{case_id}", status_code=301)


from backend import admin_routes, doctor_routes  # noqa: E402  (router memakai objek di atas)

app.include_router(doctor_routes.router)
app.include_router(konsultasi_routes.router)
app.include_router(admin_routes.router)
app.include_router(account_routes.router)
