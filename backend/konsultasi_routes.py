"""Halaman dan API konsultasi antar dokter. Aturan aksesnya ada di backend.konsultasi."""
from typing import Annotated, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from backend import auth, cases, konsultasi, ui

router = APIRouter()
Doctor = Annotated[dict, Depends(ui.doctor)]
PAGE_SIZE = 10
PEER_PAGE_SIZE = 9  # tiga baris kartu


def consult_or_404(consult_id: str, doctor: dict) -> dict:
    consult = konsultasi.get(consult_id, doctor["id"])
    if consult is None:
        raise HTTPException(status_code=404, detail="Konsultasi tidak ditemukan. Fotonya mungkin sudah dihapus pemiliknya.")
    return consult


def refuse(error: ValueError) -> HTTPException:
    return HTTPException(status_code=409 if isinstance(error, konsultasi.Conflict) else 422, detail=str(error))


def log(action: str, doctor: dict, consult: dict, request: Request) -> None:
    # Log audit terbaca admin: hanya nama rekan yang dicatat, tanpa pasien dan tanpa isi percakapan.
    auth.audit(action, doctor["id"], "consult", consult["id"], ui.client_ip(request), {"name": consult["other"]["name"]})


def photo_option(case: dict) -> dict:
    return {"case_id": case["id"], "name": case["patient_name"] or case["patient_rm"], "rm": case["patient_rm"],
            "eye": f'Mata {cases.EYES[case["eye"]].lower()}', "date": ui.visit_date(case["visit_date"], 3),
            "birth_year": case["patient_birth_year"], "thumb_url": f'/api/cases/{case["id"]}/thumb',
            "image_url": f'/api/cases/{case["id"]}/image'}


def photo_payload(photo: dict) -> dict:
    return {**photo, "eye": f'Mata {cases.EYES[photo["eye"]].lower()}', "date": ui.visit_date(photo["visit_date"], 3)}


def thread(consult: dict, after: int = 0) -> dict:
    items = konsultasi.messages(consult, after)
    # Permintaan yang belum dijawab tetap dihitung di menu samping walau sudah dibuka.
    if items and not (consult["role"] == "peer" and consult["status"] == "pending"):
        konsultasi.mark_seen(consult, items[-1]["id"])
    return {"status": consult["status"], "messages": items,
            "photos": [photo_payload(photo) for photo in konsultasi.photos(consult, items)]}


# --- Halaman ---------------------------------------------------------------------------------

@router.get("/dokter/konsultasi")
def consult_list(request: Request, doctor: Doctor, tampil: str = "", halaman: str = "1", q: str = "",
                 hal_dokter: str = "1", kasus: str = ""):
    tab = "selesai" if tampil == "selesai" else "berjalan"
    search = q.strip()[:80]
    paging = ui.paginate(konsultasi.count(doctor["id"], tab), halaman, PAGE_SIZE)
    peer_paging = ui.paginate(konsultasi.count_peers(doctor["id"], search), hal_dokter, PEER_PAGE_SIZE)
    case = cases.get_case(kasus, doctor["id"]) if kasus else None
    if case and not case["patient_id"]:
        case = None
    waiting = konsultasi.requests(doctor["id"])
    for item in waiting:
        item["photo"] = konsultasi.photo(item, item["case_id"])
    # Tiap daftar mempertahankan keadaan daftar yang lain saat halamannya diganti.
    keep = {**({"kasus": case["id"]} if case else {})}
    tab_query = {**({"tampil": tab} if tab == "selesai" else {})}
    peer_query = {**({"q": search} if search else {})}
    return ui.render(request, "konsultasi.html", {
        "requests": waiting, "chats": konsultasi.list_page(doctor["id"], tab, PAGE_SIZE, paging["offset"]),
        "tab": tab, "paging": paging, "chat_query": {**keep, **peer_query, **tab_query},
        "peers": konsultasi.list_peers(doctor["id"], search, PEER_PAGE_SIZE, peer_paging["offset"]),
        "peer_paging": peer_paging, "peer_query": {**keep, **tab_query, **peer_query}, "search": search,
        "tab_query": tab_query, "case": photo_option(case) if case else None,
        "available": bool(auth.get_user(doctor["id"])["accepts_consults"])})


@router.post("/dokter/konsultasi/status")
def change_availability(doctor: Doctor, tersedia: Annotated[str, Form()] = "0"):
    konsultasi.set_available(doctor["id"], tersedia == "1")
    return RedirectResponse("/dokter/konsultasi", status_code=303)


@router.get("/dokter/konsultasi/baru")
def new_consult(request: Request, doctor: Doctor, dokter: str = "", kasus: str = ""):
    peer = konsultasi.get_peer(doctor["id"], int(dokter)) if dokter.isdecimal() and len(dokter) < 10 else None
    if peer is None:
        query = "?" + urlencode({"kasus": kasus}) if kasus else ""
        return RedirectResponse(f"/dokter/konsultasi{query}#pilih-dokter", status_code=303)
    options = konsultasi.shareable(doctor["id"])
    if kasus and kasus not in {case["id"] for case in options}:
        chosen = cases.get_case(kasus, doctor["id"])
        if chosen and chosen["patient_id"]:
            options = [chosen, *options[:5]]
    return ui.render(request, "konsultasi_baru.html", {
        "peer": peer, "photos": [photo_option(case) for case in options], "selected": kasus,
        "max_question": konsultasi.MAX_QUESTION})


@router.get("/dokter/konsultasi/{consult_id}")
def consult_room(request: Request, consult_id: str, doctor: Doctor):
    consult = consult_or_404(consult_id, doctor)
    return ui.render(request, "konsultasi_ruang.html", {
        "consult": consult, "thread": {**thread(consult), "id": consult["id"], "role": consult["role"],
                                       "other": consult["other"]["name"]},
        "max_message": konsultasi.MAX_MESSAGE, "max_summary": konsultasi.MAX_SUMMARY})


# --- API -------------------------------------------------------------------------------------

@router.get("/api/consultations/unread")
def unread(doctor: Doctor) -> dict:
    return {"count": konsultasi.unread(doctor["id"])}


@router.get("/api/consultations/shareable")
def shareable(doctor: Doctor, q: Annotated[str, Query(max_length=80)] = "") -> list[dict]:
    return [photo_option(case) for case in konsultasi.shareable(doctor["id"], q)]


class ConsultIn(BaseModel):
    doctor_id: int
    case_id: Annotated[str, Field(max_length=64)]
    question: Annotated[str, Field(max_length=5000)]
    show_name: bool = False


@router.post("/api/consultations", status_code=201)
def create(body: ConsultIn, doctor: Doctor, request: Request) -> dict:
    try:
        consult_id = konsultasi.create(doctor["id"], body.doctor_id, body.case_id, body.question, body.show_name)
    except (konsultasi.InvalidConsult, konsultasi.Conflict) as error:
        raise refuse(error) from error
    consult = consult_or_404(consult_id, doctor)
    log("consult_requested", doctor, consult, request)
    return {"url": consult["url"]}


class AnswerIn(BaseModel):
    accept: bool


@router.post("/api/consultations/{consult_id}/answer")
def answer(consult_id: str, body: AnswerIn, doctor: Doctor, request: Request) -> dict:
    consult = consult_or_404(consult_id, doctor)
    try:
        konsultasi.answer(consult, body.accept)
    except konsultasi.Conflict as error:
        raise refuse(error) from error
    log("consult_accepted" if body.accept else "consult_declined", doctor, consult, request)
    return {"url": consult["url"]}


class FinishIn(BaseModel):
    summary: Annotated[str, Field(max_length=5000)] = ""


@router.post("/api/consultations/{consult_id}/finish")
def finish(consult_id: str, body: FinishIn, doctor: Doctor, request: Request) -> dict:
    consult = consult_or_404(consult_id, doctor)
    try:
        status = konsultasi.finish(consult, body.summary)
    except (konsultasi.InvalidConsult, konsultasi.Conflict) as error:
        raise refuse(error) from error
    log(f"consult_{status}", doctor, consult, request)
    return {"status": status}


@router.get("/api/consultations/{consult_id}/messages")
def read_messages(consult_id: str, doctor: Doctor, after: Annotated[int, Query(ge=0)] = 0) -> dict:
    return thread(consult_or_404(consult_id, doctor), after)


class MessageIn(BaseModel):
    text: Annotated[str, Field(max_length=5000)] = ""
    case_id: Annotated[str | None, Field(max_length=64)] = None


@router.post("/api/consultations/{consult_id}/messages", status_code=204)
def send_message(consult_id: str, body: MessageIn, doctor: Doctor, request: Request) -> Response:
    consult = consult_or_404(consult_id, doctor)
    try:
        konsultasi.send(consult, doctor["id"], body.text, body.case_id)
    except (konsultasi.InvalidConsult, konsultasi.Conflict) as error:
        raise refuse(error) from error
    if body.case_id:
        log("consult_photo_shared", doctor, consult, request)
    return Response(status_code=204)


@router.get("/api/consultations/{consult_id}/photos/{case_id}/{kind}")
def shared_photo(consult_id: str, case_id: str, kind: Literal["image", "thumb"], doctor: Doctor, request: Request):
    consult = consult_or_404(consult_id, doctor)
    case = konsultasi.shared_case(consult, case_id)
    path = cases.UPLOAD_DIR / case["storage_name"] if case else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Foto tidak ditemukan atau aksesnya sudah berakhir.")
    if konsultasi.note_opened(consult, case_id):
        log("consult_photo_opened", doctor, consult, request)
    headers = {"Cache-Control": "private, no-store"}
    if kind == "image":
        return FileResponse(path, headers=headers)
    return Response(cases.thumbnail(path), media_type="image/jpeg", headers=headers)


def consult_unread(request: Request) -> int:
    """Angka di menu Konsultasi. Dihitung hanya saat halaman dokter dirender."""
    user = getattr(request.state, "user", None)
    return konsultasi.unread(user["id"]) if user and user["role"] == "doctor" else 0


ui.templates.env.globals["consult_unread"] = consult_unread
