"""Workspace dokter: dasbor, kasus milik sendiri, editor, dan deteksi (PRD v2 §5.3).

Middleware di backend.web sudah menolak pengunjung tanpa sesi dokter. Setiap route di sini juga meminta
`ui.doctor` dan meneruskan id dokter ke lapisan data, sehingga kasus dokter lain selalu 404.
"""
import json
from itertools import groupby
import logging
import os
from typing import Annotated, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request as InferenceRequest, urlopen

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from backend import auth, cases, exports, jobs, konsultasi, patients, posts, retina, ui
from backend.inference import MODELS, InvalidQuery, explain_query

logger = logging.getLogger("fundus.doctor")
router = APIRouter()
Doctor = Annotated[dict, Depends(ui.doctor)]
INFERENCE_URL = os.getenv("FUNDUS_INFERENCE_URL", "").rstrip("/")
HISTORY_PAGE_SIZE = 10
PATIENT_PAGE_SIZE = 10


def case_or_404(case_id: str, doctor: dict) -> dict:
    case = cases.get_case(case_id, doctor["id"])
    if case is None:
        raise HTTPException(status_code=404, detail="Kasus tidak ditemukan.")
    return case


def patient_or_404(patient_id: str, doctor: dict) -> dict:
    patient = patients.get(patient_id, doctor["id"])
    if patient is None:
        raise HTTPException(status_code=404, detail="Pasien tidak ditemukan.")
    return patient


def case_payload(case: dict) -> dict:
    result = {key: value for key, value in case.items() if key not in ("storage_name", "owner_id")}
    result["title"] = cases.title(case)
    result["image_url"] = f'/api/cases/{case["id"]}/image'
    result["thumb_url"] = f'/api/cases/{case["id"]}/thumb'
    result["review_url"] = f'/dokter/kasus/{case["id"]}'
    result["uploaded_label"] = exports.local_time(case["uploaded_at"])
    result["status_label"] = cases.STATUS_LABELS.get(case["status"], case["status"])
    return result


def patient_payload(patient: dict) -> dict:
    return {"id": patient["id"], "name": patient["name"], "rm": patient["rm"], "birth_year": patient["birth_year"],
            "url": f'/dokter/pasien/{patient["id"]}'}


def link_context(doctor: dict) -> dict:
    """Isi dialog "Hubungkan ke pasien" di riwayat dan halaman kasus."""
    return {"patient_options": patients.options(doctor["id"]), "today": patients.today().isoformat()}


def available_models() -> dict:
    if auth.get_settings()["doctor_gdino_enabled"]:
        return MODELS
    return {"yolo": MODELS["yolo"]}


# --- Halaman ---------------------------------------------------------------------------------

@router.get("/dokter")
def dashboard(request: Request, doctor: Doctor):
    counts = cases.status_counts(doctor["id"])
    return ui.render(request, "dokter.html", {
        "recent": [case_payload(case) for case in cases.list_cases(doctor["id"], limit=5)],
        "counts": counts, "total": sum(counts.values()),
        "updates": posts.visible(("doctor", "all"), limit=3),
    })


@router.get("/dokter/pasien")
def patient_list(request: Request, doctor: Doctor, q: str = "", saring: str = "", halaman: str = "1"):
    search, waiting = q.strip()[:80], saring == "belum"
    paging = ui.paginate(patients.count(doctor["id"], search, waiting), halaman, PATIENT_PAGE_SIZE)
    return ui.render(request, "pasien.html", {
        "patients": patients.list_page(doctor["id"], search, waiting, PATIENT_PAGE_SIZE, paging["offset"]),
        "paging": paging, "search": search, "waiting": waiting, "unlinked": cases.count_unlinked(doctor["id"]),
        "page_query": {**({"q": search} if search else {}), **({"saring": "belum"} if waiting else {})},
        "today": patients.today().isoformat(),
    })


@router.get("/dokter/pasien/{patient_id}")
def patient_page(request: Request, patient_id: str, doctor: Doctor):
    patient = patient_or_404(patient_id, doctor)
    visits = patients.visits(patient_id, doctor["id"])
    for visit in visits:
        visit["photos"] = {eye: case_payload(case) for eye, case in visit["photos"].items()}
    return ui.render(request, "pasien_detail.html", {
        "patient": patient, "visits": visits, "today": patients.today().isoformat(),
        "comparable": any(sum(eye in visit["photos"] for visit in visits) > 1 for eye in ("right", "left"))})


@router.get("/dokter/pasien/{patient_id}/bandingkan")
def compare_visits(request: Request, patient_id: str, doctor: Doctor, mata: str = "", lama: str = "", baru: str = ""):
    patient = patient_or_404(patient_id, doctor)
    result = patients.comparison(patient_id, doctor["id"], patients.EYE_SLUGS.get(mata), lama, baru)
    if result["ready"]:
        result.update({side: case_payload(result[side]) for side in ("older", "newer")})
    return ui.render(request, "bandingkan.html", {"patient": patient, "comparison": result,
                                                  "eye_slugs": patients.EYE_SLUGS})


@router.get("/dokter/kasus")
def history(request: Request, doctor: Doctor, halaman: str = "1", pasien: str = ""):
    unlinked_total = cases.count_unlinked(doctor["id"])
    unlinked = pasien == "belum"
    total = unlinked_total if unlinked else sum(cases.status_counts(doctor["id"]).values())
    paging = ui.paginate(cases.count_groups(doctor["id"], unlinked), halaman, HISTORY_PAGE_SIZE)
    groups = []
    for items in cases.list_groups(doctor["id"], HISTORY_PAGE_SIZE, paging["offset"], unlinked):
        items = [case_payload(case) for case in items]
        visits = [{"date": day, "photos": list(photos)} for day, photos in groupby(items, key=lambda case: case["visit_date"])]
        groups.append({"patient": items[0] if items[0]["patient_id"] else None, "photos": len(items), "visits": visits,
                       "waiting": sum(case["status"] != "reviewed" for case in items)})
    return ui.render(request, "cases.html", {
        "groups": groups, "paging": paging, "total": total, "patient_total": cases.count_groups(doctor["id"]) - unlinked_total, "unlinked": unlinked, "unlinked_total": unlinked_total,
        "page_query": {"pasien": "belum"} if unlinked else {}, **link_context(doctor),
    })


@router.get("/dokter/kasus/baru")
def new_case(request: Request, doctor: Doctor, pasien: str = "", tanggal: str = ""):
    try:
        day = cases.validate_visit(tanggal, "right")
    except cases.InvalidImage:
        day = patients.today().isoformat()
    return ui.render(request, "kunjungan_baru.html", {
        **link_context(doctor), "selected": pasien, "visit_date": day,
        "patient": patients.get(pasien, doctor["id"]) if pasien else None,
        "max_mb": cases.MAX_IMAGE_BYTES // (1024 * 1024)})


@router.get("/dokter/kasus/{case_id}")
def workspace(request: Request, case_id: str, doctor: Doctor):
    case = case_or_404(case_id, doctor)
    models = available_models()
    # Langkah berikutnya setelah tinjauan: mata sebelahnya dari kunjungan yang sama, lalu pemeriksaan selesai.
    siblings = cases.list_patient_cases(case["patient_id"], doctor["id"]) if case["patient_id"] else []
    sibling = next((item for item in siblings if item["visit_date"] == case["visit_date"] and item["eye"] != case["eye"]), None)
    other_eye = sibling if sibling and sibling["status"] != "reviewed" else None
    return ui.render(request, "demo.html", {
        "case": case_payload(case), "annotations": cases.get_annotations(case_id),
        "other_eye": other_eye and case_payload(other_eye), "reviewable": cases.reviewable(case),
        "both_eyes": bool(sibling), **link_context(doctor),
        "prediction": cases.latest_prediction(case_id), "consults": konsultasi.for_case(case_id, doctor["id"]),
        "models": models, "active_model": jobs.detector.key if jobs.detector.key in models else "yolo",
        "max_annotations": cases.MAX_ANNOTATIONS,
        # Datang langsung dari unggahan: menu dan tautan kembali tetap di alur deteksi, bukan riwayat.
        "fresh": request.query_params.get("baru") == "1",
    })


# --- API pasien dan kunjungan ----------------------------------------------------------------

class PatientIn(BaseModel):
    name: Annotated[str, Field(max_length=200)]
    rm: Annotated[str, Field(max_length=100)]
    birth_year: Annotated[str, Field(max_length=10)]


@router.post("/api/patients", status_code=201)
def create_patient(body: PatientIn, doctor: Doctor) -> dict:
    try:
        return patient_payload(patients.create(doctor["id"], body.name, body.rm, body.birth_year))
    except patients.InvalidPatient as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except patients.Conflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.put("/api/patients/{patient_id}")
def update_patient(patient_id: str, body: PatientIn, doctor: Doctor) -> dict:
    patient_or_404(patient_id, doctor)
    try:
        return patient_payload(patients.update(patient_id, doctor["id"], body.name, body.rm, body.birth_year))
    except patients.InvalidPatient as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except patients.Conflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.delete("/api/patients/{patient_id}", status_code=204)
def delete_patient(patient_id: str, doctor: Doctor, request: Request, foto: int = 0) -> Response:
    patient_or_404(patient_id, doctor)
    try:
        photo_ids = patients.delete(patient_id, doctor["id"], foto)
    except patients.Conflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    # Nama dan nomor rekam medis sengaja tidak dicatat: log audit terbaca admin.
    for case_id in photo_ids:
        auth.audit("case_deleted", doctor["id"], "case", case_id, ui.client_ip(request))
    auth.audit("patient_deleted", doctor["id"], "patient", patient_id, ui.client_ip(request))
    return Response(status_code=204)


@router.get("/api/patients/{patient_id}/export")
def export_visit(patient_id: str, doctor: Doctor, tanggal: str) -> Response:
    """Laporan satu kunjungan: mata kanan dan kiri dalam satu PDF."""
    patient_or_404(patient_id, doctor)
    photos = [case for case in cases.list_patient_cases(patient_id, doctor["id"]) if case["visit_date"] == tanggal]
    if not photos:
        raise HTTPException(status_code=404, detail="Kunjungan tidak ditemukan.")
    stem = exports.file_stem(photos[0])
    if len(photos) > 1:
        stem = stem.rsplit("-", 1)[0] + "-kedua-mata"
    try:
        return Response(exports.report_pdf(photos), media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="{stem}.pdf"', "Cache-Control": "private, no-store"})
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Berkas citra tidak ditemukan.") from error


@router.post("/api/photos/check")
def check_photo(doctor: Doctor, image: Annotated[UploadFile, File()]) -> dict:
    """Peringatan salah unggah di formulir Deteksi baru. Hanya saran: fotonya tidak disimpan dan dokter boleh tetap memakainya."""
    try:
        cleaned = cases.clean_image(image.file.read(cases.MAX_IMAGE_BYTES + 1))[0]
    except cases.InvalidImage as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"retina": retina.looks_like_retina(cleaned)}


@router.post("/api/visits", status_code=201)
def upload_visit(doctor: Doctor, patient_id: Annotated[str, Form()], visit_date: Annotated[str, Form()],
                 image_right: Annotated[UploadFile | None, File()] = None,
                 image_left: Annotated[UploadFile | None, File()] = None,
                 note: Annotated[str, Form()] = "") -> list[dict]:
    """Foto satu kunjungan, satu atau dua mata. Tersimpan semua atau tidak sama sekali."""
    patient_or_404(patient_id, doctor)
    photos = [(eye, image.filename or "citra", image.file.read(cases.MAX_IMAGE_BYTES + 1))
              for eye, image in (("right", image_right), ("left", image_left)) if image is not None and image.filename]
    try:
        return [case_payload(case) for case in cases.save_visit(doctor["id"], patient_id, visit_date, photos, note)]
    except cases.InvalidImage as error:
        too_big = any(len(content) > cases.MAX_IMAGE_BYTES for _, _, content in photos)
        raise HTTPException(status_code=413 if too_big else 422, detail=str(error)) from error
    except cases.PhotoExists as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


# --- API kasus -------------------------------------------------------------------------------

class CasePatientIn(BaseModel):
    patient_id: str
    visit_date: str
    eye: Literal["right", "left"]


@router.put("/api/cases/{case_id}/patient")
def link_patient(case_id: str, body: CasePatientIn, doctor: Doctor) -> dict:
    case_or_404(case_id, doctor)
    patient_or_404(body.patient_id, doctor)
    try:
        return case_payload(cases.assign_patient(case_id, doctor["id"], body.patient_id, body.visit_date, body.eye))
    except cases.InvalidImage as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except cases.PhotoExists as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get("/api/cases")
def case_history(doctor: Doctor) -> list[dict]:
    return [case_payload(case) for case in cases.list_cases(doctor["id"])]


@router.get("/api/cases/grounding")
def grounding(doctor: Doctor, query: Annotated[str, Query(max_length=160)] = "") -> dict:
    """Visual grounding: kata mana di perintah yang menjadi kelas lesi dan posisi, tanpa menjalankan model.
    Didaftarkan sebelum /api/cases/{case_id} supaya 'grounding' tidak dibaca sebagai id kasus."""
    return explain_query(query)


@router.get("/api/cases/export")
def export_all(doctor: Doctor):
    """ZIP semua kasus milik dokter ini. Didaftarkan sebelum /api/cases/{case_id}, sama seperti grounding."""
    archive = exports.all_cases_zip(doctor["id"])

    def chunks():
        with archive:
            while chunk := archive.read(1024 * 1024):
                yield chunk
    return StreamingResponse(chunks(), media_type="application/zip", headers={
        "Content-Disposition": 'attachment; filename="fundus-semua-kasus.zip"', "Cache-Control": "private, no-store"})


@router.get("/api/cases/{case_id}/export")
def export_case(case_id: str, doctor: Doctor, format: Literal["pdf", "json"] = "pdf"):
    case = case_or_404(case_id, doctor)
    headers = {"Content-Disposition": f'attachment; filename="{exports.file_stem(case)}.{format}"',
               "Cache-Control": "private, no-store"}
    if format == "json":
        return JSONResponse(exports.case_data(case), headers=headers)
    try:
        return Response(exports.report_pdf([case]), media_type="application/pdf", headers=headers)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Berkas citra tidak ditemukan.") from error


@router.get("/api/cases/{case_id}")
def case_detail(case_id: str, doctor: Doctor) -> dict:
    return case_payload(case_or_404(case_id, doctor))


@router.delete("/api/cases/{case_id}", status_code=204)
def delete_case(case_id: str, doctor: Doctor, request: Request) -> Response:
    if not cases.delete_case(case_id, doctor["id"]):
        raise HTTPException(status_code=404, detail="Kasus tidak ditemukan.")
    auth.audit("case_deleted", doctor["id"], "case", case_id, ui.client_ip(request))
    return Response(status_code=204)


@router.get("/api/cases/{case_id}/image")
def case_image(case_id: str, doctor: Doctor) -> FileResponse:
    case = case_or_404(case_id, doctor)
    image_path = cases.UPLOAD_DIR / case["storage_name"]
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Berkas citra tidak ditemukan.")
    return FileResponse(image_path, headers={"Cache-Control": "private, no-store"})


@router.get("/api/cases/{case_id}/thumb")
def case_thumb(case_id: str, doctor: Doctor) -> Response:
    case = case_or_404(case_id, doctor)
    try:
        content = cases.thumbnail(cases.UPLOAD_DIR / case["storage_name"])
    except OSError as error:
        raise HTTPException(status_code=404, detail="Berkas citra tidak ditemukan.") from error
    return Response(content, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


class AnnotationIn(BaseModel):
    label: str
    bbox: Annotated[list[float], Field(min_length=4, max_length=4)]


class AnnotationsIn(BaseModel):
    annotations: Annotated[list[AnnotationIn], Field(max_length=cases.MAX_ANNOTATIONS)]


@router.get("/api/cases/{case_id}/annotations")
def read_annotations(case_id: str, doctor: Doctor) -> list[dict]:
    case_or_404(case_id, doctor)
    return cases.get_annotations(case_id)


@router.put("/api/cases/{case_id}/annotations")
def save_annotations(case_id: str, body: AnnotationsIn, doctor: Doctor) -> dict:
    case = case_or_404(case_id, doctor)
    items = []
    for number, item in enumerate(body.annotations, start=1):
        x1, y1, x2, y2 = item.bbox
        if item.label not in cases.CLASS_CODES:
            raise HTTPException(status_code=422, detail=f"Kotak {number}: label tidak dikenal.")
        if x1 == x2 or y1 == y2:
            raise HTTPException(status_code=422, detail=f"Kotak {number} tidak punya ukuran. Pilih di daftar, hapus, lalu simpan lagi.")
        if not (0 <= x1 < x2 <= case["width"] and 0 <= y1 < y2 <= case["height"]):
            raise HTTPException(status_code=422, detail=f"Kotak {number}: koordinat di luar citra.")
        items.append({"label": item.label, "bbox": [x1, y1, x2, y2]})
    prediction = cases.latest_prediction(case_id)
    saved = cases.replace_annotations(case_id, doctor["id"], items, prediction["job_id"] if prediction else None)
    return {"count": len(saved), "annotations": saved, "status": "draft"}


class ReviewIn(BaseModel):
    reviewed: bool


@router.post("/api/cases/{case_id}/review")
def mark_reviewed(case_id: str, body: ReviewIn, doctor: Doctor) -> dict:
    case = case_or_404(case_id, doctor)
    if body.reviewed and not cases.reviewable(case):
        raise HTTPException(status_code=409, detail="Belum ada hasil yang bisa ditinjau. Jalankan deteksi dan simpan kotaknya dulu.")
    cases.mark_reviewed(case_id, doctor["id"], body.reviewed)
    status = "reviewed" if body.reviewed else "draft"
    return {"status": status, "status_label": cases.STATUS_LABELS[status]}


def remote_gdino(model: str, query: str, labels, position: str):
    """Teruskan GDINO ke server inferensi lain (mode GPU jarak jauh lama), bila FUNDUS_INFERENCE_URL diisi."""
    def run(image_path):
        params = [("model", model), ("query", query), ("position", position)]
        params.extend(("labels", label) for label in labels or [])
        req = InferenceRequest(f"{INFERENCE_URL}/detect?{urlencode(params)}", data=image_path.read_bytes(),
                               headers={"Content-Type": "application/octet-stream"}, method="POST")
        try:
            with urlopen(req, timeout=900) as result:
                return json.load(result)
        except HTTPError as error:
            if error.code == 422:
                raise InvalidQuery(json.load(error)["detail"]) from error
            raise
    return run


@router.post("/api/cases/{case_id}/detect")
def detect_case(
    case_id: str,
    doctor: Doctor,
    model: Literal["yolo", "gdino"] | None = None,
    query: Annotated[str, Query(max_length=160)] = "",
    labels: Annotated[list[Literal["MA", "HE", "EX", "SE"]] | None, Query(max_length=4)] = None,
    position: Literal["all", "separuh_kiri", "separuh_kanan", "separuh_atas", "separuh_bawah"] = "all",
) -> dict:
    case = case_or_404(case_id, doctor)
    model = model or jobs.detector.key
    if model not in available_models():
        raise HTTPException(status_code=403, detail="Grounding DINO sedang dimatikan oleh admin.")
    remote = remote_gdino(model, query, labels, position) if INFERENCE_URL and model == "gdino" else None
    try:
        return jobs.run_case_detection(case, doctor["id"], model, query, labels, position, remote)
    except InvalidQuery as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Berkas citra tidak ditemukan.") from error
    except (URLError, TimeoutError, HTTPError) as error:
        logger.exception("Inferensi jarak jauh gagal untuk kasus %s", case_id)
        raise HTTPException(status_code=502, detail="Server inferensi tidak merespons. Coba lagi.") from error
    except Exception as error:
        logger.exception("Deteksi %s gagal untuk kasus %s", model, case_id)
        raise HTTPException(status_code=500, detail="Deteksi gagal. Coba lagi.") from error
