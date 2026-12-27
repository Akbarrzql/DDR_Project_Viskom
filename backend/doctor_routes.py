"""Workspace dokter: dasbor, kasus milik sendiri, editor, dan deteksi (PRD v2 §5.3).

Middleware di backend.web sudah menolak pengunjung tanpa sesi dokter. Setiap route di sini juga meminta
`ui.doctor` dan meneruskan id dokter ke lapisan data, sehingga kasus dokter lain selalu 404.
"""
import json
import logging
import os
from typing import Annotated, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request as InferenceRequest, urlopen

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from backend import auth, cases, exports, jobs, posts, ui
from backend.inference import MODELS, InvalidQuery, explain_query

logger = logging.getLogger("fundus.doctor")
router = APIRouter()
Doctor = Annotated[dict, Depends(ui.doctor)]
INFERENCE_URL = os.getenv("FUNDUS_INFERENCE_URL", "").rstrip("/")
HISTORY_PAGE_SIZE = 10


def case_or_404(case_id: str, doctor: dict) -> dict:
    case = cases.get_case(case_id, doctor["id"])
    if case is None:
        raise HTTPException(status_code=404, detail="Kasus tidak ditemukan.")
    return case


def case_payload(case: dict) -> dict:
    result = {key: value for key, value in case.items() if key not in ("storage_name", "owner_id")}
    result["image_url"] = f'/api/cases/{case["id"]}/image'
    result["thumb_url"] = f'/api/cases/{case["id"]}/thumb'
    result["review_url"] = f'/dokter/kasus/{case["id"]}'
    result["uploaded_label"] = exports.local_time(case["uploaded_at"])
    result["status_label"] = cases.STATUS_LABELS.get(case["status"], case["status"])
    return result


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


@router.get("/dokter/kasus")
def history(request: Request, doctor: Doctor, halaman: str = "1"):
    total = sum(cases.status_counts(doctor["id"]).values())
    paging = ui.paginate(total, halaman, HISTORY_PAGE_SIZE)
    return ui.render(request, "cases.html", {
        "cases": [case_payload(case) for case in cases.list_cases(doctor["id"], HISTORY_PAGE_SIZE, paging["offset"])],
        "paging": paging, "total": total,
    })


@router.get("/dokter/kasus/baru")
def new_case(request: Request, doctor: Doctor):
    return ui.render(request, "demo.html", {"case": None, "max_mb": cases.MAX_IMAGE_BYTES // (1024 * 1024)})


@router.get("/dokter/kasus/{case_id}")
def workspace(request: Request, case_id: str, doctor: Doctor):
    case = case_or_404(case_id, doctor)
    models = available_models()
    return ui.render(request, "demo.html", {
        "case": case_payload(case), "annotations": cases.get_annotations(case_id),
        "prediction": cases.latest_prediction(case_id),
        "models": models, "active_model": jobs.detector.key if jobs.detector.key in models else "yolo",
        "max_annotations": cases.MAX_ANNOTATIONS,
        # Datang langsung dari unggahan: menu dan tautan kembali tetap di alur deteksi, bukan riwayat.
        "fresh": request.query_params.get("baru") == "1",
    })


# --- API kasus -------------------------------------------------------------------------------

@router.post("/api/cases", status_code=201)
def upload(doctor: Doctor, image: Annotated[UploadFile, File()], case_code: Annotated[str, Form()],
           eye: Annotated[str, Form()] = "unknown", note: Annotated[str, Form()] = "") -> dict:
    content = image.file.read(cases.MAX_IMAGE_BYTES + 1)
    try:
        return case_payload(cases.save_case(doctor["id"], image.filename or "citra", content, case_code, eye, note))
    except cases.InvalidImage as error:
        status_code = 413 if len(content) > cases.MAX_IMAGE_BYTES else 422
        raise HTTPException(status_code=status_code, detail=str(error)) from error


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
        return Response(exports.case_pdf(case), media_type="application/pdf", headers=headers)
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
    case_or_404(case_id, doctor)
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
