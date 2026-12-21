from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from typing import Annotated, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request as InferenceRequest, urlopen

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app import cases
from app.inference import MODELS, Detector, InvalidQuery

APP_DIR = Path(__file__).resolve().parent
detector = Detector(os.getenv("FUNDUS_MODEL", "yolo"))
logger = logging.getLogger(__name__)
INFERENCE_URL = os.getenv("FUNDUS_INFERENCE_URL", "").rstrip("/")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    cases.init_db()
    if not INFERENCE_URL or detector.key == "yolo":
        try:
            detector.load()
        except Exception:
            logger.exception("Gagal memuat model %s", detector.key)
    yield


app = FastAPI(title="Peninjauan Fundus", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
templates = Jinja2Templates(directory=APP_DIR / "templates")


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="home.html")


def case_or_404(case_id: str) -> dict:
    case = cases.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Kasus tidak ditemukan.")
    return case


def case_payload(case: dict) -> dict:
    result = {key: value for key, value in case.items() if key != "storage_name"}
    result["image_url"] = f'/api/cases/{case["id"]}/image'
    result["review_url"] = f'/demo?case={case["id"]}'
    return result


@app.get("/demo", response_class=HTMLResponse)
def demo(request: Request, case: str | None = None) -> HTMLResponse:
    saved_case = case_payload(case_or_404(case)) if case is not None else None
    annotations = cases.get_annotations(case) if case is not None else []
    return templates.TemplateResponse(
        request=request, name="demo.html", context={
            "case": saved_case, "annotations": annotations,
            "models": MODELS, "active_model": detector.key,
            "max_annotations": cases.MAX_ANNOTATIONS,
        }
    )


HISTORY_PAGE_SIZE = 7


@app.get("/cases", response_class=HTMLResponse)
def history(request: Request, page: str = "1") -> HTMLResponse:
    page = int(page) if page.strip().isdigit() else 1
    all_cases = cases.list_cases()
    pages = max(1, -(-len(all_cases) // HISTORY_PAGE_SIZE))
    page = min(max(page, 1), pages)
    start = (page - 1) * HISTORY_PAGE_SIZE
    history_cases = [case_payload(case) for case in all_cases[start:start + HISTORY_PAGE_SIZE]]
    return templates.TemplateResponse(
        request=request,
        name="cases.html",
        context={"cases": history_cases, "page": page, "pages": pages, "total": len(all_cases)},
    )


@app.get("/review/{case_id}")
def review(case_id: str) -> RedirectResponse:
    # Editor kini ada di halaman Demo; alamat lama tetap bekerja.
    case_or_404(case_id)
    return RedirectResponse(f"/demo?case={case_id}")


@app.post("/api/cases", status_code=201)
def upload(image: Annotated[UploadFile, File()]) -> dict:
    content = image.file.read(cases.MAX_IMAGE_BYTES + 1)
    try:
        return case_payload(cases.save_case(image.filename or "citra", content))
    except cases.InvalidImage as error:
        status_code = 413 if len(content) > cases.MAX_IMAGE_BYTES else 422
        raise HTTPException(status_code=status_code, detail=str(error)) from error


@app.get("/api/cases")
def case_history() -> list[dict]:
    return [case_payload(case) for case in cases.list_cases()]


@app.get("/api/cases/{case_id}")
def case_detail(case_id: str) -> dict:
    return case_payload(case_or_404(case_id))


@app.delete("/api/cases/{case_id}", status_code=204)
def delete_case(case_id: str) -> Response:
    case_or_404(case_id)
    cases.delete_case(case_id)
    return Response(status_code=204)


class AnnotationIn(BaseModel):
    label: str
    bbox: Annotated[list[float], Field(min_length=4, max_length=4)]


class AnnotationsIn(BaseModel):
    annotations: Annotated[list[AnnotationIn], Field(max_length=cases.MAX_ANNOTATIONS)]


@app.get("/api/cases/{case_id}/annotations")
def read_annotations(case_id: str) -> list[dict]:
    case_or_404(case_id)
    return cases.get_annotations(case_id)


@app.put("/api/cases/{case_id}/annotations")
def save_annotations(case_id: str, body: AnnotationsIn) -> dict:
    case = case_or_404(case_id)
    items = []
    for number, item in enumerate(body.annotations, start=1):
        x1, y1, x2, y2 = item.bbox
        if item.label not in cases.CLASS_CODES:
            raise HTTPException(status_code=422, detail=f"Kotak {number}: label tidak dikenal.")
        if not (0 <= x1 < x2 <= case["width"] and 0 <= y1 < y2 <= case["height"]):
            raise HTTPException(status_code=422, detail=f"Kotak {number}: koordinat di luar citra.")
        items.append({"label": item.label, "bbox": [x1, y1, x2, y2]})
    saved = cases.replace_annotations(case_id, items)
    return {"count": len(saved), "annotations": saved}


@app.get("/api/cases/{case_id}/image")
def case_image(case_id: str) -> FileResponse:
    case = case_or_404(case_id)
    image_path = cases.UPLOAD_DIR / case["storage_name"]
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Berkas citra tidak ditemukan.")
    return FileResponse(image_path)


@app.get("/api/ready")
def readiness(response: Response) -> dict:
    ready = detector.ready
    gdino_remote = None
    if INFERENCE_URL:
        try:
            with urlopen(f"{INFERENCE_URL}/health", timeout=3) as result:
                gdino_remote = json.load(result).get("ready") is True
        except (OSError, ValueError):
            gdino_remote = False
    if not ready:
        response.status_code = 503
    body = {"ready": ready, "model": detector.key}
    if gdino_remote is not None:
        body["gdino_remote"] = gdino_remote
    return body


@app.post("/api/cases/{case_id}/detect")
def detect_case(
    case_id: str,
    model: Literal["yolo", "gdino"] | None = None,
    query: Annotated[str, Query(max_length=160)] = "",
    labels: Annotated[list[Literal["MA", "HE", "EX", "SE"]] | None, Query(max_length=4)] = None,
    position: Literal["all", "separuh_kiri", "separuh_kanan", "separuh_atas", "separuh_bawah"] = "all",
) -> dict:
    case = case_or_404(case_id)
    image_path = cases.UPLOAD_DIR / case["storage_name"]
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Berkas citra tidak ditemukan.")
    if INFERENCE_URL and (model or detector.key) == "gdino":
        params = [("model", model or detector.key), ("query", query), ("position", position)]
        params.extend(("labels", label) for label in labels or [])
        req = InferenceRequest(
            f"{INFERENCE_URL}/detect?{urlencode(params)}",
            data=image_path.read_bytes(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=900) as result:
                return json.load(result)
        except HTTPError as error:
            if error.code == 422:
                raise HTTPException(status_code=422, detail=json.load(error)["detail"]) from error
            logger.exception("Inferensi EC2 gagal untuk kasus %s", case_id)
            raise HTTPException(status_code=502, detail="Deteksi di server gagal. Cek log EC2.") from error
        except (URLError, TimeoutError, ValueError) as error:
            logger.exception("Tidak dapat membaca hasil inferensi EC2 untuk kasus %s", case_id)
            raise HTTPException(status_code=502, detail="Server inferensi tidak merespons. Cek SSH tunnel.") from error
    try:
        return detector.run(image_path, model, query, labels=labels, position=position)
    except InvalidQuery as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception("Deteksi %s gagal untuk kasus %s", model, case_id)
        raise HTTPException(status_code=500, detail="Deteksi gagal. Coba lagi.") from error
