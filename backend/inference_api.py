"""API inferensi untuk dijalankan di EC2 melalui SSH tunnel."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from fastapi import Body, FastAPI, HTTPException, Query

from backend.inference import Detector, InvalidQuery

app = FastAPI(title="Fundus Inference")
detector = Detector("yolo")


@app.get("/health")
def health() -> dict:
    return {"ready": True}


@app.post("/detect")
def detect(
    image: Annotated[bytes, Body(media_type="application/octet-stream")],
    model: Literal["yolo", "gdino"] = "yolo",
    query: Annotated[str, Query(max_length=160)] = "",
    labels: Annotated[list[Literal["MA", "HE", "EX", "SE"]] | None, Query(max_length=4)] = None,
    position: Literal["all", "separuh_kiri", "separuh_kanan", "separuh_atas", "separuh_bawah"] = "all",
) -> dict:
    with TemporaryDirectory(prefix="fundus-inference-") as folder:
        image_path = Path(folder) / "image"
        image_path.write_bytes(image)
        try:
            return detector.run(image_path, model, query, labels=labels, position=position)
        except InvalidQuery as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
