"""HTTP layer of the reliability lab (FastAPI). All logic lives in `service.py`.

Start on the lab server (then forward the port to your laptop, see README):
    python scripts/14_app.py --gpu 5            # or: make app GPU=5
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .service import LabError, LabService

FRONTEND = Path(__file__).resolve().parents[3] / "app" / "frontend"


class PageRequest(BaseModel):
    file: str
    start_s: float = 0.0
    dur_s: float = Field(10.0, gt=0, le=120)
    condition: dict[str, Any] | None = None
    channels: list[str] | None = None


class TimelineRequest(BaseModel):
    run: str
    file: str
    condition: dict[str, Any] | None = None


class ExplainRequest(BaseModel):
    run: str
    file: str
    start_s: float
    condition: dict[str, Any] | None = None


def create_app(service: LabService) -> FastAPI:
    app = FastAPI(title="EEG reliability lab", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.middleware("http")
    async def no_stale_frontend(request, call_next):
        # always serve the current front end after an update (no browser-cached old version)
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    def call(fn, *a, **k):
        try:
            return fn(*a, **k)
        except LabError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/montage")
    def montage():
        return service.montage()

    @app.get("/api/runs")
    def runs():
        return service.runs()

    @app.post("/api/refresh")
    def refresh():
        service.refresh()
        return {"runs": [r["name"] for r in service.runs()]}

    @app.get("/api/recordings")
    def recordings():
        return service.recordings()

    @app.post("/api/segment")
    def segment(req: PageRequest):
        return call(service.segment, req.file, req.start_s, req.dur_s, req.condition)

    @app.post("/api/spectrum")
    def spectrum(req: PageRequest):
        return call(service.spectrum, req.file, req.start_s, req.dur_s, req.condition, req.channels)

    @app.post("/api/timeline")
    def timeline(req: TimelineRequest):
        return call(service.timeline, req.run, req.file, req.condition)

    @app.post("/api/explain")
    def explain(req: ExplainRequest):
        return call(service.explain, req.run, req.file, req.start_s, req.condition)

    @app.get("/api/results")
    def results():
        return service.results()

    if FRONTEND.exists():
        app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

        @app.get("/")
        def index():
            return FileResponse(FRONTEND / "index.html")

    return app
