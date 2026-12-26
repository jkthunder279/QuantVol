"""Serve the production dashboard alongside the existing research API."""

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import app

DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if not (DIST / "index.html").is_file() or not (DIST / "assets").is_dir():
    raise RuntimeError("Build frontend/dist with Vite before starting the dashboard")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="dashboard-assets")
