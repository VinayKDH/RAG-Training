"""FastAPI application factory for the Enterprise RAG reference service."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from apps.api.routers import advanced, core, lab
from enterprise_rag.config import RAGSettings
from enterprise_rag.constants import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    UI_MOUNT_PATH,
    UI_STATIC_DIR_NAME,
)

WEB_DIR = Path(__file__).resolve().parents[1] / UI_STATIC_DIR_NAME


def create_app(settings: RAGSettings | None = None) -> FastAPI:
    settings = settings or RAGSettings()
    application = FastAPI(title=API_TITLE, description=API_DESCRIPTION, version=API_VERSION)
    application.include_router(core.router)
    application.include_router(lab.router)  # each request is gated by RAG_LAB_MODE
    application.include_router(advanced.router)  # same gate

    if settings.lab_mode and WEB_DIR.is_dir():
        application.mount(UI_MOUNT_PATH, StaticFiles(directory=WEB_DIR, html=True), name="ui")

        @application.get("/", include_in_schema=False)
        def redirect_to_ui() -> RedirectResponse:
            return RedirectResponse(url=f"{UI_MOUNT_PATH}/")

    return application


app = create_app()
