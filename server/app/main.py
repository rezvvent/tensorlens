from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException

from .api import router as api
from .services import HostBoundary, Settings
from .storage import Storage, StoreError
from .websocket import router as websocket


def create_app(settings: Settings | None = None):
    settings = settings or Settings()
    storage = Storage(settings.db_path, settings.disconnected_seconds)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await storage.open()
            yield
        finally:
            await storage.close()

    app = FastAPI(title="TensorLens", version="0.1.0", lifespan=lifespan)
    app.state.settings, app.state.storage = settings, storage
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.add_middleware(HostBoundary, hosts=settings.hosts)
    app.include_router(api)
    app.include_router(websocket)

    def err(status, code, message):
        return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)

    @app.exception_handler(StoreError)
    async def store_error(_request, exc):
        return err(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, _exc):
        return err(422, "invalid_request", "Invalid request parameters")

    @app.exception_handler(HTTPException)
    async def http_error(_request, exc):
        return err(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(SQLAlchemyError)
    async def db_error(_request, _exc):
        return err(503, "database_unavailable", "Database operation did not complete")

    web = Path(settings.web_dir)
    if (web / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=web / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    async def homepage():
        if (web / "index.html").is_file():
            return FileResponse(web / "index.html")
        return {
            "service": "TensorLens",
            "api": "/api/v1/health",
            "dashboard": "Build frontend/dist or use the Vite development server.",
        }

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app


app = create_app()
