"""FastAPI application: auth middleware, routers, SPA hosting, startup wiring."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api.deps import current_user, public_routes
from .api.routes_characters import router as characters_router
from .api.routes_library import router as library_router
from .api.routes_system import VERSION
from .api.routes_system import router as system_router
from .api.routes_tags import router as tags_router
from .db import SessionLocal, init_db
from .settings import settings
from .tasks.worker import reap_stale_jobs, schedule_periodic

log = logging.getLogger(__name__)

# The SPA is built into backend/static in the image; frontend/dist is the local dev build.
STATIC_CANDIDATES = (
    Path(__file__).resolve().parents[1] / "static",
    Path(__file__).resolve().parents[2] / "frontend" / "dist",
)


def static_dir() -> Path | None:
    for candidate in STATIC_CANDIDATES:
        if (candidate / "index.html").is_file():
            return candidate
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Bring the schema up, then adopt the queue (spec section 8)."""
    try:
        init_db()
    except Exception:
        log.exception("database schema check failed; /healthz will report it")
    else:
        session = SessionLocal()
        try:
            reaped = reap_stale_jobs(session)
            if reaped:
                log.info("reaped %d stale job(s)", reaped)
            schedule_periodic(session)
        except Exception:
            log.exception("queue startup failed")
        finally:
            session.close()
    yield
    app.state.running = False


def create_app() -> FastAPI:
    app = FastAPI(
        title="Artwork Hosting Board",
        version=VERSION,
        description=(
            "Self-hosted anime artwork library: WD14 auto-tagging, person/character "
            "detection with a review inbox, and booru-style search."
        ),
        lifespan=lifespan,
    )
    app.state.running = True

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        """Gate the API; the SPA and thumbnails stay reachable."""
        path = request.url.path
        if request.method == "OPTIONS" or public_routes(path) or not path.startswith("/api"):
            return await call_next(request)
        try:
            request.state.user = current_user(request)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        return await call_next(request)

    app.include_router(system_router)
    app.include_router(library_router)
    app.include_router(characters_router)
    app.include_router(tags_router)

    root = static_dir()
    if root is not None:
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str):
            file = (root / path).resolve()
            if path and file.is_file() and file.is_relative_to(root):
                return FileResponse(file)
            return FileResponse(root / "index.html")
    else:

        @app.get("/", include_in_schema=False)
        async def placeholder():
            return {
                "app": "Artwork Hosting Board",
                "version": VERSION,
                "docs": "/docs",
                "note": "frontend not built yet; build it into backend/static or frontend/dist",
            }

    return app


app = create_app()


__all__ = ["app", "create_app", "lifespan"]
