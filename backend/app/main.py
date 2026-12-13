"""FastAPI application: auth middleware, routers, SPA hosting, startup wiring."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette._utils import get_route_path

from .api.deps import current_user, needs_auth, verify_csrf
from .api.routes_characters import router as characters_router
from .api.routes_duplicates import router as duplicates_router
from .api.routes_library import router as library_router
from .api.routes_location import router as location_router
from .api.routes_phone import router as phone_router
from .api.routes_saucenao import router as saucenao_router
from .api.routes_series import router as series_router
from .api.routes_system import VERSION, ensure_setup_token, stored_password_hash
from .api.routes_system import router as system_router
from .api.routes_tags import router as tags_router
from .db import SessionLocal, init_db, wait_for_database
from .overrides import apply_overrides
from .settings import settings

log = logging.getLogger(__name__)

# The SPA is built into backend/static in the image; frontend/dist is the local dev build.
STATIC_CANDIDATES = (
    Path(__file__).resolve().parents[1] / "static",
    Path(__file__).resolve().parents[2] / "frontend" / "dist",
)
# Installable-app files in the build, served without login like the rest of the SPA. Browsers
# check for a new service worker on every load, so sw.js must not come from a cache; and not
# every Python's mimetypes table knows .webmanifest.
WEB_APP_FILES = {
    "sw.js": ("text/javascript", "no-cache"),
    "manifest.webmanifest": ("application/manifest+json", "no-cache"),
}


def static_dir() -> Path | None:
    for candidate in STATIC_CANDIDATES:
        if (candidate / "index.html").is_file():
            return candidate
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Bring the schema up (Alembic on Postgres) and load saved settings.

    The worker container waits for this service to be healthy, so only one process runs
    migrations on a fresh install; the advisory lock in ``migrate()`` covers the rest.
    """
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    has_stored_pw = bool(settings.password_hash)
    try:
        wait_for_database(timeout=float(os.environ.get("DB_WAIT_SECONDS", "120")))
        init_db()
        with SessionLocal() as session:
            apply_overrides(session)
            if settings.auth_mode == "password" and not has_stored_pw:
                has_stored_pw = bool(stored_password_hash(session))
    except Exception:
        log.exception("database setup failed; /healthz will report it")
    if settings.auth_mode == "password" and not has_stored_pw:
        ensure_setup_token()
    if settings.auth_mode != "none" and not settings.session_secret_is_set:
        log.info("SESSION_SECRET not set; using a generated key stored in /data/cache")
    yield
    app.state.running = False


def _sanitize_validation(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_validation(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_validation(v) for v in value]
    return value


def create_app() -> FastAPI:
    app = FastAPI(
        title="Artwork Hosting Board",
        version=VERSION,
        description=(
            "Self-hosted anime artwork library: WD14 auto-tagging, person/character "
            "detection with a review inbox, and booru-style search."
        ),
        lifespan=lifespan,
        # behind a proxy that keeps the prefix (https://nas/artwork/...); the SPA itself
        # uses relative URLs, so a proxy that strips the prefix needs nothing at all
        root_path=settings.base_path,
    )
    app.state.running = True

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(_sanitize_validation(exc.errors()))},
        )

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        """Gate the API and every route that returns library content."""
        path = get_route_path(request.scope)  # without BASE_PATH, exactly as routing sees it
        if request.method != "OPTIONS":
            try:
                if path.startswith("/api/"):
                    verify_csrf(request)
                if needs_auth(path):
                    request.state.user = await asyncio.to_thread(current_user, request)
            except HTTPException as exc:
                response = JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob: https://*.saucenao.com; "
            "media-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
            "connect-src 'self'; object-src 'none'; frame-ancestors 'self'; base-uri 'self'",
        )
        return response

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    if "*" in origins:
        log.warning(
            "CORS_ORIGINS contains '*'; dropping wildcard origin while allow_credentials=True"
        )
        origins = [o for o in origins if o != "*"]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(system_router)
    app.include_router(library_router)
    app.include_router(characters_router)
    app.include_router(duplicates_router)
    app.include_router(tags_router)
    app.include_router(location_router)
    app.include_router(series_router)
    app.include_router(saucenao_router)
    app.include_router(phone_router)

    root = static_dir()
    if root is not None:
        if (root / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str):
            if path.startswith(("api/", "thumbs/")):
                raise HTTPException(status_code=404, detail="not found")
            file = (root / path).resolve()
            if path and file.is_file() and file.is_relative_to(root.resolve()):
                if path in WEB_APP_FILES:
                    media_type, cache = WEB_APP_FILES[path]
                    headers = {"Cache-Control": cache}
                    return FileResponse(file, media_type=media_type, headers=headers)
                return FileResponse(file)
            return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})
    else:

        @app.get("/", include_in_schema=False)
        async def placeholder():
            return {
                "app": "Artwork Hosting Board",
                "version": VERSION,
                "docs": "/docs",
                "note": "frontend not built yet; run `npm run build` in frontend/",
            }

    return app


app = create_app()


__all__ = ["app", "create_app", "lifespan"]
