"""FastAPI application: auth middleware, routers, SPA hosting, startup wiring."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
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
from .api.routes_system import VERSION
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
    try:
        wait_for_database(timeout=float(os.environ.get("DB_WAIT_SECONDS", "120")))
        init_db()
        with SessionLocal() as session:
            apply_overrides(session)
    except Exception:
        log.exception("database setup failed; /healthz will report it")
    if settings.auth_mode == "password" and not settings.password_hash:
        log.warning(
            "AUTH_MODE=password and no PASSWORD_HASH: the first visitor to the web UI chooses "
            "the password (set PASSWORD_HASH via `board passwd` to pre-seed it)"
        )
    if settings.auth_mode != "none" and not settings.session_secret_is_set:
        log.info("SESSION_SECRET not set; using a generated key stored in /data/cache")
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
        # behind a proxy that keeps the prefix (https://nas/artwork/...); the SPA itself
        # uses relative URLs, so a proxy that strips the prefix needs nothing at all
        root_path=settings.base_path,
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
        """Gate the API and every route that returns library content."""
        path = get_route_path(request.scope)  # without BASE_PATH, exactly as routing sees it
        if request.method != "OPTIONS":
            try:
                if path.startswith("/api/"):
                    verify_csrf(request)
                if needs_auth(path):
                    request.state.user = current_user(request)
            except HTTPException as exc:
                return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return response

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
