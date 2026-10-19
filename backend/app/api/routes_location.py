"""Settings -> Library: the share behind /library, folders to index, PC paths, web address."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db import get_session
from ..pipeline import location
from ..pipeline.scan import _excluded
from ..settings import settings

router = APIRouter(tags=["library location"])
Db = Annotated[Session, Depends(get_session)]


class LocationInput(BaseModel):
    source: str | None = None
    library_mode: str | None = None
    nas_host: str | None = None
    smb_share: str | None = None
    smb_version: str | None = None
    smb_username: str | None = None
    nfs_export: str | None = None
    nfs_version: str | None = None
    library_host_path: str | None = None


def _page(session: Session) -> dict[str, Any]:
    pending = location.get_pending(session)
    return {
        "current": location.current(),
        "pending": pending,
        "changes": location.changes(pending) if pending else {},
        "apply": location.apply_commands(),
        "smb_versions": list(location.SMB_VERSIONS),
        "nfs_versions": list(location.NFS_VERSIONS),
        "scan_folders": settings.scan_folder_list,
        "client_root": settings.client_root,
        "client_root_is_default": not settings.library_client_path.strip(),
        "base_path": settings.base_path,
        "videos": _videos(session),
    }


def _videos(session: Session) -> dict[str, Any]:
    from sqlalchemy import func, select

    from ..models import Image
    from ..pipeline.video import videos_enabled

    enabled = videos_enabled()
    root = settings.video_path
    return {
        "enabled": enabled,
        "mounted_at": str(root),
        "source": f"smb://{settings.nas_host}/{settings.smb_video_share}"
        if settings.smb_video_share
        else settings.video_host_path,
        "readable": enabled and os.access(root, os.R_OK | os.X_OK),
        "count": int(
            session.execute(
                select(func.count()).select_from(Image).where(Image.media_kind == "video")
            ).scalar_one()
        ),
        "sample_frames": settings.video_sample_frames,
        "client_root": settings.video_client_root,
        "client_root_is_default": not settings.video_client_path.strip(),
    }


@router.get("/api/library/location")
def get_location(session: Db) -> dict[str, Any]:
    return _page(session)


@router.put("/api/library/location")
def request_location(session: Db, body: LocationInput) -> dict[str, Any]:
    """Store the wanted share as a pending change; a host script applies it."""
    try:
        location.set_pending(session, body.model_dump(exclude_none=True))
    except location.LocationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session.commit()
    return _page(session)


@router.delete("/api/library/location/pending")
def cancel_location(session: Db) -> dict[str, Any]:
    location.clear_pending(session)
    session.commit()
    return _page(session)


@router.get("/api/library/folders")
def list_folders(under: str = Query("", max_length=2048)) -> dict[str, Any]:
    """Sub-folders of a library folder, for the "folders to index" picker."""
    root = settings.library_path.resolve()
    rel = "/".join(p for p in under.replace("\\", "/").split("/") if p not in ("", "."))
    target = (root / rel).resolve() if rel else root
    if ".." in rel.split("/") or not target.is_relative_to(root):
        raise HTTPException(status_code=422, detail="folder is outside the library")
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="folder not found")
    patterns = settings.scan_exclude_patterns
    chosen = set(settings.scan_folder_list)
    folders: list[dict[str, Any]] = []
    try:
        with os.scandir(target) as entries:
            for entry in entries:
                try:
                    if not entry.is_dir() or _excluded(entry.name, patterns):
                        continue
                except OSError:
                    continue
                path = f"{rel}/{entry.name}" if rel else entry.name
                folders.append({"name": entry.name, "path": path, "included": path in chosen})
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"cannot list {target}: {exc}") from exc
    folders.sort(key=lambda f: f["name"].lower())
    return {
        "under": rel,
        "parent": str(Path(rel).parent.as_posix()) if rel else None,
        "folders": folders[:1000],
        "truncated": len(folders) > 1000,
    }
