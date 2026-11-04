"""Settings -> Library: the share behind /library, folders to index, PC paths, web address.

Also the first-run "where are your pictures?" setup: with a mount keeper in the container
(see app/mountd.py) a location is tested and applied right here; without one the old
pending-change flow (a host script applies it) remains.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .. import library_config as lc
from ..db import get_session
from ..models import SettingKV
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


class SetupInput(BaseModel):
    config: dict[str, Any]
    # None keeps the stored password (the form leaves the field empty when unchanged)
    password: str | None = None


LATER_KEY = "library_setup_later"
_NO_KEEPER = (
    "this container can't mount shares itself (it needs the SYS_ADMIN capability, see "
    "docs/DOCKER_SETUP.md); only the folder Docker mounts at /library can be used"
)


def needs_library_setup(session: Session) -> bool:
    """A managed container that doesn't know where the pictures are yet (and wasn't told
    "later")."""
    return lc.managed() and lc.load() is None and session.get(SettingKV, LATER_KEY) is None


def _worker_library(session: Session) -> str | None:
    from ..tasks.worker import heartbeats

    for beat in heartbeats(session):
        if beat.get("online"):
            return beat.get("library")
    return None


def _setup_page(session: Session) -> dict[str, Any]:
    return {
        "managed": lc.managed(),
        "config": lc.public(lc.load()),
        "state": location.library_state(),
        "worker": _worker_library(session),
        "needs_setup": needs_library_setup(session),
        "host_folders": lc.HOST_ROOT.is_dir(),
        "mounted_at": str(settings.library_path),
        "smb_versions": list(lc.SMB_VERSIONS),
        "nfs_versions": list(lc.NFS_VERSIONS),
    }


def _page(session: Session) -> dict[str, Any]:
    pending = location.get_pending(session)
    return {
        "setup": _setup_page(session),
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


@router.get("/api/library/setup")
def get_setup(session: Db) -> dict[str, Any]:
    """Where the pictures are, whether the board can reach them, and what can be chosen."""
    return _setup_page(session)


@router.get("/api/library/status")
def library_status(session: Db) -> dict[str, Any]:
    """The library state for the banner: this container's and the worker's."""
    return {"state": location.library_state(), "worker": _worker_library(session)}


def _keeper(op: str, **payload: Any) -> dict[str, Any]:
    try:
        return lc.call(op, **payload)
    except lc.KeeperUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/library/test")
def test_location(body: SetupInput) -> dict[str, Any]:
    """Try a location without saving it; says what is inside, or why it didn't work."""
    try:
        cfg = lc.validate(body.config)
        if body.password is not None:
            lc.check_password(body.password)
    except lc.ConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if lc.managed():
        return _keeper("test", config=cfg, password=body.password)
    if cfg["kind"] != "docker":
        raise HTTPException(status_code=409, detail=_NO_KEEPER)
    from ..mountd import sample

    location.forget_state()
    readable = location.library_online()
    names, count = sample(settings.library_path) if readable else ([], 0)
    error = None if readable else location.library_state().get("error")
    return {"ok": readable, "error": error, "sample": names, "count": count}


@router.put("/api/library/setup")
def save_location(session: Db, body: SetupInput) -> dict[str, Any]:
    """Save where the pictures are and mount it now (both containers follow it)."""
    try:
        cfg = lc.validate(body.config)
    except lc.ConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not lc.managed() and cfg["kind"] != "docker":
        raise HTTPException(status_code=409, detail=_NO_KEEPER)
    password = body.password if cfg["kind"] == "smb" else None
    try:
        lc.save(cfg, password)
    except lc.ConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"cannot save the location: {exc}") from exc
    later = session.get(SettingKV, LATER_KEY)
    if later is not None:
        session.delete(later)
        session.commit()
    if lc.managed():
        _keeper("apply")
    location.forget_state()
    return _setup_page(session)


@router.post("/api/library/setup/later")
def setup_later(session: Db) -> dict[str, Any]:
    """Skip the setup screen for now; Settings -> Library still offers it."""
    if session.get(SettingKV, LATER_KEY) is None:
        session.add(SettingKV(key=LATER_KEY, value="1"))
        session.commit()
    return _setup_page(session)


@router.get("/api/library/host-folders")
def host_folders(under: str = Query("", max_length=2048)) -> dict[str, Any]:
    """Sub-folders of the server folders shared at /host (the "folder on this server" picker)."""
    if lc.managed():
        answer = _keeper("browse", folder=under)  # root can see folders the app user can't
    else:
        from ..mountd import browse_host

        try:
            rel = lc.validate({"kind": "folder", "folder": under})["folder"]
        except lc.ConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        answer = browse_host(rel)
    if not answer.get("ok"):
        raise HTTPException(status_code=404, detail=answer.get("error") or "folder not found")
    rel = answer.get("folder") or ""
    return {
        "under": rel,
        "parent": str(Path(rel).parent.as_posix()) if rel else None,
        "path": (lc.HOST_ROOT / rel).as_posix() if rel else lc.HOST_ROOT.as_posix(),
        "folders": answer.get("folders", []),
    }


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
