"""Where the library lives: the share behind /library, how a PC reaches it, and moving it.

Two set-ups:

* **Managed** (the container has CAP_SYS_ADMIN): the mount keeper (``app/mountd.py``) mounts
  the location chosen on the setup screen and keeps it mounted; the board starts and stays
  usable while the NAS is off. See :mod:`app.library_config`.
* **Docker** (no keeper): Docker mounts the library (a bind mount, or an SMB/NFS volume from
  the compose overlays), so the app cannot switch shares by itself. The settings page stores
  the wanted location as a *pending* change; ``scripts/set-library.ps1`` / ``set-library.sh``
  on the Docker host read it with ``board library-target``, test-mount it, update ``.env``
  and recreate the mount.

Either way :func:`library_state` says whether the pictures can be read right now; scans,
jobs and the file endpoints wait while it says offline instead of treating files as gone.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

from sqlalchemy.orm import Session

from .. import library_config as lc
from ..models import SettingKV
from ..settings import settings

PENDING_KEY = "library_target"
SMB_VERSIONS = ("1.0", "2.0", "2.1", "3.0", "3.02", "3.1.1")
NFS_VERSIONS = ("3", "4", "4.0", "4.1", "4.2")
MODES = ("ro", "rw")

_HOST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,252}$|^\[?[0-9A-Fa-f:]+\]?$")
# characters that would break the compose volume options, the .env file or a shell
_UNSAFE = re.compile(r"[\x00-\x1f\"'`$]")


class LocationError(ValueError):
    """The requested library location is not valid; the message is shown to the user."""


def client_path(path: str) -> str | None:
    """The same file as a PC sees it (X:\\art\\a.png, \\\\nas\\share\\a.png), if configured."""
    for base, root in (
        (settings.video_path, settings.video_client_root),  # first: it may sit inside /library
        (settings.library_path, settings.client_root),
    ):
        prefix = base.as_posix().rstrip("/")
        if path == prefix or path.startswith(prefix + "/"):
            return _map(root, path[len(prefix) :].lstrip("/")) if root else None
    return None


def _map(root: str, rel: str) -> str:
    windows = "\\" in root or re.match(r"^[A-Za-z]:", root) is not None
    sep = "\\" if windows else "/"
    if not rel:
        return root
    return root.rstrip("\\/") + sep + rel.replace("/", sep)


def _access(mode: int) -> bool:
    try:
        return settings.library_path.is_dir() and os.access(settings.library_path, mode)
    except OSError:
        return False


_STATE_TTL = 2.0  # seconds; file requests ask often, the keeper writes every few seconds
_state_lock = threading.Lock()
_state_cache: tuple[float, dict[str, Any]] | None = None


def forget_state() -> None:
    """Drop the cached library state (tests, and right after applying a new location)."""
    global _state_cache
    with _state_lock:
        _state_cache = None


def library_state() -> dict[str, Any]:
    """Whether the pictures can be read right now, and why not.

    ``state`` is ``online``, ``offline``, ``connecting`` (the keeper is mounting) or
    ``unconfigured`` (managed, before setup). ``managed`` says whether the keeper runs here.
    """
    global _state_cache
    now = time.monotonic()
    with _state_lock:
        if _state_cache and now - _state_cache[0] < _STATE_TTL:
            return _state_cache[1]
    status = lc.read_status()
    if status is None:
        readable = _access(os.R_OK | os.X_OK)
        managed = lc.managed()
        if managed:
            error = "the mount keeper stopped reporting; restart the container"
        else:
            error = f"{settings.library_path} isn't readable; is the share mounted?"
        status = {
            "state": "online" if readable else "offline",
            "managed": managed,
            "kind": "docker",
            "source": settings.library_url,
            "since": None,
            "error": None if readable else error,
        }
    with _state_lock:
        _state_cache = (now, status)
    return status


def library_online() -> bool:
    return library_state().get("state") == "online"


def offline_message() -> str:
    state = library_state()
    detail = state.get("error")
    return "The NAS is offline" + (f" ({detail})" if detail else "") + "; waiting for it to return."


def current() -> dict[str, Any]:
    """The live library location, as compose configured it (never the password)."""
    return {
        "source": settings.library_source,
        "url": settings.library_url,
        "mounted_at": str(settings.library_path),
        "library_mode": settings.library_mode,
        "readable": _access(os.R_OK | os.X_OK),
        "writable": _access(os.W_OK),
        "nas_host": settings.nas_host,
        "smb_share": settings.smb_share,
        "smb_version": settings.smb_version,
        "smb_username": settings.smb_username,
        "nfs_export": settings.nfs_export,
        "nfs_version": settings.nfs_version,
        "library_host_path": settings.library_host_path,
    }


def _clean(value: Any, field: str, *, required: bool = True) -> str:
    text = "" if value is None else str(value).strip()
    if required and not text:
        raise LocationError(f"{field} is required")
    if len(text) > 1024 or _UNSAFE.search(text):
        raise LocationError(f"{field} contains characters that are not allowed (quotes, $, `)")
    return text


def _share_path(value: Any, field: str) -> str:
    text = _clean(value, field).replace("\\", "/").strip("/")
    parts = [p for p in text.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise LocationError(f"{field} must be a share name with an optional folder path")
    return "/".join(parts)


def validate_target(data: dict[str, Any]) -> dict[str, Any]:
    """Normalise a requested location for the current kind of mount, or raise."""
    source = settings.library_source
    wanted = str(data.get("source") or source)
    if wanted != source:
        raise LocationError(
            f"the library is mounted as {source}; switching to {wanted} needs a different "
            "compose overlay (see docs/DOCKER_SETUP.md, 'Changing the library location')"
        )
    mode = str(data.get("library_mode") or settings.library_mode or "ro")
    if mode not in MODES:
        raise LocationError("library_mode must be ro or rw")
    target: dict[str, Any] = {"source": source, "library_mode": mode}
    if source in ("smb", "nfs"):
        host = _clean(data.get("nas_host"), "NAS address").removeprefix("\\\\").strip("/")
        if not _HOST.match(host):
            raise LocationError("NAS address must be a host name or IP address")
        target["nas_host"] = host
    if source == "smb":
        target["smb_share"] = _share_path(data.get("smb_share"), "share")
        version = str(data.get("smb_version") or settings.smb_version)
        if version not in SMB_VERSIONS:
            raise LocationError(f"SMB version must be one of {', '.join(SMB_VERSIONS)}")
        target["smb_version"] = version
        user = _clean(data.get("smb_username", settings.smb_username), "user", required=False)
        if "," in user or "=" in user:
            raise LocationError("the SMB user name cannot contain , or =")
        target["smb_username"] = user
    elif source == "nfs":
        export = "/" + _share_path(data.get("nfs_export"), "export path")
        version = str(data.get("nfs_version") or settings.nfs_version)
        if version not in NFS_VERSIONS:
            raise LocationError(f"NFS version must be one of {', '.join(NFS_VERSIONS)}")
        target.update(nfs_export=export, nfs_version=version)
    else:
        target["library_host_path"] = _clean(data.get("library_host_path"), "folder")
    return target


def changes(target: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """field -> (current, wanted) for every field the pending target changes."""
    now = current()
    return {
        key: (str(now.get(key, "")), str(value))
        for key, value in target.items()
        if key != "source" and str(now.get(key, "")) != str(value)
    }


def get_pending(session: Session) -> dict[str, Any] | None:
    row = session.get(SettingKV, PENDING_KEY)
    if row is None:
        return None
    try:
        return json.loads(row.value)
    except ValueError:
        return None


def set_pending(session: Session, data: dict[str, Any]) -> dict[str, Any]:
    target = validate_target(data)
    if not changes(target):
        raise LocationError("that is already the library location")
    row = session.get(SettingKV, PENDING_KEY)
    if row is None:
        session.add(SettingKV(key=PENDING_KEY, value=json.dumps(target)))
    else:
        row.value = json.dumps(target)
    session.flush()
    return target


def clear_pending(session: Session) -> bool:
    row = session.get(SettingKV, PENDING_KEY)
    if row is None:
        return False
    session.delete(row)
    session.flush()
    return True


ENV_KEYS = {
    "nas_host": "NAS_HOST",
    "smb_share": "SMB_SHARE",
    "smb_version": "SMB_VERSION",
    "smb_username": "SMB_USERNAME",
    "nfs_export": "NFS_EXPORT",
    "nfs_version": "NFS_VERSION",
    "library_host_path": "LIBRARY_HOST_PATH",
    "library_mode": "LIBRARY_MODE",
}


def env_lines(target: dict[str, Any]) -> list[str]:
    """``.env`` assignments that apply ``target`` (read by scripts/set-library.*)."""
    lines = [f"LIBRARY_SOURCE={target['source']}"]
    for key, env in ENV_KEYS.items():
        if key in target:
            lines.append(f"{env}={target[key]}")
    if target["source"] == "smb":  # the app user can only write with writable SMB modes
        rw = target["library_mode"] == "rw"
        lines += [f"SMB_FILE_MODE={'0644' if rw else '0444'}"]
        lines += [f"SMB_DIR_MODE={'0755' if rw else '0555'}"]
    return lines


def apply_commands() -> dict[str, str]:
    return {
        "windows": r"powershell -ExecutionPolicy Bypass -File scripts\set-library.ps1",
        "linux": "sh scripts/set-library.sh",
    }
